import Combine
import Foundation
import InkTeXCAS
import UIKit

/// Keeps the objects and readings of one page up to date while the user writes.
///
/// Each pass groups the strokes, reads the equations that changed, and once the pen rests refines them. A change
/// starts a new pass and cancels the old one; `generation` keeps late results of the old one out.
@MainActor
final class PageSession: ObservableObject {
    enum Status: Equatable { case missingModel, loading, ready, failed(String) }

    /// Waiting times after the last change.
    struct Pace {
        /// Before the page is analysed.
        var settle = Duration.milliseconds(350)
        /// Before greedy readings are refined.
        var idle = Duration.milliseconds(1200)
        /// Before the line under the pen may be called wrong: it could be half written.
        var unfinished = Duration.milliseconds(2400)
    }

    @Published private(set) var status = Status.missingModel
    @Published private(set) var perf = PerfSnapshot()
    @Published private(set) var content = PageContent() { didSet { if content != oldValue { updateReview() } } }
    /// Strokes that are newer than `content`, so that no reading stays on top of them.
    @Published private(set) var freshInk: [CGRect] = []
    /// Mistakes found in the working and on graphs. Follows `content` once every equation is refined.
    @Published private(set) var review = PageReview()
    @Published private(set) var isWorking = false
    /// False once a page needed the equation model and there was none.
    @Published private(set) var hasRecognizer = true
    /// Why the last pass stopped early, for display.
    @Published private(set) var problem: String?

    /// Everything on the page is read and judged.
    var isSettled: Bool { isAnalysed && !isWorking && review.isFinal }

    /// The page model is in memory. After `unload()` or a memory warning the next change loads it again.
    var isLoaded: Bool { coordinator != nil }

    private struct Record {
        var greedy: EquationReading?
        var refined: EquationReading?
        var edit: String?
        var failed = false
    }

    private let recognizer: @MainActor () -> (any EquationRecognizing)?
    private let makeCoordinator: @Sendable () throws -> (any PageAnalyzing)?
    private let pace: Pace
    private let checker = StepChecker()

    private var coordinator: (any PageAnalyzing)?
    /// Set by `unload()`: the page is not on screen, so nothing is read until it is loaded or changed.
    private var isSuspended = false
    private var strokes: [RawStroke] = []
    /// `content` shows exactly `strokes`.
    private var isAnalysed = true
    /// What `content` was made from.
    private var analysed: [RawStroke] = []
    /// Readings and edits by stroke fingerprint. Also holds equations that left the page, so undo costs nothing.
    private var records: [UInt64: Record] = [:]
    private var lastChange = ContinuousClock.now
    private var generation = 0
    private var loadGeneration = 0
    private var pass: Task<Void, Never>?
    private var sampler: FootprintSampler?
    private var checking: Task<Void, Never>?
    private var memoryWarning: AnyCancellable?

    /// `recognizer` is asked again for each equation, so swapping the model needs no new session.
    init(
        recognizer: @escaping @MainActor () -> (any EquationRecognizing)?, pace: Pace,
        makeCoordinator: @escaping @Sendable () throws -> (any PageAnalyzing)?
    ) {
        self.recognizer = recognizer
        self.pace = pace
        self.makeCoordinator = makeCoordinator
        memoryWarning = NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)
            .sink { [weak self] _ in MainActor.assumeIsolated { self?.releaseMemory() } }
    }

    deinit {
        pass?.cancel()
        checking?.cancel()
    }

    // MARK: Model

    /// RAM of the parts of the page model that load with the first page.
    var coreMLMegabytes: Double { (coordinator as? PageCoordinatorEngine)?.coreMLMegabytes ?? 0 }

    /// What Core ML does for the page model. `nil` if that has no Core ML version.
    var accelerator: AcceleratorInfo? { (coordinator as? PageCoordinatorEngine)?.accelerator }

    /// Loads the installed coordinator, or reloads it after an install or removal.
    /// - Parameter ready: Awaited first, for example until another model is loaded, so that their peaks do not add up.
    func load(after ready: @MainActor () async -> Void = {}) async {
        cancelPass()
        coordinator = nil
        isSuspended = false
        loadGeneration += 1
        let current = loadGeneration
        status = .loading
        await ready()
        guard current == loadGeneration else { return }
        recognizer()?.releaseGPU()
        let make = makeCoordinator
        let result = await Task.detached(priority: .userInitiated) { Result { try make() } }.value
        guard current == loadGeneration else { return }
        switch result {
        case .success(let loaded?):
            // An edit may have started a pass on the old page in the meantime.
            cancelPass()
            coordinator = loaded
            status = .ready
            problem = nil
            isAnalysed = strokes.isEmpty
            // Without the recogniser, or with a page already read, the number would mean something else.
            if recognizer() != nil, records.isEmpty { perf.memory.loadedMB = MemoryMonitor.trim() }
            startPass()
        case .success(nil):
            status = .missingModel
            content = PageContent()
        case .failure(let error):
            status = .failed(error.localizedDescription)
            content = PageContent()
        }
    }

    func unload() {
        cancelPass()
        loadGeneration += 1
        coordinator = nil
        isSuspended = true
        if status == .loading { status = .ready }
        dropUnusedReadings()
    }

    /// Frees what can be loaded or read again. The page on screen stays as it is.
    private func releaseMemory() {
        // Between pages the page model is only kept to save half a second.
        if isAnalysed { coordinator = nil }
        dropUnusedReadings()
    }

    // MARK: Page

    /// The page now holds exactly these strokes. Call on every change; the session debounces.
    func strokesChanged(_ newStrokes: [RawStroke]) {
        let newStrokes = newStrokes.filter { !$0.points.isEmpty }
        guard newStrokes != strokes else { return }
        cancelPass()
        strokes = newStrokes
        lastChange = .now
        problem = nil
        isAnalysed = strokes.isEmpty
        if strokes.isEmpty { content = PageContent() }
        let fresh = strokes.dropFirst(zip(strokes, analysed).prefix { $0 == $1 }.count).map { [$0].bounds }
        if fresh != freshInk { freshInk = fresh }
        if coordinator == nil, status == .ready, !strokes.isEmpty {
            Task { await load() }
        } else {
            startPass(after: pace.settle)
        }
    }

    func shows(_ strokes: [RawStroke]) -> Bool { strokes == self.strokes }

    /// Reads and judges the page now instead of waiting for the pen to rest.
    func checkNow() {
        guard !strokes.isEmpty, !isSettled else { return }
        lastChange = .now - max(pace.idle, pace.unfinished)
        cancelPass()
        startPass()
        // All equations may be read already, and only the judgement waits.
        updateReview()
    }

    /// What to say about a line without a mark when someone asks. Maths stands between dollar signs.
    func remark(on equation: PageObject) async -> String {
        let line = equation.isReadWell ? equation.line : nil, mark = review.marks[equation.id]
        // An exercise with its working below it.
        if review.isFinal, line != nil, mark == nil, review.columns.contains(where: { $0.contains(equation.id) }),
           !review.unjudged.contains(equation.id) { return "The line below is checked against this one." }
        return await Task.detached(priority: .userInitiated) { [checker] in TutorRemark.note(line, mark, checker) }.value
    }

    /// Reads every equation again, for example after the recogniser changed.
    func invalidateReadings() {
        cancelPass()
        records = records.filter { $0.value.edit != nil }.mapValues { Record(edit: $0.edit) }
        showRecords()
        startPass()
    }

    /// Replaces the reading of an equation. `nil` goes back to the model's reading.
    func setEdit(_ latex: String?, for id: UInt64) {
        cancelPass()
        let text = latex?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        records[id, default: Record()].edit = text.isEmpty ? nil : text
        showRecords()
        startPass()
    }

    // MARK: Passes

    private func cancelPass() {
        generation += 1
        pass?.cancel()
        pass = nil
        sampler = nil
        isWorking = false
    }

    private func startPass(after delay: Duration = .zero) {
        guard !isSuspended, !strokes.isEmpty, isAnalysed || coordinator != nil else { return }
        let current = generation
        isWorking = true
        pass = Task { [weak self] in
            do {
                if delay > .zero { try await Task.sleep(for: delay) }
                try await self?.analyse(current)
                try await self?.readEquations(current)
            } catch {
                self?.report(error, current)
            }
            self?.finish(current)
        }
    }

    private func report(_ error: Error, _ current: Int) {
        guard current == generation, !(error is CancellationError) else { return }
        problem = error.localizedDescription
        // Outlines of an older page would mislead.
        if !isAnalysed { content = PageContent() }
    }

    private func finish(_ current: Int) {
        guard current == generation else { return }
        isWorking = false
        if let sampler { perf.memory.pagePeakMB = sampler.stop() }
        sampler = nil
        measureMemory()
        Task {
            let trimmed = await Task.detached(priority: .utility) { MemoryMonitor.trim() }.value
            if current == generation { perf.memory.trimmedMB = trimmed }
        }
    }

    private func check(_ current: Int) throws {
        guard current == generation, !Task.isCancelled else { throw CancellationError() }
    }

    private func analyse(_ current: Int) async throws {
        try check(current)
        guard !isAnalysed, let coordinator else { return }
        recognizer()?.releaseGPU()
        startSampling()
        let strokes = strokes
        let analysis = try await StrayDots(strokes).analyze(with: coordinator)
        try check(current)
        let new = await Task.detached(priority: .userInitiated) { PageContent(analysis, strokes: strokes) }.value
        try check(current)
        // With what is known already, or every mark on the page would go and come back.
        content = filled(new)
        (analysed, freshInk) = (strokes, [])
        isAnalysed = true
        perf.coordinatorMs = analysis.timings.totalMs
    }

    private func readEquations(_ current: Int) async throws {
        let equations = nearestToPenFirst(content.equations)
        let dirty = equations.filter { $0.latex == nil }
        perf.cacheHits = equations.count - dirty.count
        perf.cacheMisses = dirty.count
        hasRecognizer = recognizer() != nil
        if !dirty.isEmpty { startSampling() }
        try await read(dirty, .greedy, current)

        let unrefined = nearestToPenFirst(content.equations).filter { $0.edit == nil && $0.greedy != nil && $0.refined == nil }
        guard !unrefined.isEmpty else { return }
        isWorking = false
        try await Task.sleep(until: lastChange + pace.idle, clock: .continuous)
        try check(current)
        isWorking = true
        startSampling()
        try await read(unrefined, .refined, current)
    }

    private func read(_ equations: [PageObject], _ phase: RecognitionPhase, _ current: Int) async throws {
        for (index, equation) in equations.enumerated() {
            guard let recognizer = recognizer() else { return }
            do {
                let reading = phase == .greedy
                    ? try await recognizer.readGreedy(equation.strokes) : try await recognizer.readRefined(equation.strokes)
                try check(current)
                store(reading, for: equation.id, phase, isFirst: index == 0)
            } catch {
                // One unreadable equation must not stop the others. The next pass tries it again.
                try check(current)
                if error is CancellationError { throw error }
                records[equation.id, default: Record()].failed = true
            }
            showRecords()
        }
    }

    private func store(_ reading: EquationReading, for id: UInt64, _ phase: RecognitionPhase, isFirst: Bool) {
        var record = records[id] ?? Record()
        record.failed = false
        if phase == .greedy { record.greedy = reading } else { record.refined = reading }
        records[id] = record

        var next = perf
        next.phase = phase
        next.timings = (isFirst ? RecognitionTimings() : next.timings ?? RecognitionTimings()) + reading.timings
        next.greedyConfidence = record.greedy?.confidence
        next.refinedConfidence = record.refined?.confidence
        next.changedFromGreedy = record.refined?.changedFromGreedy ?? false
        perf = next
        measureMemory()
    }

    private func nearestToPenFirst(_ equations: [PageObject]) -> [PageObject] {
        guard let pen = strokes.last.map({ [$0].bounds }) else { return equations }
        return equations.map { ($0, $0.bounds.gap(to: pen)) }.sorted { $0.1 < $1.1 }.map(\.0)
    }

    private func showRecords() {
        let next = filled(content)
        if next != content { content = next }
    }

    private func filled(_ page: PageContent) -> PageContent {
        var next = page
        for i in next.objects.indices where next.objects[i].kind == .equation {
            let record = records[next.objects[i].id]
            next.objects[i].greedy = record?.greedy
            next.objects[i].refined = record?.refined
            next.objects[i].edit = record?.edit
            next.objects[i].readingFailed = record?.failed ?? false
        }
        return next
    }

    private func updateReview() {
        checking?.cancel()
        let page = content, kept = review.kept(on: page)
        if kept != review { review = kept }
        guard page.equations.allSatisfy({ $0.edit != nil || $0.refined != nil || $0.readingFailed }) else { return }
        // A stray dot is part of nothing, and the pen may still be busy with the line before it.
        let last = strokes.last { stroke in page.objects.contains { $0.strokes.contains(stroke) } }
        let written = last.flatMap { last in page.equations.first { $0.strokes.contains(last) }?.id }
        checking = Task { [weak self, checker] in
            let work = Task.detached(priority: .userInitiated) {
                let start = CFAbsoluteTimeGetCurrent(), review = PageReview(page, checker: checker)
                return (review, (CFAbsoluteTimeGetCurrent() - start) * 1000)
            }
            let (new, ms) = await withTaskCancellationHandler { await work.value } onCancel: { work.cancel() }
            guard !Task.isCancelled, let self else { return }
            (perf.checkMs, perf.checkedLines) = (ms, page.equations.count)
            let early = new.sparing(written, shown: review)
            // The pen may go on meanwhile, which moves the end of the wait.
            while early != new, ContinuousClock.now < lastChange + pace.unfinished {
                if review != early { review = early }
                try? await Task.sleep(until: lastChange + pace.unfinished, clock: .continuous)
                guard !Task.isCancelled else { return }
            }
            if review != new { review = new }
        }
    }

    private func dropUnusedReadings() {
        let shown = Set(content.objects.map(\.id))
        records = records.filter { shown.contains($0.key) || $0.value.edit != nil }
        measureMemory()
    }

    /// Only passes that run a model count, or correcting one equation would hide the page's peak.
    private func startSampling() {
        if sampler == nil { sampler = FootprintSampler() }
    }

    private func measureMemory() {
        perf.footprintMB = MemoryMonitor.physicalFootprintMB()
        perf.peakMB = max(perf.peakMB, perf.footprintMB, MemoryMonitor.peakFootprintMB())
    }
}

private func + (a: RecognitionTimings, b: RecognitionTimings) -> RecognitionTimings {
    var sum = a
    sum.preprocessMs += b.preprocessMs
    sum.encodeMs += b.encodeMs
    sum.decodeMs += b.decodeMs
    sum.r2lMs += b.r2lMs
    sum.lmMs += b.lmMs
    sum.totalMs += b.totalMs
    sum.decodeSteps += b.decodeSteps
    return sum
}
