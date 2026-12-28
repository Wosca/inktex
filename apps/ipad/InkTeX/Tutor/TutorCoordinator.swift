import Foundation
import CoreGraphics

struct TutorHintFocus: Equatable {
    var focus: TBox
    var reference: TBox?
}

/// Ink updates invalidate the overlay without rebuilding the PencilKit canvas or the tutor settings.
@MainActor
final class TutorCanvasInk: ObservableObject {
    @Published var playback = TutorInkPlayback()
    @Published var rubOuts: [TutorInkRubOut] = []
    /// Where the hint will be written (canvas points) while an error hint is on the page; nil otherwise.
    @Published var hintNote: TBox? = nil
    /// The error region and (for a slip carried down from the line above) its source, while an error is on the page.
    /// The Notebook page circles and points at these when the student asks for a visual hint.
    @Published var hintFocus: TutorHintFocus? = nil

    var hasInk: Bool { !playback.strokes.isEmpty || !rubOuts.isEmpty }
}

/// Runs the tutor: split the page into lines -> InkTeX reads each line -> InkTeXCAS checks the work on the iPad (tier 1),
/// and Gemini (tier 2) only when it can't judge all of it -> InkForge writes the hint (pre-written vocabulary + live
/// math) -> the overlay plays it back with pen timing.
@MainActor
final class TutorCoordinator: ObservableObject {
    enum Phase: Equatable {
        case idle, reading, asking, writing, showing
        /// The checker found no mistake, but it cannot vouch for every line either, and there is no key to ask Gemini.
        case nothingFound
        case failed(String)

        var label: String {
            switch self {
            case .idle: return ""
            case .reading: return "Reading your work…"
            case .asking: return "Checking…"
            case .writing: return "Writing a hint…"
            case .showing: return ""
            case .nothingFound: return "No mistakes found"
            case .failed(let m): return m
            }
        }
    }

    @Published private(set) var phase: Phase = .idle
    @Published private(set) var verdict: TutorVerdict? = nil
    @Published private(set) var lineLatex: [String] = []
    @Published private(set) var timingsMs: [(String, Double)] = []
    @Published private(set) var modelUsed: String? = nil
    /// Which tier produced the verdict, for the status chip and debug drawer (e.g. "CAS · 3 ms" or "Gemini").
    @Published private(set) var verdictSource: String? = nil
    /// The marks of the last check, line by line, or why there was none.
    @Published private(set) var casReason: String? = nil
    @Published private(set) var notes: [String] = []

    let inkforge = InkForgeEngine()
    let canvasInk = TutorCanvasInk()
    let gemini = GeminiTutorClient()
    let wordCache: WordInkCache? = WordInkCache.loadBundled()
    private(set) lazy var cas = TutorCASDiagnoser(vocabulary: wordCache?.vocabulary ?? [])

    static let modelKey = "tutor.model"

    private var task: Task<Void, Never>?
    private var generation = 0
    private var isAutoChecking = false
    private var lastCheckedPage: [RawStroke] = []

    var model: String {
        get { UserDefaults.standard.string(forKey: Self.modelKey) ?? GeminiTutorClient.defaultModel }
        set { UserDefaults.standard.set(newValue, forKey: Self.modelKey); objectWillChange.send() }
    }

    private var casFirst: Bool { TutorPreferences.casFirst() }

    /// The verdict belongs to the ink as it is now.
    var isShowingFeedback: Bool {
        switch phase {
        case .writing, .showing, .nothingFound, .failed: return true
        case .idle, .reading, .asking: return false
        }
    }

    func prepare() {
        inkforge.load()
    }

    /// Cancel the check and un-write the ink the student can already see.
    func dismiss() {
        generation += 1
        task?.cancel()
        task = nil
        isAutoChecking = false
        if !canvasInk.playback.strokes.isEmpty {
            if let rubOut = TutorInkRubOut(playback: canvasInk.playback, at: Date()) {
                canvasInk.rubOuts.append(rubOut)
                let id = rubOut.id
                DispatchQueue.main.asyncAfter(deadline: .now() + rubOut.durationMs / 1000) { [weak self] in
                    self?.canvasInk.rubOuts.removeAll { $0.id == id }
                }
            }
            canvasInk.playback = TutorInkPlayback()
        }
        if canvasInk.hintNote != nil { canvasInk.hintNote = nil }
        if canvasInk.hintFocus != nil { canvasInk.hintFocus = nil }
        if phase != .idle { phase = .idle }
    }

    func clearPage() {
        lastCheckedPage = []
        dismiss()
        // Its lines are gone, and the other page must not show them.
        resetCheckDetails(useCAS: casFirst)
    }

    func cancelAutoCheck() {
        if isAutoChecking { dismiss() }
    }

    func check(page raw: [RawStroke], canvasSize: CGSize, apiKey: @escaping () -> String?,
               automatic: TutorAutoCheckSchedule? = nil,
               recognize: @escaping ([RawStroke]) async throws -> TutorReading) {
        let rawStrokes = raw.filter { !$0.points.isEmpty }
        guard !rawStrokes.isEmpty, automatic == nil || rawStrokes != lastCheckedPage else { return }
        // Keep the exact drawing snapshot so duplicate callbacks cannot restart the same check.
        lastCheckedPage = rawStrokes
        dismiss()
        let myGen = generation
        let useCAS = casFirst
        let manualKey = automatic == nil ? (apiKey() ?? "") : nil
        if automatic == nil {
            resetCheckDetails(useCAS: useCAS)
            guard useCAS || manualKey?.isEmpty == false else {
                phase = .failed("Add your Gemini API key in Tutor settings")
                return
            }
            phase = .reading
        }
        let model = self.model
        let playbackMode = TutorPreferences.playbackMode()
        let seed = UInt64(Date().timeIntervalSince1970 * 1000) & 0xFFFF_FFFF
        isAutoChecking = automatic != nil

        task = Task { [weak self] in
            guard let self else { return }
            defer {
                if myGen == self.generation {
                    self.task = nil
                    self.isAutoChecking = false
                }
            }
            var presenting = automatic == nil
            var timings: [(String, Double)] = []
            @MainActor func stillCurrent() -> Bool { !Task.isCancelled && myGen == self.generation }
            do {
                if let automatic { try await automatic.wait(until: TutorAutoCheckSchedule.speculationDelay) }
                guard stillCurrent() else { return }

                // 1. lines + recognition
                var t0 = Date()
                let page: [TStroke] = rawStrokes.map { $0.points.map { TPoint($0.x, $0.y) } }
                let groups = LineSegmenter.segment(page)
                var lines: [TutorLine] = []
                var readings: [TutorReading] = []
                for (i, g) in groups.enumerated() {
                    let reading = try await recognize(g.map { rawStrokes[$0] })
                    guard stillCurrent() else { return }
                    readings.append(reading)
                    lines.append(TutorLine(index: i + 1, latex: reading.latex, strokeIndices: g,
                                           box: InkGeometry.bbox(g.map { page[$0] })))
                }
                let latex = lines.map(\.latex)
                timings.append(("recognise", Date().timeIntervalSince(t0) * 1000))
                if presenting {
                    self.lineLatex = latex
                    self.phase = .asking
                }

                // 2. tier 1: on the iPad; tier 2: Gemini, only if that can't judge all of the work
                var tier1: TutorCASDiagnoser.Outcome? = nil
                if useCAS {
                    t0 = Date()
                    let outcome = try await self.cas.diagnose(readings.map(\.checked))
                    guard stillCurrent() else { return }
                    timings.append(("cas", Date().timeIntervalSince(t0) * 1000))
                    tier1 = outcome
                }
                let localVerdict = tier1?.verdict
                if let automatic {
                    let candidate = TutorAutoCheckSchedule.Candidate(lastLatex: latex.last ?? "",
                                                                     casStatus: localVerdict?.status,
                                                                     isAlone: useCAS && latex.count == 1)
                    guard let delay = automatic.delay(for: candidate) else { return }
                    try await automatic.wait(until: delay)
                    guard stillCurrent() else { return }
                    presenting = true
                    self.resetCheckDetails(useCAS: useCAS)
                    self.lineLatex = latex
                }
                if let tier1 {
                    self.casReason = tier1.summary
                    self.verdictSource = String(format: "CAS · %.0f ms", max(1, tier1.elapsedMs))
                }

                let v: TutorVerdict
                if let localVerdict {
                    v = localVerdict
                    self.verdict = v
                    self.modelUsed = "InkTeXCAS on this iPad"
                } else {
                    let key = manualKey ?? apiKey() ?? ""
                    guard !key.isEmpty else {
                        self.timingsMs = timings
                        self.phase = tier1 == nil ? .failed("Add your Gemini API key in Tutor settings") : .nothingFound
                        return
                    }
                    self.phase = .asking
                    t0 = Date()
                    let vocab = self.wordCache?.vocabulary ?? []
                    let answer = try await self.gemini.ask(lines: latex, requested: model, key: key, vocabulary: vocab)
                    guard stillCurrent() else { return }
                    timings.append(("gemini", Date().timeIntervalSince(t0) * 1000))
                    self.verdict = answer.verdict
                    self.modelUsed = answer.modelUsed
                    self.verdictSource = "Gemini"
                    v = answer.verdict
                }

                // The marks use the verdict and page geometry alone. Start before dispatching any model work.
                t0 = Date()
                let opening = FeedbackComposer.begin(page: page, lines: lines, verdict: v,
                                                      canvasWidth: Double(canvasSize.width), canvasHeight: Double(canvasSize.height),
                                                      mode: playbackMode, seed: seed)
                self.canvasInk.playback.begin(with: opening.strokes, mode: playbackMode, at: Date())
                self.canvasInk.hintNote = opening.footprint
                self.canvasInk.hintFocus = opening.focus.map { TutorHintFocus(focus: $0, reference: opening.reference) }
                self.notes = opening.notes
                var layoutMs = Date().timeIntervalSince(t0) * 1000

                if let margin = opening.margin {
                    self.phase = .writing
                    t0 = Date()
                    if !v.hintMath.isEmpty && !self.inkforge.hasUnknownTokens(v.hintMath) {
                        do {
                            try await self.inkforge.streamMath(v.hintMath, mode: playbackMode, margin: margin, seed: seed) { stroke in
                                guard stillCurrent() else { return }
                                self.canvasInk.playback.appendMath(stroke, at: Date())
                            }
                        } catch {
                            guard stillCurrent() else { return }
                            self.notes.append("Hint math: \(error.localizedDescription)")
                        }
                    }
                    guard stillCurrent() else { return }

                    // Uncached vocabulary can still use live generation once the streamed math is complete.
                    let tokens = v.hintWords.replacingOccurrences(of: "?", with: " ?").split(separator: " ").map(String.init)
                    var wordInk = self.wordCache?.words ?? [:]
                    let missing = Set(tokens.filter { $0 != "?" && wordInk[$0] == nil }).sorted()
                    if !missing.isEmpty && self.inkforge.isReady {
                        let latex = missing.map { "\\text{\($0)}" }
                        do {
                            let generated = try await self.inkforge.generate(latex, seed: seed)
                            guard stillCurrent() else { return }
                            for (word, piece) in zip(missing, generated) where !piece.strokes.isEmpty {
                                wordInk[word] = WordInk(strokes: piece.strokes, times: nil,
                                                       body: FeedbackComposer.wordScaleBody(piece.strokes, text: word))
                            }
                        } catch {
                            guard stillCurrent() else { return }
                            self.notes.append("Hint words: \(error.localizedDescription)")
                        }
                    }
                    timings.append(("inkforge", Date().timeIntervalSince(t0) * 1000))

                    t0 = Date()
                    let mathBounds = self.canvasInk.playback.mathBounds
                    if tokens.allSatisfy({ $0 == "?" || wordInk[$0] != nil }) {
                        let words = tokens.compactMap { text in wordInk[text].map { (text, $0) } }
                        let ink = FeedbackComposer.words(words, below: mathBounds, in: margin, mode: playbackMode)
                        self.canvasInk.playback.appendWords(ink, at: Date())
                    }
                    layoutMs += Date().timeIntervalSince(t0) * 1000
                }

                timings.append(("layout", layoutMs))
                self.timingsMs = timings
                let hasHint = self.canvasInk.playback.strokes.contains { $0.role == .hintMath || $0.role == .hintWords }
                self.phase = v.status == .error && !hasHint && !v.hintWords.isEmpty ? .failed("Hint: \(v.hintWords)") : .showing
            } catch is CancellationError {
                return
            } catch {
                guard presenting, stillCurrent() else { return }
                self.timingsMs = timings
                self.phase = .failed(error.localizedDescription)
            }
        }
    }

    private func resetCheckDetails(useCAS: Bool) {
        lineLatex = []
        timingsMs = []
        verdict = nil
        modelUsed = nil
        verdictSource = nil
        notes = []
        casReason = useCAS ? nil : "Checking on this iPad is off."
    }
}
