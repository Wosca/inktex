import Foundation
import CoreGraphics

/// Runs the tutor: split the page into lines -> InkTeX reads each line -> Gemini checks the work ->
/// InkForge writes the hint (pre-written vocabulary + live math) -> the overlay plays it back with pen timing.
@MainActor
final class TutorCoordinator: ObservableObject {
    enum Phase: Equatable {
        case idle, reading, asking, writing, showing
        case failed(String)

        var label: String {
            switch self {
            case .idle: return ""
            case .reading: return "Reading your work…"
            case .asking: return "Checking…"
            case .writing: return "Writing a hint…"
            case .showing: return ""
            case .failed(let m): return m
            }
        }
        var isBusy: Bool { self == .reading || self == .asking || self == .writing }
    }

    @Published private(set) var phase: Phase = .idle
    @Published private(set) var strokes: [TutorInkStroke] = []
    @Published private(set) var playbackStart: Date? = nil
    @Published private(set) var unwriteStart: Date? = nil
    @Published private(set) var verdict: TutorVerdict? = nil
    @Published private(set) var lineLatex: [String] = []
    @Published private(set) var timingsMs: [(String, Double)] = []
    @Published private(set) var modelUsed: String? = nil
    @Published private(set) var notes: [String] = []

    let inkforge = InkForgeEngine()
    let gemini = GeminiTutorClient()
    let wordCache: WordInkCache? = WordInkCache.loadBundled()

    static let unwriteSpeed = 3.5
    static let modelKey = "tutor.model"

    private var task: Task<Void, Never>?
    private var generation = 0
    private var clearWork: DispatchWorkItem?

    var model: String {
        get { UserDefaults.standard.string(forKey: Self.modelKey) ?? GeminiTutorClient.defaultModel }
        set { UserDefaults.standard.set(newValue, forKey: Self.modelKey); objectWillChange.send() }
    }

    var totalMs: Double { strokes.map(\.endMs).max() ?? 0 }
    var hasInk: Bool { !strokes.isEmpty }

    func prepare() { inkforge.load() }

    /// Clear everything immediately (page cleared, or a new check starts).
    func reset() {
        generation += 1
        task?.cancel()
        task = nil
        clearWork?.cancel()
        strokes = []
        playbackStart = nil
        unwriteStart = nil
        if phase != .idle { phase = .idle }
    }

    /// Un-write the tutor's ink (fast reverse playback), e.g. when the pen touches the page again.
    func dismiss() {
        guard hasInk, unwriteStart == nil else { return }
        let start = Date()
        let elapsedMs = playbackStart.map { min(Date().timeIntervalSince($0) * 1000, totalMs) } ?? totalMs
        unwriteStart = start
        // the reverse playback runs from what is currently visible
        unwriteFromMs = elapsedMs
        let work = DispatchWorkItem { [weak self] in
            guard let self, self.unwriteStart == start else { return }
            self.strokes = []
            self.playbackStart = nil
            self.unwriteStart = nil
            if self.phase == .showing { self.phase = .idle }
        }
        clearWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + elapsedMs / 1000 / Self.unwriteSpeed + 0.05, execute: work)
    }

    /// Visible playback position (ms) for the overlay at `date`.
    private(set) var unwriteFromMs: Double = 0
    func playheadMs(at date: Date) -> Double {
        if let u = unwriteStart {
            return max(0, unwriteFromMs - date.timeIntervalSince(u) * 1000 * Self.unwriteSpeed)
        }
        guard let p = playbackStart else { return 0 }
        return date.timeIntervalSince(p) * 1000
    }

    func check(page raw: [RawStroke], canvasSize: CGSize, apiKey: String?,
               recognize: @escaping ([RawStroke]) async throws -> String) {
        reset()
        let myGen = generation
        let rawStrokes = raw.filter { !$0.points.isEmpty }
        guard !rawStrokes.isEmpty else { return }
        guard let key = apiKey, !key.isEmpty else {
            phase = .failed("Add your Gemini API key in Tutor settings")
            return
        }
        let page: [TStroke] = rawStrokes.map { $0.points.map { TPoint($0.x, $0.y) } }
        phase = .reading
        let model = self.model
        let seed = UInt64(Date().timeIntervalSince1970 * 1000) & 0xFFFF_FFFF

        task = Task { [weak self] in
            guard let self else { return }
            var timings: [(String, Double)] = []
            @MainActor func stillCurrent() -> Bool { !Task.isCancelled && myGen == self.generation }
            do {
                // 1. lines + recognition
                var t0 = Date()
                let groups = LineSegmenter.segment(page)
                var lines: [TutorLine] = []
                for (i, g) in groups.enumerated() {
                    let latex = try await recognize(g.map { rawStrokes[$0] })
                    guard stillCurrent() else { return }
                    lines.append(TutorLine(index: i + 1, latex: latex, strokeIndices: g,
                                           box: InkGeometry.bbox(g.map { page[$0] })))
                }
                self.lineLatex = lines.map(\.latex)
                timings.append(("recognise", Date().timeIntervalSince(t0) * 1000))

                // 2. Gemini
                self.phase = .asking
                t0 = Date()
                let vocab = self.wordCache?.vocabulary ?? []
                let answer = try await self.gemini.ask(lines: lines.map(\.latex), requested: model, key: key, vocabulary: vocab)
                guard stillCurrent() else { return }
                timings.append(("gemini", Date().timeIntervalSince(t0) * 1000))
                self.verdict = answer.verdict
                self.modelUsed = answer.modelUsed
                let v = answer.verdict

                // 3. handwriting for the hint
                var mathPiece: (strokes: [TStroke], glyphScale: Double)? = nil
                var words: [(text: String, ink: WordInk)] = []
                if v.status == .error {
                    self.phase = .writing
                    t0 = Date()
                    let tokens = v.hintWords.replacingOccurrences(of: "?", with: " ?").split(separator: " ").map(String.init)
                    let cache = self.wordCache?.words ?? [:]
                    let missing = Array(Set(tokens.filter { $0 != "?" && cache[$0] == nil }))
                    var live: [String] = []
                    let wantMath = !v.hintMath.isEmpty && self.inkforge.isReady && !self.inkforge.hasUnknownTokens(v.hintMath)
                    if wantMath { live.append(v.hintMath) }
                    if self.inkforge.isReady { live += missing.map { "\\text{\($0)}" } }
                    let generated = live.isEmpty ? [] : try await self.inkforge.generate(live, seed: seed)
                    guard stillCurrent() else { return }
                    var byLatex: [String: GeneratedPiece] = [:]
                    for g in generated { byLatex[g.latex] = g }
                    if wantMath, let m = byLatex[v.hintMath], !m.strokes.isEmpty { mathPiece = (m.strokes, m.glyphScale) }
                    let allWritable = tokens.allSatisfy { $0 == "?" || cache[$0] != nil || !(byLatex["\\text{\($0)}"]?.strokes.isEmpty ?? true) }
                    if allWritable {
                        for t in tokens {
                            if let ink = cache[t] {
                                words.append((t, ink))
                            } else if let g = byLatex["\\text{\(t)}"] {
                                words.append((t, WordInk(strokes: g.strokes, times: nil,
                                                         body: FeedbackComposer.wordScaleBody(g.strokes, text: t))))
                            }
                        }
                    }
                    timings.append(("inkforge", Date().timeIntervalSince(t0) * 1000))
                }

                // 4. layout + pen timing
                t0 = Date()
                let w = Double(canvasSize.width), h = Double(canvasSize.height)
                let math = mathPiece
                let wordsToWrite = words
                let finalLines = lines
                let result = await self.inkforge.compose { timer in
                    FeedbackComposer.compose(page: page, lines: finalLines, verdict: v, canvasWidth: w, canvasHeight: h,
                                             math: math, words: wordsToWrite, timer: timer, seed: seed)
                }
                guard stillCurrent() else { return }
                timings.append(("layout", Date().timeIntervalSince(t0) * 1000))
                self.timingsMs = timings
                self.notes = result.notes
                self.strokes = result.strokes
                self.unwriteStart = nil
                self.playbackStart = result.strokes.isEmpty ? nil : Date()
                self.phase = result.strokes.isEmpty && v.status == .error ? .failed("Hint: \(v.hintWords)") : .showing
            } catch is CancellationError {
                return
            } catch {
                guard stillCurrent() else { return }
                self.timingsMs = timings
                self.phase = .failed(error.localizedDescription)
            }
        }
    }
}
