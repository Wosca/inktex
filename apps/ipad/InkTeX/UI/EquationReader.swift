import Foundation

/// Runs the two-phase recognition of single-equation mode: a greedy reading soon after the pen lifts, a refined one
/// once it has been idle for a while. Each request gets a generation number, and a result is shown only while its
/// request is still the latest.
@MainActor
final class EquationReader: ObservableObject {
    struct Timing: Equatable {
        var greedyDelay: Duration
        var refineDelay: Duration
        /// v3 models are fast enough to stop at every pen-down and to count `refineDelay` from the last pen-up.
        /// Older ones keep running while the user writes and count from the end of the greedy reading.
        var followsPen: Bool

        static let v3 = Timing(greedyDelay: .milliseconds(120), refineDelay: .milliseconds(350), followsPen: true)
        static let legacy = Timing(greedyDelay: .milliseconds(240), refineDelay: .milliseconds(550), followsPen: false)
    }

    struct Request: Equatable {
        var strokes: [RawStroke]
        var modality: ModalityMode
        var decoding: DecodingMode
        var timing: Timing
        var twoPhase: Bool
        /// Skips the wait, for a tap on Recognize or a changed setting.
        var immediate = false
    }

    /// What refinement changed.
    struct TextChange: Equatable {
        let greedy: String
        let greedyConfidence: Float?
        let refined: String
        let refinedConfidence: Float
    }

    @Published private(set) var result: RecognitionResult?
    @Published private(set) var isRefining = false
    @Published private(set) var change: TextChange?
    @Published var errorMessage: String?

    typealias Recognize = (_ strokes: [RawStroke], ModalityMode, DecodingMode) async throws -> RecognitionResult
    var recognize: Recognize
    private let sleep: @Sendable (Duration) async throws -> Void

    private var generation = 0
    private var task: Task<Void, Never>?
    /// The latest request until its last phase is done.
    private(set) var pending: Request?
    /// The request whose final result is on screen.
    private var done: Request?

    init(
        recognize: @escaping Recognize = { _, _, _ in throw CancellationError() },
        sleep: @escaping @Sendable (Duration) async throws -> Void = { try await Task.sleep(for: $0) }
    ) {
        self.recognize = recognize
        self.sleep = sleep
    }

    func read(_ request: Request) {
        // PencilKit reports some changes twice; the same ink needs no second reading.
        if !request.immediate, request == done || (request == pending && task != nil) { return }
        stop()
        done = nil
        pending = request
        let mine = generation
        task = Task { await run(request, generation: mine) }
    }

    /// Stops running work. Whatever is on screen stays.
    func stop() {
        generation += 1
        task?.cancel()
        task = nil
        pending = nil
        isRefining = false
    }

    func clear() {
        stop()
        done = nil
        result = nil
        change = nil
        errorMessage = nil
    }

    /// Shows a known answer instead of reading, for example a saved correction.
    func show(_ result: RecognitionResult) {
        clear()
        self.result = result
    }

    func penDown() {
        guard let request = pending, request.timing.followsPen else { return }
        stop()
        // Kept, because a pen-down that adds no ink has to continue this request on pen-up.
        pending = request
    }

    func penUp() {
        if let request = pending, task == nil { read(request) }
    }

    private func run(_ request: Request, generation mine: Int) async {
        do {
            let sleep = sleep, timing = request.timing
            async let penIdle: Void = sleep(timing.followsPen ? timing.refineDelay : .zero)
            if !request.immediate { try await sleep(timing.greedyDelay) }
            guard mine == generation else { return }

            var greedy: RecognitionResult?
            if request.twoPhase {
                let reading = try await recognize(request.strokes, request.modality, .greedy)
                guard mine == generation else { return }
                show(reading, after: nil)
                greedy = reading

                try await penIdle
                if !timing.followsPen { try await sleep(timing.refineDelay) }
                guard mine == generation else { return }
                isRefining = true
            }

            let reading = try await recognize(request.strokes, request.modality, request.decoding)
            guard mine == generation else { return }
            show(reading, after: greedy)
            done = request
        } catch {
            guard mine == generation else { return }
            if !(error is CancellationError) { errorMessage = error.localizedDescription }
        }
        isRefining = false
        pending = nil
        task = nil
    }

    private func show(_ reading: RecognitionResult, after greedy: RecognitionResult?) {
        result = reading
        errorMessage = nil
        change = nil
        guard let text = reading.greedyLatex ?? greedy?.latex, text != reading.latex else { return }
        change = TextChange(
            greedy: text, greedyConfidence: reading.greedyConfidence ?? greedy?.overallConfidence,
            refined: reading.latex, refinedConfidence: reading.overallConfidence)
    }
}
