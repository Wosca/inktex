import XCTest
@testable import InkTeX

@MainActor
final class ShellReaderTests: ShellTestCase {
    /// Time that moves only when the test says so.
    private final class Clock: @unchecked Sendable {
        private let lock = NSLock()
        private var now = Duration.zero
        private var sleepers: [UUID: (end: Duration, wake: CheckedContinuation<Void, Error>)] = [:]

        func sleep(_ duration: Duration) async throws {
            let id = UUID()
            try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { continuation in
                    let error: Bool? = lock.withLock {
                        if Task.isCancelled { return true }
                        if duration <= .zero { return false }
                        sleepers[id] = (now + duration, continuation)
                        return nil
                    }
                    if error == true { continuation.resume(throwing: CancellationError()) }
                    if error == false { continuation.resume() }
                }
            } onCancel: {
                lock.withLock { sleepers.removeValue(forKey: id) }?.wake.resume(throwing: CancellationError())
            }
        }

        func advance(_ milliseconds: Int) {
            let due = lock.withLock {
                now += .milliseconds(milliseconds)
                let due = sleepers.filter { $0.value.end <= now }
                due.keys.forEach { sleepers[$0] = nil }
                return due
            }
            due.values.forEach { $0.wake.resume() }
        }
    }

    /// Answers when the test says so, and ignores cancellation like the v1/v2 engine.
    private final class Recognizer {
        var calls: [(count: Int, decoding: DecodingMode, answer: CheckedContinuation<RecognitionResult, Error>)] = []

        func read(_ strokes: [RawStroke], _ modality: ModalityMode, _ decoding: DecodingMode) async throws -> RecognitionResult {
            try await withCheckedThrowingContinuation { calls.append((strokes.count, decoding, $0)) }
        }
    }

    private var clock: Clock!
    private var recognizer: Recognizer!
    private var reader: EquationReader!

    override func setUp() async throws {
        clock = Clock()
        recognizer = Recognizer()
        reader = EquationReader(recognize: recognizer.read, sleep: { [clock] in try await clock!.sleep($0) })
    }

    private func request(_ strokes: Int = 1, timing: EquationReader.Timing = .v3) -> EquationReader.Request {
        EquationReader.Request(
            strokes: Array(repeating: RawStroke(points: []), count: strokes), modality: .bimodal, decoding: .beamR2L,
            timing: timing, twoPhase: true)
    }

    private func result(_ latex: String, _ confidence: Float, _ decoding: DecodingMode) -> RecognitionResult {
        RecognitionResult(
            latex: latex, decodedTokens: [], overallConfidence: confidence, totalMs: 12, encodeMs: 0, decodeMs: 5, r2lMs: 0,
            strokeCount: 1, pointCount: 1, stripHeight: 0, stripWidth: 0, visionGridW: 0, visionGridH: 0, stripLumBytes: [],
            stripOrderBytes: [], modality: .bimodal, decodingMode: decoding, r2lUsed: false, r2lChangedWinner: false,
            prefixVerifiedCount: 0, encoderCacheHit: false, beams: [], truncated: false, isV2Model: false, chunkBucket: nil,
            activeProfileName: nil, usedWriterStyle: false, usedLoRAAdapter: false, matchedCorrectionCache: false)
    }

    /// Lets every task that can run do so.
    private func settle() async throws { try await Task.sleep(for: .milliseconds(30)) }

    private func advance(_ milliseconds: Int) async throws {
        try await settle()
        clock.advance(milliseconds)
        try await settle()
    }

    func testGreedyThenRefined() async throws {
        reader.read(request())
        try await advance(119)
        XCTAssertEqual(recognizer.calls.count, 0)
        try await advance(1)
        XCTAssertEqual(recognizer.calls.map(\.decoding), [.greedy])
        recognizer.calls[0].answer.resume(returning: result("x", 0.6, .greedy))
        try await advance(229)
        XCTAssertEqual(reader.result?.latex, "x")
        XCTAssertNil(reader.change)
        XCTAssertEqual(recognizer.calls.count, 1, "349 ms after the pen lifted")
        try await advance(1)
        XCTAssertEqual(recognizer.calls.map(\.decoding), [.greedy, .beamR2L])
        XCTAssertTrue(reader.isRefining)
        recognizer.calls[1].answer.resume(returning: result("y", 0.9, .beamR2L))
        try await settle()
        XCTAssertEqual(reader.result?.latex, "y")
        XCTAssertEqual(
            reader.change, .init(greedy: "x", greedyConfidence: 0.6, refined: "y", refinedConfidence: 0.9))
        XCTAssertFalse(reader.isRefining)
        XCTAssertNil(reader.pending)
    }

    func testSameTextIsNoChange() async throws {
        reader.read(request())
        try await advance(350)
        recognizer.calls[0].answer.resume(returning: result("x", 0.6, .greedy))
        try await settle()
        recognizer.calls[1].answer.resume(returning: result("x", 0.9, .beamR2L))
        try await settle()
        XCTAssertEqual(reader.result?.overallConfidence, 0.9)
        XCTAssertNil(reader.change)
    }

    func testTheSameInkIsReadOnce() async throws {
        reader.read(request())
        try await advance(100)
        reader.read(request())
        try await advance(20)
        XCTAssertEqual(recognizer.calls.count, 1, "a repeated change does not restart the wait")
        recognizer.calls[0].answer.resume(returning: result("x", 0.6, .greedy))
        try await advance(230)
        recognizer.calls[1].answer.resume(returning: result("x", 0.9, .beamR2L))
        try await settle()
        reader.read(request())
        try await advance(1000)
        XCTAssertEqual(recognizer.calls.count, 2)
        reader.clear()
        reader.read(request())
        try await advance(120)
        XCTAssertEqual(recognizer.calls.count, 3, "cleared ink counts as new")
        recognizer.calls[2].answer.resume(throwing: CancellationError())
        try await settle()
    }

    func testANewStrokeMakesOlderAnswersStale() async throws {
        reader.read(request(1))
        try await advance(120)
        reader.read(request(2))
        try await settle()
        recognizer.calls[0].answer.resume(returning: result("old", 1, .greedy))
        try await advance(120)
        XCTAssertNil(reader.result)
        XCTAssertEqual(recognizer.calls.map(\.count), [1, 2])
        recognizer.calls[1].answer.resume(returning: result("new", 1, .greedy))
        try await settle()
        XCTAssertEqual(reader.result?.latex, "new")
    }

    func testAStaleRefinementIsDropped() async throws {
        reader.read(request(1))
        try await advance(350)
        recognizer.calls[0].answer.resume(returning: result("x", 0.6, .greedy))
        try await settle()
        reader.penDown()
        XCTAssertFalse(reader.isRefining)
        recognizer.calls[1].answer.resume(returning: result("stale", 0.9, .beamR2L))
        try await settle()
        XCTAssertEqual(reader.result?.latex, "x")
    }

    func testPenDownHoldsAndPenUpContinues() async throws {
        reader.read(request())
        try await settle()
        reader.penDown()
        try await advance(1000)
        XCTAssertEqual(recognizer.calls.count, 0)
        reader.penUp()
        try await advance(120)
        XCTAssertEqual(recognizer.calls.count, 1)
    }

    func testOlderModelsKeepTheirTiming() async throws {
        reader.read(request(timing: .legacy))
        try await settle()
        reader.penDown()
        try await advance(239)
        XCTAssertEqual(recognizer.calls.count, 0)
        try await advance(1)
        XCTAssertEqual(recognizer.calls.count, 1)
        try await advance(1000)
        recognizer.calls[0].answer.resume(returning: result("x", 1, .greedy))
        try await advance(549)
        XCTAssertEqual(recognizer.calls.count, 1, "counts from the greedy result")
        try await advance(1)
        XCTAssertEqual(recognizer.calls.count, 2)
        recognizer.calls[1].answer.resume(returning: result("x", 1, .beamR2L))
        try await settle()
    }

    func testClearAndErrors() async throws {
        reader.read(request())
        try await advance(120)
        reader.clear()
        recognizer.calls[0].answer.resume(returning: result("x", 1, .greedy))
        try await settle()
        XCTAssertNil(reader.result)

        reader.read(request())
        try await advance(120)
        recognizer.calls[1].answer.resume(throwing: InstallError.noManifest)
        try await settle()
        XCTAssertEqual(reader.errorMessage, InstallError.noManifest.errorDescription)

        reader.read(request())
        try await advance(120)
        recognizer.calls[2].answer.resume(throwing: CancellationError())
        try await settle()
        XCTAssertNil(reader.pending)
    }

    func testPerformanceTextShowsADashForWhatIsNotMeasured() {
        let empty = PerfText(snapshot: PerfSnapshot())
        XCTAssertEqual(Set(empty.rows.map(\.value)), ["–"])
        XCTAssertEqual(empty.ram, "–")

        var snapshot = PerfSnapshot(
            result: result("y", 0.9, .beamR2L),
            change: .init(greedy: "x", greedyConfidence: 0.6, refined: "y", refinedConfidence: 0.9), recognizer: nil)
        snapshot.coordinatorMs = 30
        let rows = Dictionary(uniqueKeysWithValues: PerfText(snapshot: snapshot).rows.map { ($0.title, $0.value) })
        XCTAssertEqual(rows["Total"], "42 ms")
        XCTAssertEqual(rows["Decode"], "5.0 ms")
        XCTAssertEqual(rows["Encode"], "–")
        XCTAssertEqual(rows["Per token"], "–")
        XCTAssertEqual(rows["Greedy → refined"], "60% → 90%")
        XCTAssertEqual(rows["Text after refining"], "Changed")
    }
}
