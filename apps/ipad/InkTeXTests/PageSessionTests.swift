import Combine
import XCTest
@testable import InkTeX

/// Puts strokes into groups by the hundred of their x position.
private final class FakeCoordinator: PageAnalyzing, @unchecked Sendable {
    private let lock = NSLock()
    private var _calls = 0
    var calls: Int { lock.withLock { _calls } }
    var delay = Duration.zero
    /// Finishes late on purpose instead of stopping when cancelled.
    var ignoresCancellation = false
    var error: Error?

    func analyze(_ strokes: [RawStroke]) async throws -> PageAnalysis {
        let call = lock.withLock { _calls += 1; return _calls }
        if ignoresCancellation, call == 1 {
            await withCheckedContinuation { done in DispatchQueue.global().asyncAfter(deadline: .now() + 0.2) { done.resume() } }
        } else {
            try await Task.sleep(for: delay)
        }
        if let error { throw error }
        let columns = strokes.map { Int($0.points[0].x / 100) }
        let groups = Grouping.numbered(columns)
        var analysis = PageAnalysis()
        for group in 0...(groups.max() ?? 0) {
            analysis.groups.append(.init(strokes: groups.indices.filter { groups[$0] == group }, kind: .equation))
        }
        analysis.timings.visionMs = 12
        return analysis
    }
}

private final class FakeRecognizer: EquationRecognizing, @unchecked Sendable {
    private let lock = NSLock()
    private var _greedy: [Int] = [], _refined: [Int] = [], _cancelled = 0
    /// Column (x / 100) of each equation, in the order it was read.
    var greedy: [Int] { lock.withLock { _greedy } }
    var refined: [Int] { lock.withLock { _refined } }
    var cancelled: Int { lock.withLock { _cancelled } }
    var refineDelay = Duration.zero
    var failingColumn: Int?
    /// Fails only when it is read for the second time.
    var unrefinableColumn: Int?
    /// What the refined reading of a column says.
    var texts: [Int: String] = [:]

    func readGreedy(_ strokes: [RawStroke]) async throws -> EquationReading {
        let column = Int(strokes[0].points[0].x / 100)
        lock.withLock { _greedy.append(column) }
        if column == failingColumn { throw InkOrtError.invalidArgument("test") }
        return reading("g\(column).\(strokes.count)")
    }

    func readRefined(_ strokes: [RawStroke]) async throws -> EquationReading {
        do { try await Task.sleep(for: refineDelay) } catch {
            lock.withLock { _cancelled += 1 }
            throw error
        }
        let column = Int(strokes[0].points[0].x / 100)
        lock.withLock { _refined.append(column) }
        if column == unrefinableColumn { throw InkOrtError.invalidArgument("test") }
        return reading(texts[column] ?? "r\(column).\(strokes.count)", .refined)
    }
}

private final class LastMade: @unchecked Sendable { weak var coordinator: FakeCoordinator? }

private final class ModelSource: @unchecked Sendable {
    private let coordinator: FakeCoordinator
    var isBroken = false
    init(_ coordinator: FakeCoordinator) { self.coordinator = coordinator }
    func make() throws -> FakeCoordinator {
        if isBroken { throw PageCoordinatorError.incompleteBundle("vision") }
        return coordinator
    }
}

@MainActor
final class PageSessionTests: XCTestCase {
    private var coordinator: FakeCoordinator!
    private var recognizer: FakeRecognizer!
    private var a: RawStroke { boxStroke(0, 0) }
    private var b: RawStroke { boxStroke(100, 0) }
    private var c: RawStroke { boxStroke(200, 0) }

    override func setUp() async throws {
        coordinator = FakeCoordinator()
        recognizer = FakeRecognizer()
    }

    private func makeSession(settle: Int = 5, idle: Int = 20, unfinished: Int = 1, hasRecognizer: Bool = true) async -> PageSession {
        let coordinator = coordinator!, recognizer = recognizer!
        let session = PageSession(
            recognizer: { hasRecognizer ? recognizer : nil },
            pace: .init(settle: .milliseconds(settle), idle: .milliseconds(idle), unfinished: .milliseconds(unfinished))) { coordinator }
        await session.load()
        return session
    }

    private func wait(_ what: String, _ condition: () -> Bool, line: UInt = #line) async {
        for _ in 0..<600 {
            if condition() { return }
            try? await Task.sleep(for: .milliseconds(5))
        }
        XCTFail("Timed out: \(what)", line: line)
    }

    private func latex(_ session: PageSession) -> [String?] { session.content.objects.map(\.latex) }

    func testReadsGreedyThenRefined() async {
        let session = await makeSession(idle: 200)
        XCTAssertEqual(session.status, .ready)
        session.strokesChanged([a, b])
        await wait("greedy") { self.latex(session) == ["g0.1", "g1.1"] }
        XCTAssertEqual(session.perf.phase, .greedy)
        XCTAssertEqual(session.perf.timings?.totalMs, 20)
        XCTAssertEqual(session.perf.coordinatorMs, 12)
        XCTAssertEqual([session.perf.cacheHits, session.perf.cacheMisses], [0, 2])
        await wait("refined") { self.latex(session) == ["r0.1", "r1.1"] }
        XCTAssertEqual(session.perf.phase, .refined)
        XCTAssertEqual(session.content.objects[0].greedy?.latex, "g0.1")
        await wait("end") { !session.isWorking }
    }

    func testOnlyChangedGroupsAreReadAgain() async {
        let session = await makeSession()
        session.strokesChanged([a, b, c])
        await wait("first pass") { self.recognizer.refined.count == 3 && !session.isWorking }
        session.strokesChanged([a, b, c, boxStroke(110, 40)])
        await wait("second pass") { self.latex(session) == ["r0.1", "r1.2", "r2.1"] }
        XCTAssertEqual(recognizer.greedy.count, 4)
        XCTAssertEqual(recognizer.greedy.last, 1)
        XCTAssertEqual([session.perf.cacheHits, session.perf.cacheMisses], [2, 1])

        // Undo brings the old strokes back, and their reading with them.
        await wait("idle") { !session.isWorking }
        session.strokesChanged([a, b, c])
        await wait("undo") { self.latex(session) == ["r0.1", "r1.1", "r2.1"] }
        XCTAssertEqual(recognizer.greedy.count, 4)
    }

    func testReadsNearestToThePenFirst() async {
        let session = await makeSession()
        session.strokesChanged([a, boxStroke(500, 0), c, boxStroke(300, 0)])
        await wait("greedy") { self.recognizer.greedy.count == 4 }
        XCTAssertEqual(recognizer.greedy, [3, 2, 5, 0])
        _ = session
    }

    func testANewStrokeCancelsRefinement() async {
        recognizer.refineDelay = .seconds(5)
        let session = await makeSession(idle: 1)
        session.strokesChanged([a])
        await wait("refining") { self.latex(session) == ["g0.1"] && session.isWorking }
        try? await Task.sleep(for: .milliseconds(60))
        session.strokesChanged([a, b])
        await wait("cancelled") { self.recognizer.cancelled == 1 }
        await wait("second reading") { self.latex(session) == ["g0.1", "g1.1"] }
        XCTAssertEqual(recognizer.refined, [])
        session.unload()
    }

    func testQuickStrokesShareOnePass() async {
        let session = await makeSession(settle: 80)
        for strokes in [[a], [a, b], [a, b, c]] { session.strokesChanged(strokes) }
        await wait("reading") { self.latex(session).compactMap { $0 }.count == 3 }
        XCTAssertEqual(coordinator.calls, 1)
    }

    func testAStalePassNeverOverwritesANewerOne() async {
        coordinator.ignoresCancellation = true
        let session = await makeSession(settle: 1)
        session.strokesChanged([a])
        await wait("first pass started") { self.coordinator.calls == 1 }
        session.strokesChanged([a, b, c])
        await wait("second pass") { session.content.objects.count == 3 }
        try? await Task.sleep(for: .milliseconds(300))
        XCTAssertEqual(session.content.objects.count, 3)
        XCTAssertEqual(coordinator.calls, 2)
    }

    func testAnEditWinsUntilTheStrokesChange() async {
        let session = await makeSession()
        session.strokesChanged([a, b])
        await wait("first pass") { self.recognizer.refined.count == 2 && !session.isWorking }
        session.setEdit(" x ", for: session.content.objects[0].id)
        XCTAssertEqual(latex(session), ["x", "r1.1"])
        session.invalidateReadings()
        XCTAssertEqual(latex(session), ["x", nil])
        await wait("read again") { self.recognizer.refined.count == 3 }
        XCTAssertEqual(latex(session), ["x", "r1.1"])

        session.strokesChanged([a, b, boxStroke(10, 40)])
        await wait("changed strokes") { self.latex(session) == ["r0.2", "r1.1"] }
    }

    func testRemovingAnEditGoesBackToTheModel() async {
        let session = await makeSession()
        session.strokesChanged([a])
        await wait("first pass") { self.latex(session) == ["r0.1"] }
        let id = session.content.objects[0].id
        session.setEdit("x", for: id)
        session.setEdit(nil, for: id)
        XCTAssertEqual(latex(session), ["r0.1"])
        XCTAssertEqual(recognizer.greedy.count, 1)
    }

    func testClearingThePageStopsEverything() async {
        coordinator.delay = .milliseconds(50)
        let session = await makeSession()
        session.strokesChanged([a])
        session.strokesChanged([])
        try? await Task.sleep(for: .milliseconds(120))
        XCTAssertEqual(session.content, PageContent())
        XCTAssertFalse(session.isWorking)
        XCTAssertEqual(recognizer.greedy, [])
    }

    func testOneFailureDoesNotStopTheOthers() async {
        recognizer.failingColumn = 1
        let session = await makeSession()
        session.strokesChanged([a, b, c])
        await wait("others") { self.latex(session) == ["r0.1", nil, "r2.1"] }
        XCTAssertTrue(session.content.objects[1].readingFailed)
        XCTAssertNil(session.problem)
    }

    /// Two lines of working below each other, the second one wrong.
    private func writeASlip() -> [RawStroke] {
        recognizer.texts = [0: "2x=6", 1: "x=4"]
        return [boxStroke(60, 0), boxStroke(100, 60)]
    }

    func testTheRestIsCheckedWhenOneEquationCannotBeRefined() async {
        recognizer.unrefinableColumn = 5
        let strokes = writeASlip(), session = await makeSession()
        session.strokesChanged(strokes + [boxStroke(500, 0)])
        await wait("review") { session.review.mistakes == 1 }
        XCTAssertEqual(latex(session), ["2x=6", "x=4", "g5.1"])
    }

    /// The line under the pen may be half written, however long the check has been done.
    func testNothingIsCalledWrongWhileThePenMoves() async {
        let session = await makeSession(settle: 200, unfinished: 1500)
        var strokes = writeASlip()
        session.strokesChanged(strokes)
        await wait("check") { session.perf.checkedLines == 2 }
        XCTAssertFalse(session.review.isFinal)
        for i in 0..<40 {
            strokes.append(boxStroke(100 + Double(i), 62))
            session.strokesChanged(strokes)
            try? await Task.sleep(for: .milliseconds(50))
            XCTAssertEqual(session.review.mistakes, 0)
        }
        await wait("review") { session.review.mistakes == 1 }
        XCTAssertTrue(session.review.isFinal)
    }

    func testMarksStayWhileANewLineIsRead() async {
        let session = await makeSession(idle: 150)
        let slip = writeASlip()
        session.strokesChanged(slip)
        await wait("review") { session.review.mistakes == 1 }
        var seen = Set<Int>()
        let watching = session.$review.sink { seen.insert($0.mistakes) }
        session.strokesChanged(slip + [boxStroke(900, 0)])
        await wait("new line") { session.content.equations.count == 3 && session.review.isFinal }
        XCTAssertEqual(seen, [1])
        watching.cancel()
    }

    func testAnExerciseWithWorkingBelowIsNotAskedForTheNextStep() async {
        let session = await makeSession()
        session.strokesChanged(writeASlip())
        await wait("review") { session.review.isFinal && session.review.mistakes == 1 }
        let withStep = await session.remark(on: session.content.equations[0])
        XCTAssertEqual(withStep, "The line below is checked against this one.")
        session.strokesChanged([writeASlip()[0]])
        await wait("one line") { session.review.isFinal && session.content.equations.count == 1 }
        let alone = await session.remark(on: session.content.equations[0])
        XCTAssertEqual(alone, "This is an equation for $x$. Write the next step below it.")
    }

    func testNewInkIsKnownUntilThePageIsAnalysed() async {
        let session = await makeSession(settle: 60)
        session.strokesChanged([a])
        await wait("first line") { session.content.equations.count == 1 }
        XCTAssertEqual(session.freshInk, [])
        session.strokesChanged([a, b])
        XCTAssertEqual(session.freshInk, [[b].bounds])
        XCTAssertTrue(ChipLayout.covers([1: [b].bounds.offsetBy(dx: 5, dy: 0)], session.freshInk))
        XCTAssertFalse(ChipLayout.covers([1: [a].bounds], session.freshInk))
        await wait("second line") { session.content.equations.count == 2 }
        XCTAssertEqual(session.freshInk, [])
    }

    func testWithoutRecognizerThePageIsStillGrouped() async {
        let session = await makeSession(hasRecognizer: false)
        session.strokesChanged([a, b])
        await wait("groups") { session.content.objects.count == 2 && !session.isWorking }
        XCTAssertFalse(session.hasRecognizer)
        XCTAssertEqual(latex(session), [nil, nil])
    }

    func testReportsACoordinatorError() async {
        coordinator.error = PageCoordinatorError.tooManyStrokes(2000, limit: 1200)
        let session = await makeSession()
        session.strokesChanged([a])
        await wait("problem") { session.problem != nil }
        XCTAssertFalse(session.isWorking)
        XCTAssertEqual(session.status, .ready)
    }

    func testUnloadFreesTheModelAndTheNextStrokeLoadsIt() async {
        let made = LastMade()
        let session = PageSession(recognizer: { nil }, pace: .init(settle: .milliseconds(1), idle: .milliseconds(1))) {
            let coordinator = FakeCoordinator()
            made.coordinator = coordinator
            return coordinator
        }
        await session.load()
        XCTAssertTrue(session.isLoaded)
        XCTAssertNotNil(made.coordinator)
        session.strokesChanged([a])
        await wait("groups") { session.content.objects.count == 1 && !session.isWorking }
        session.unload()
        XCTAssertFalse(session.isLoaded)
        await wait("freed") { made.coordinator == nil }
        session.strokesChanged([a, b])
        await wait("loaded again") { session.content.objects.count == 2 }
    }

    func testAMemoryWarningFreesTheModelButKeepsThePage() async {
        let session = await makeSession()
        session.strokesChanged([a, b])
        await wait("first pass") { self.recognizer.refined.count == 2 && !session.isWorking }
        await wait("measured") { session.perf.memory.trimmedMB != nil }
        XCTAssertGreaterThan(session.perf.memory.pagePeakMB ?? 0, 0)
        NotificationCenter.default.post(name: UIApplication.didReceiveMemoryWarningNotification, object: nil)
        XCTAssertFalse(session.isLoaded)
        XCTAssertEqual(session.status, .ready)
        XCTAssertEqual(latex(session), ["r0.1", "r1.1"])
        session.invalidateReadings()
        await wait("read again without the page model") { self.latex(session) == ["r0.1", "r1.1"] && !session.isWorking }
        XCTAssertEqual(coordinator.calls, 1)
        session.strokesChanged([a, b, c])
        await wait("loaded again") { self.latex(session).compactMap { $0 }.count == 3 }
        XCTAssertTrue(session.isLoaded)
    }

    func testMissingAndBrokenModel() async {
        let missing = PageSession(recognizer: { nil }, pace: .init()) { nil }
        await missing.load()
        XCTAssertEqual(missing.status, .missingModel)
        missing.strokesChanged([a])
        XCTAssertFalse(missing.isWorking)

        let broken = PageSession(recognizer: { nil }, pace: .init()) { throw PageCoordinatorError.incompleteBundle("vision") }
        await broken.load()
        XCTAssertEqual(broken.status, .failed("The page model is incomplete: vision is missing."))
    }

    func testAFailedReloadClearsTheOldPage() async {
        let models = ModelSource(coordinator)
        let session = PageSession(recognizer: { nil }, pace: .init(settle: .milliseconds(1), idle: .milliseconds(1))) {
            try models.make()
        }
        session.strokesChanged([a, b])
        await session.load()
        await wait("groups") { session.content.objects.count == 2 }
        models.isBroken = true
        await session.load()
        XCTAssertEqual(session.content.objects.count, 0)
    }

    func testRelationsStopAtTheGroupLimit() {
        let limit = PageCoordinatorEngine.maxRelatedGroups
        XCTAssertTrue(PageCoordinatorEngine.pairs(groupCount: 1).isEmpty)
        XCTAssertEqual(PageCoordinatorEngine.pairs(groupCount: 3).map { [$0.0, $0.1] }, [[0, 1], [0, 2], [1, 0], [1, 2], [2, 0], [2, 1]])
        XCTAssertEqual(PageCoordinatorEngine.pairs(groupCount: limit).count, limit * (limit - 1))
        XCTAssertTrue(PageCoordinatorEngine.pairs(groupCount: limit + 1).isEmpty)
    }

    func testStrokesWrittenBeforeTheModelLoadedAreAnalysed() async {
        let coordinator = coordinator!
        let session = PageSession(recognizer: { nil }, pace: .init(settle: .milliseconds(1), idle: .milliseconds(1))) { coordinator }
        session.strokesChanged([a, b])
        XCTAssertEqual(session.content.objects.count, 0)
        await session.load()
        await wait("groups") { session.content.objects.count == 2 }
    }
}
