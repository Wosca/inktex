import XCTest
@testable import InkTeX

final class RecognizerQueueTests: XCTestCase {
    private final class Log: @unchecked Sendable {
        private let lock = NSLock()
        private var entries: [String] = []
        func add(_ entry: String) { lock.withLock { entries.append(entry) } }
        var all: [String] { lock.withLock { entries } }
    }

    private let gate = DispatchSemaphore(value: 0)
    private let log = Log()
    private lazy var queue = ReadingQueue(queue: DispatchQueue(label: "test"))

    /// Occupies the queue until `gate` is signalled.
    private func block() async -> Task<Void, Error> {
        let started = expectation(description: "started")
        let task = Task { [queue, gate, log] in
            try await queue.run(.background) { _ in
                started.fulfill()
                gate.wait()
                log.add("first")
            }
        }
        await fulfillment(of: [started], timeout: 5)
        return task
    }

    private func submit(_ urgency: ReadingQueue.Urgency, _ name: String) async throws -> Task<Void, Error> {
        let task = Task { [queue, log] in try await queue.run(urgency) { _ in log.add(name) } }
        try await Task.sleep(nanoseconds: 30_000_000)
        return task
    }

    func testUrgentWorkGoesFirst() async throws {
        var tasks = [await block()]
        tasks.append(try await submit(.background, "background"))
        tasks.append(try await submit(.refinement, "refinement"))
        tasks.append(try await submit(.reading, "reading 1"))
        tasks.append(try await submit(.reading, "reading 2"))
        tasks.append(try await submit(.live, "live"))
        gate.signal()
        for task in tasks { try await task.value }
        XCTAssertEqual(log.all, ["first", "live", "reading 1", "reading 2", "refinement", "background"])
    }

    private func assertCancelled(_ task: Task<Void, Error>) async {
        do {
            try await task.value
            XCTFail("expected a cancellation")
        } catch { XCTAssertTrue(error is CancellationError, "\(error)") }
    }

    func testCancellingWaitingWork() async throws {
        let blocker = await block()
        let waiting = try await submit(.live, "cancelled")
        waiting.cancel()
        await assertCancelled(waiting) // Returns although the queue is still busy.
        gate.signal()
        try await blocker.value
        XCTAssertEqual(log.all, ["first"])
    }

    func testFinishedButCancelledWorkIsNotReturned() async throws {
        let blocker = await block()
        blocker.cancel()
        gate.signal()
        await assertCancelled(blocker)
        XCTAssertEqual(log.all, ["first"])
    }

    func testClose() async throws {
        let blocker = await block()
        let waiting = try await submit(.live, "waiting")
        queue.close()
        await assertCancelled(waiting)
        gate.signal()
        await assertCancelled(blocker)
        await assertCancelled(try await submit(.live, "late"))
        XCTAssertEqual(log.all, ["first"])
    }

    func testAlreadyCancelledTask() async {
        let task = Task { [queue, log] in
            withUnsafeCurrentTask { $0?.cancel() }
            try await queue.run(.live) { _ in log.add("never") }
        }
        await assertCancelled(task)
        XCTAssertEqual(log.all, [])
    }
}
