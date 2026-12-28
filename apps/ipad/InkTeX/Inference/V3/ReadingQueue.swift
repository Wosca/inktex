import Foundation
import os

/// Runs model work one piece at a time on a serial queue, most urgent first.
///
/// Cancelling the calling task removes waiting work and stops running work, and the call throws `CancellationError`.
final class ReadingQueue: Sendable {
    enum Urgency: Int, Comparable, Sendable {
        /// Readings that nobody is waiting for, from tasks below normal priority.
        case background
        /// Second readings on a page.
        case refinement
        /// First readings on a page.
        case reading
        /// The equation the user is writing right now.
        case live

        static func < (a: Self, b: Self) -> Bool { a.rawValue < b.rawValue }
    }

    private struct Job: Sendable {
        let id: Int
        let urgency: Urgency
        let options: InkOrtRunOptions
        let run: @Sendable () -> Void
        let cancel: @Sendable () -> Void
    }

    private struct State {
        var nextId = 0
        var waiting: [Job] = []
        var running: InkOrtRunOptions?
        var isClosed = false
    }

    private let queue: DispatchQueue
    private let state = OSAllocatedUnfairLock(initialState: State())

    init(queue: DispatchQueue) { self.queue = queue }

    /// `work` passes the options to every model run, so that a cancelled one stops early.
    func run<Output: Sendable>(
        _ urgency: Urgency, _ work: @escaping @Sendable (InkOrtRunOptions) throws -> Output
    ) async throws -> Output {
        let options = try InkOrtRunOptions()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Output, Error>) in
                let cancel: @Sendable () -> Void = { continuation.resume(throwing: CancellationError()) }
                let run: @Sendable () -> Void = {
                    // The queue may not drain its own pool between two jobs.
                    let result = Result { try autoreleasepool { try work(options) } }
                    // A result that arrives after cancellation is stale, even if the run got through.
                    if options.isTerminated { cancel() } else { continuation.resume(with: result) }
                }
                let isQueued = state.withLock { state in
                    if options.isTerminated || state.isClosed { return false }
                    state.waiting.append(Job(id: state.nextId, urgency: urgency, options: options, run: run, cancel: cancel))
                    state.nextId += 1
                    return true
                }
                if isQueued { queue.async { self.runNext() } } else { cancel() }
            }
        } onCancel: {
            // Terminate first: `run` checks this flag before it queues the job.
            options.terminate()
            let job = state.withLock { state in
                state.waiting.firstIndex { $0.options === options }.map { state.waiting.remove(at: $0) }
            }
            job?.cancel()
        }
    }

    /// Cancels everything and refuses new work.
    func close() {
        let (waiting, running) = state.withLock { state in
            defer { state.waiting = [] }
            state.isClosed = true
            return (state.waiting, state.running)
        }
        running?.terminate()
        waiting.forEach { $0.cancel() }
    }

    /// Called once per queued job, but picks the most urgent one, not necessarily the one it was called for.
    private func runNext() {
        let job = state.withLock { state -> Job? in
            guard let next = state.waiting.indices.min(by: {
                let (a, b) = (state.waiting[$0], state.waiting[$1])
                return a.urgency != b.urgency ? a.urgency > b.urgency : a.id < b.id
            }) else { return nil }
            let job = state.waiting.remove(at: next)
            state.running = job.options
            return job
        }
        guard let job else { return }
        job.run()
        state.withLock { $0.running = nil }
    }
}
