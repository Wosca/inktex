import Foundation

/// A thread with room for deep recursion. Expressions are read and compared part by part, however deep they are nested,
/// and the threads that Swift tasks and Dispatch queues run on only have 512 KB of stack.
final class Worker: @unchecked Sendable {
    static let shared = Worker()

    private let lock = NSLock(), start = DispatchSemaphore(value: 0), end = DispatchSemaphore(value: 0)
    private var job: (() -> Void)?
    private var thread: Thread?

    private init() {
        let thread = Thread { [unowned self] in
            while true {
                start.wait()
                #if canImport(ObjectiveC)
                autoreleasepool { job?() }
                #else
                job?()
                #endif
                end.signal()
            }
        }
        thread.name = "InkTeXCAS"
        thread.stackSize = 16 << 20
        thread.qualityOfService = .userInitiated
        self.thread = thread
        thread.start()
    }

    /// Runs `body` on the thread and waits for it.
    func run<T>(_ body: () -> T) -> T {
        if Thread.current === thread { return body() }
        lock.lock()
        defer { lock.unlock() }
        var result: T?
        withoutActuallyEscaping(body) { body in
            job = { result = body() }
            start.signal()
            end.wait()
            job = nil
        }
        return result!
    }
}
