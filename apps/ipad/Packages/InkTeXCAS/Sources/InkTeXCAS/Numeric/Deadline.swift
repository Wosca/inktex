import Foundation

/// The time by which the current thread has to be done with a line. Loops that can run long look at it and give up,
/// which leaves the line unmarked. This is what keeps odd input from holding up the page.
enum Deadline {
    private static let key: pthread_key_t = {
        var key = pthread_key_t()
        pthread_key_create(&key) { pointer in
            // The parameter is optional on some systems only.
            let pointer: UnsafeMutableRawPointer? = pointer
            pointer?.deallocate()
        }
        return key
    }()

    private static var slot: UnsafeMutablePointer<UInt64> {
        if let known = pthread_getspecific(key) { return known.assumingMemoryBound(to: UInt64.self) }
        let new = UnsafeMutablePointer<UInt64>.allocate(capacity: 1)
        new.initialize(to: .max)
        pthread_setspecific(key, new)
        return new
    }

    static var now: UInt64 {
        #if DEBUG
        if pace > 0 {
            looks += 1
            return looks * pace
        }
        #endif
        return DispatchTime.now().uptimeNanoseconds
    }

    #if DEBUG
    /// Nanoseconds that every look at the clock takes. With it the time is over at the same place in every run, which is what tests need.
    static var pace: UInt64 = 0
    private static var looks: UInt64 = 0
    #endif

    static var isOver: Bool {
        let end = slot.pointee
        return end != .max && now > end
    }

    /// Runs `body` with a limit, or the one already set if that is sooner.
    static func limited<T>(milliseconds: Double, _ body: () -> T) -> (value: T, isOver: Bool) {
        let slot = slot, outer = slot.pointee
        slot.pointee = min(outer, now + UInt64(milliseconds * 1e6))
        defer { slot.pointee = outer }
        let value = body()
        return (value, isOver)
    }
}
