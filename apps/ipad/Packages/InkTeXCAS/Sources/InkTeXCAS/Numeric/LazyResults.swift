/// The results of a closure one after the other, as far as they are asked for.
///
/// `lazy.compactMap` calls its closure twice for every result and stops the app if the second call gives `nil`,
/// as it does where the time was over in between.
struct LazyResults<Base: Sequence, Result>: Sequence, IteratorProtocol {
    fileprivate var base: Base.Iterator
    fileprivate let transform: (Base.Element) -> Result?

    mutating func next() -> Result? {
        while let element = base.next() {
            if let result = transform(element) { return result }
        }
        return nil
    }

    var first: Result? {
        var copy = self
        return copy.next()
    }
}

extension Sequence {
    func lazyCompactMap<Result>(_ transform: @escaping (Element) -> Result?) -> LazyResults<Self, Result> {
        LazyResults(base: makeIterator(), transform: transform)
    }
}
