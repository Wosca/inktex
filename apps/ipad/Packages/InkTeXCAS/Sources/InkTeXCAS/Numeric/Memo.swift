import Foundation

/// Results that take long to find by numbers. One line is compared in many ways, always at the same points, so most of them are asked for again.
final class Memo<Value>: @unchecked Sendable {
    struct Key: Hashable {
        enum Kind { case sum, product, integral, roots }

        var kind: Kind
        var exprs: [Expr]
        var name: String
        var numbers: [Double]
        var rough: Set<Rational>

        /// `nil` if there are letters without a value.
        init?(_ kind: Kind, _ exprs: [Expr], _ name: String, _ more: [Lanes], _ env: Env) {
            (self.kind, self.exprs, self.name, numbers, rough) = (kind, exprs, name, [env.sign], env.rough)
            let names = exprs.variables.subtracting([name]).sorted(), values = names.compactMap { env[$0] }
            guard values.count == names.count else { return nil }
            for lanes in more + values {
                for i in 0..<8 {
                    numbers.append(lanes.v[i])
                    numbers.append(lanes.e[i])
                }
            }
            if numbers.contains(where: \.isNaN) { return nil }
        }
    }

    private let lock = NSLock(), capacity: Int
    private var known: [Key: Value] = [:]

    init(capacity: Int) { self.capacity = capacity }

    /// The value for `key`. What is left unfinished because the time is over does not count.
    func value(_ key: Key?, isWhole: Bool = true, _ work: () -> Value) -> Value {
        guard let key else { return work() }
        lock.lock()
        let old = known[key]
        lock.unlock()
        if let old { return old }
        let result = work()
        if isWhole, !Deadline.isOver {
            lock.lock()
            if known.count >= capacity { known.removeAll(keepingCapacity: true) }
            known[key] = result
            lock.unlock()
        }
        return result
    }
}

private let sums = Memo<Lanes>(capacity: 600), roots = Memo<[Double]?>(capacity: 2000), scans = Memo<Scan>(capacity: 500)

extension Memo where Value == Lanes {
    /// A sum or an integral of `body` over `name`. Inside of another one, every point is a new one.
    static func value(_ kind: Key.Kind, _ body: Expr, _ name: String, _ from: Lanes, _ to: Lanes, _ env: inout Env, _ work: (inout Env) -> Lanes) -> Lanes {
        if env.isInside { return work(&env) }
        return sums.value(Key(kind, [body], name, [from, to], env), isWhole: env.work > 3000) { work(&env) }
    }
}

extension Memo where Value == Scan {
    /// The zeros and poles of `f`. The equations of a page are solved again for every line below them.
    static func scan(_ f: Expr, _ name: String, _ env: Env, _ work: () -> Scan) -> Scan {
        scans.value(Key(.roots, [f], name, [], env), work)
    }
}

extension Memo where Value == [Double]? {
    /// The roots of `left = right`.
    static func roots(_ left: Expr, _ right: Expr, _ name: String, _ env: Env, _ work: () -> [Double]?) -> [Double]? {
        InkTeXCAS.roots.value(Key(.roots, [left, right], name, [], env), work)
    }
}
