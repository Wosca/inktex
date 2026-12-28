import Foundation

/// How a sum behaves for large `x`: like `c\cdot b^{x}\cdot x^{p}`. `\sqrt{4x^{2}+x}` grows like `2x`, and `3^{x}+2^{x}` like `3^{x}`.
struct Growth {
    /// `c`
    var factor: Expr
    /// `\ln b`
    var rate = 0.0
    /// `p`
    var power = Rational.zero

    /// - Parameter x: Goes to `\infty`.
    init?(_ e: Expr, by x: String, _ algebra: Algebra) {
        guard let found = Self.growth(e, x, algebra, 0) else { return nil }
        self = found
    }

    /// The limit, which may be infinite.
    func limit(_ algebra: Algebra) -> Expr? {
        if rate < 0 || rate == 0 && power.isNegative { return .zero }
        if rate == 0, power.isZero { return algebra.form(factor).map(algebra.expr) }
        return Self.sign(factor).map { $0 > 0 ? .infinity : .negative(.infinity) }
    }

    private init(_ factor: Expr, _ rate: Double, _ power: Rational) { (self.factor, self.rate, self.power) = (factor, rate, power) }

    private static func sign(_ e: Expr) -> Double? {
        var env = Env()
        let value = e.lanes(&env).v[0]
        return value.isFinite && value != 0 ? (value > 0 ? 1 : -1) : nil
    }

    private static func growth(_ e: Expr, _ x: String, _ algebra: Algebra, _ depth: Int) -> Growth? {
        guard depth < 8 else { return nil }
        func inner(_ e: Expr) -> Growth? { growth(e, x, algebra, depth + 1) }
        guard e.depends(on: x) else { return !e.hasInfinity && sign(e) != nil ? Growth(e, 0, .zero) : nil }
        switch e {
        case .variable: return Growth(.one, 0, .one)
        case .negative(let a): return inner(a).map { Growth($0.factor.negated, $0.rate, $0.power) }
        case .product(let all):
            var result = Growth(.one, 0, .zero)
            for part in all {
                guard let next = inner(part) else { return nil }
                result = Growth(result.factor * next.factor, rounded(result.rate + next.rate), result.power + next.power)
            }
            return result
        case .quotient(let a, let b):
            guard let p = inner(a), let q = inner(b) else { return nil }
            return Growth(.quotient(p.factor, q.factor), rounded(p.rate - q.rate), p.power - q.power)
        case .sum(let all): return sum(all.map(inner), algebra)
        case .root(let a, let n): return n.int.flatMap { n in n > 1 ? inner(a)?.raised(to: Rational(1, n)!) : nil }
        case .function(.exp, let n): return exponential(.e, n, x, algebra)
        case .power(let a, let n):
            guard n.depends(on: x) else { return n.rational.flatMap { inner(a)?.raised(to: $0) } }
            return a.depends(on: x) ? nil : exponential(a, n, x, algebra)
        default: return nil
        }
    }

    /// The part that grows fastest. `nil` if such parts cancel, as in `\sqrt{x^{2}+4x}-x`.
    private static func sum(_ all: [Growth?], _ algebra: Algebra) -> Growth? {
        guard var best = all.first ?? nil else { return nil }
        for next in all.dropFirst() {
            guard let next else { return nil }
            if next.rate == best.rate, next.power == best.power { best.factor = best.factor + next.factor } else if (next.rate, next.power) > (best.rate, best.power) { best = next }
        }
        return algebra.form(best.factor).map(\.isZero) == false && sign(best.factor) != nil ? best : nil
    }

    /// `3^{2x+1} = 3\cdot 9^{x}`
    private static func exponential(_ base: Expr, _ n: Expr, _ x: String, _ algebra: Algebra) -> Growth? {
        guard sign(base) == 1, let f = algebra.form(n), let below = f.bottom.constant, case let line = f.top.coefficients(in: algebra.atom(.variable(x))), line.count == 2, let k = line[1].constant, let start = line[0].constant else { return nil }
        var env = Env()
        let size = base.lanes(&env).v[0]
        return Growth(start.isZero ? .one : .power(base, .quotient(Expr(start), Expr(below))), rounded(log(size) * k.double / below.double), .zero)
    }

    private func raised(to n: Rational) -> Growth? {
        guard n.isInteger || Self.sign(factor) == 1 else { return nil }
        return Growth(.power(factor, Expr(n)), Self.rounded(rate * n.double), power * n)
    }

    /// `2^{2x}` and `4^{x}` are the same.
    private static func rounded(_ rate: Double) -> Double { (rate * 1e10).rounded() / 1e10 }
}
