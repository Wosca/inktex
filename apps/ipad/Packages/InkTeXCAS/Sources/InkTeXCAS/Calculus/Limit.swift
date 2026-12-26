import Foundation

extension Expr {
    /// The limit, `infinity` or `-infinity`, or `nil` if it is not found or does not exist.
    func exactLimit(by x: String, to target: Expr, side: Int, _ algebra: Algebra) -> Expr? {
        guard size(limit: 120) < 120, variables.isSubset(of: [x]), target.variables.isEmpty else { return nil }
        return Limits(x: x, target: target, side: side, algebra: algebra).value(of: self, depth: 0)
    }
}

struct Limits {
    let x: String
    let target: Expr
    let side: Int
    let algebra: Algebra

    private var isAtInfinity: Bool { target.unsigned.1 == .infinity }

    private func number(_ e: Expr) -> Double? {
        var env = Env()
        let value = e.lanes(&env).v[0]
        return value.isNaN ? nil : value
    }

    func value(of e: Expr, depth: Int) -> Expr? {
        guard depth < 6 else { return nil }
        if !e.depends(on: x) { return e }
        // Put the value in first.
        if !isAtInfinity {
            let direct = e.replacing(x, with: target)
            if let value = number(direct), value.isFinite, isContinuous(e, near: value), let f = algebra.form(direct) { return algebra.expr(f) }
        }
        // Cancel what is common.
        if let f = algebra.form(e) {
            let shorter = algebra.expr(f)
            if !isAtInfinity, shorter != e {
                let direct = shorter.replacing(x, with: target)
                if let value = number(direct), value.isFinite, isContinuous(e, near: value), let g = algebra.form(direct) { return algebra.expr(g) }
            }
            if isAtInfinity, let result = dominant(f) { return result }
            if !isAtInfinity, let result = pole(shorter) { return result }
        }
        switch e {
        case .sum(let all):
            let parts = all.map { value(of: $0, depth: depth + 1) }
            if parts.allSatisfy({ $0 != nil && !$0!.isInfinite }), let f = algebra.form(.add(parts.map { $0! })) { return algebra.expr(f) }
            // One infinity, or several of the same sign.
            let infinite = Set(parts.compactMap { $0 }.filter(\.isInfinite))
            if parts.allSatisfy({ $0 != nil }), infinite.count == 1 { return infinite.first }
            // \sqrt{x+2}-\sqrt{x}: over the sum of the two
            if infinite.count == 2, all.count == 2, e.contains(where: { if case .root = $0 { return true } else { return false } }), depth < 3 {
                let (a, b) = (all[0], all[1].negated)
                if let top = algebra.form(.power(a, 2) - .power(b, 2)).map(algebra.expr), top.size(limit: 60) < 60, let p = value(of: top, depth: depth + 1) {
                    if !p.isInfinite { return .zero }
                    // Both over x
                    let over = Expr.variable(x)
                    func divided(_ e: Expr) -> Expr {
                        if case .root(let u, 2) = e.unsigned.1, let f = algebra.form(.quotient(u, .power(over, 2))) { return e.unsigned.isNegative ? .negative(.root(algebra.expr(f), index: 2)) : .root(algebra.expr(f), index: 2) }
                        return algebra.form(.quotient(e, over)).map(algebra.expr) ?? .quotient(e, over)
                    }
                    if target == .infinity, let f = algebra.form(.quotient(top, over)), let p = value(of: algebra.expr(f), depth: depth + 1), !p.isInfinite, let q = value(of: divided(a) + divided(b), depth: depth + 1), !q.isInfinite, !q.isZero { return algebra.form(.quotient(p, q)).map(algebra.expr) }
                }
            }
        case .negative(let a): return value(of: a, depth: depth + 1).map { $0.isInfinite ? $0.negated : algebra.form($0.negated).map(algebra.expr) ?? $0.negated }
        case .product(let all):
            // \infty\cdot 0 is written as a fraction.
            if all.count == 2 {
                for (a, b) in [(all[0], all[1]), (all[1], all[0])] {
                    if let p = value(of: a, depth: depth + 1), let q = value(of: b, depth: depth + 1) {
                        if p.isInfinite, q.isZero { return hospital(b, .quotient(.one, a), depth) ?? hospital(a, .quotient(.one, b), depth) }
                    }
                }
            }
            let parts = all.map { value(of: $0, depth: depth + 1) }
            // x\sin\frac{1}{x} is squeezed to zero.
            if zip(all, parts).contains(where: { $1?.isZero == true }), zip(all, parts).allSatisfy({ $1.map { !$0.isInfinite } ?? isBounded($0) }) { return .zero }
            guard parts.allSatisfy({ $0 != nil }) else { break }
            let values = parts.map { $0! }
            if values.contains(where: \.isInfinite) {
                let signs = values.compactMap { $0.isInfinite ? ($0 == .infinity ? 1.0 : -1) : number($0) }
                guard !signs.contains(0), signs.count == values.count else { break }
                return signs.reduce(1, *) > 0 ? .infinity : .negative(.infinity)
            }
            return algebra.form(.multiply(values)).map(algebra.expr)
        case .quotient(let a, let b):
            if isBounded(a), value(of: b, depth: depth + 1)?.isInfinite == true { return .zero }
            guard let p = value(of: a, depth: depth + 1), let q = value(of: b, depth: depth + 1) else { break }
            if q.isInfinite, !p.isInfinite { return .zero }
            if p.isInfinite, !q.isInfinite, let q = number(q), q != 0 { return (q > 0) == (p == .infinity) ? .infinity : .negative(.infinity) }
            if p.isZero && q.isZero || p.isInfinite && q.isInfinite { return hospital(a, b, depth) }
            if !p.isInfinite, !q.isInfinite, !q.isZero { return algebra.form(.quotient(p, q)).map(algebra.expr) }
        case .power(let a, let n):
            guard let p = value(of: a, depth: depth + 1), let q = value(of: n, depth: depth + 1) else { break }
            if p.isOne && q.isInfinite || p.isZero && q.isZero || p.isInfinite && q.isZero {
                // 1^\infty: the exponent of e
                guard let k = value(of: .product([n, .function(.ln, a)]), depth: depth + 1) else { break }
                return k.isInfinite ? (k == .infinity ? .infinity : .zero) : algebra.form(.power(.e, k)).map(algebra.expr)
            }
            if q.isInfinite, let base = number(p), base > 0, base != 1 { return (base > 1) == (q == .infinity) ? .infinity : .zero }
            if p.isInfinite, let n = number(q), n != 0 { return n < 0 ? .zero : p == .infinity || n.truncatingRemainder(dividingBy: 2) == 0 ? .infinity : n == n.rounded() ? .negative(.infinity) : nil }
        case .root(let a, let index):
            if index.depends(on: x) { return value(of: .power(a, .quotient(.one, index)), depth: depth + 1) }
            guard let p = value(of: a, depth: depth + 1) else { break }
            if p == .infinity { return .infinity }
            if !p.isInfinite { return algebra.form(.root(p, index: index)).map(algebra.expr) }
        case .function(let name, let a):
            guard let p = value(of: a, depth: depth + 1) else { break }
            if p.isInfinite {
                let isUp = p == .infinity
                switch name {
                case .exp: return isUp ? .infinity : .zero
                case .ln, .log: return isUp ? .infinity : nil
                case .arctan: return isUp ? .quotient(.pi, 2) : .negative(.quotient(.pi, 2))
                case .tanh: return isUp ? .one : .minusOne
                case .sinh: return p
                case .cosh, .abs: return .infinity
                default: return nil
                }
            }
            if name == .ln || name == .log, p.isZero { return .negative(.infinity) }
            return algebra.form(.function(name, p)).map(algebra.expr)
        default: break
        }
        return squeeze(e)
    }

    /// `\sin x` stays between -1 and 1, whatever x does.
    private func isBounded(_ e: Expr) -> Bool {
        switch e {
        case .function(let name, _): return [.sin, .cos, .arctan, .tanh].contains(name)
        case .negative(let a): return isBounded(a)
        case .power(let a, let n): return isBounded(a) && n.rational.map { !$0.isNegative } == true
        case .sum(let all), .product(let all): return all.allSatisfy(isBounded)
        default: return !e.depends(on: x) && !e.isInfinite
        }
    }

    /// Whether values close to the point come close to `value`.
    private func isContinuous(_ e: Expr, near value: Double) -> Bool {
        guard let target = number(target) else { return false }
        for direction in side == 0 ? [1.0, -1] : [Double(side)] {
            var env = Env()
            env.push(x, Lanes(v: Eight(repeating: target) + Eight(1e-3, 1e-4, 1e-5, 1e-6, 1e-3, 1e-4, 1e-5, 1e-6) * direction, e: .zero))
            let y = e.lanes(&env).v
            guard y[3].isFinite, abs(y[3] - value) <= 1e-3 * max(1, abs(value)), abs(y[3] - value) <= abs(y[0] - value) + 1e-6 * max(1, abs(value)) else { return false }
        }
        return true
    }

    /// The highest powers decide at infinity.
    private func dominant(_ f: Fraction) -> Expr? {
        let atom = algebra.atom(.variable(x))
        guard f.atoms.allSatisfy({ $0 == atom || algebra.isConstant($0) }) else { return nil }
        let (n, m) = (f.top.degree(in: atom), f.bottom.degree(in: atom))
        if f.isZero || n < m { return .zero }
        guard let top = number(algebra.expr(Fraction(f.top.coefficients(in: atom)[n]))), let bottom = number(algebra.expr(Fraction(f.bottom.coefficients(in: atom)[m]))) else { return nil }
        if n == m { return (try? Fraction(f.top.coefficients(in: atom)[n], f.bottom.coefficients(in: atom)[m])).map(algebra.expr) }
        let sign = top * bottom * (target != .infinity && (n - m) % 2 == 1 ? -1 : 1)
        return sign > 0 ? .infinity : .negative(.infinity)
    }

    /// A number over something that goes to zero.
    private func pole(_ e: Expr) -> Expr? {
        guard case .quotient(let a, let b) = e.unsigned.1, let p = number(a.replacing(x, with: target)), let q = number(b.replacing(x, with: target)), p != 0, q == 0, let at = number(target) else { return nil }
        var signs: Set<Bool> = []
        for direction in side == 0 ? [1.0, -1] : [Double(side)] {
            var env = Env()
            env.push(x, Lanes(at + direction * 1e-5))
            let y = e.lanes(&env).v[0]
            guard abs(y) > 1e2 else { return nil }
            signs.insert(y > 0)
        }
        return signs.count == 1 ? (signs.first! ? .infinity : .negative(.infinity)) : nil
    }

    private func hospital(_ a: Expr, _ b: Expr, _ depth: Int) -> Expr? {
        let (p, q) = (a.differentiated(by: x), b.differentiated(by: x))
        guard !p.isUndefined, !q.isUndefined, !q.isZero, let f = algebra.form(.quotient(p, q)) else { return nil }
        let new = algebra.expr(f)
        return new.size(limit: 200) < 200 ? value(of: new, depth: depth + 2) : nil
    }

    /// The value of the numbers, if they settle on something simple.
    private func squeeze(_ e: Expr) -> Expr? {
        var env = Env()
        let y = Expr.limit(e, by: x, to: target, side: side).lanes(&env)
        guard y.v[0].isFinite, y.e[0] < 1e-6, let value = Rational(near: y.v[0], largestDivisor: 12, tolerance: 1e-7) else { return nil }
        return Expr(value)
    }
}

extension Expr {
    var isInfinite: Bool { self == .infinity || self == .negative(.infinity) }
}
