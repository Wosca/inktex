import Foundation

/// Complex solutions, for equations that have no real ones or not all of them.
extension Solver {
    /// How the complex solutions of two claims relate.
    enum Overlap { case same, narrower, wider, different }

    /// The coefficients of an equation in one unknown, constant first, or `nil` if it is no polynomial after clearing denominators.
    func polynomial(_ chain: Chain, _ x: String) -> [Double]? {
        guard chain.isEquation, !chain.exprs.contains(where: \.hasPlusMinus), let f = algebra.form(chain.exprs[0] - chain.exprs[1]) else { return nil }
        let own = algebra.atom(.variable(x))
        guard f.top.atoms.allSatisfy({ $0 == own || algebra.isConstant($0) }) else { return nil }
        let numbers = f.top.coefficients(in: own).map { c -> Double in
            var env = Env()
            return algebra.expr(c).lanes(&env).v[0]
        }
        return numbers.count <= 13 && numbers.allSatisfy(\.isFinite) ? numbers : nil
    }

    /// The polynomial with every root only once, if its coefficients are fractions.
    private func simple(_ chain: Chain, _ x: String) -> [Double]? {
        guard let f = algebra.form(chain.exprs[0] - chain.exprs[1]), case let c = f.top.coefficients(in: algebra.atom(.variable(x))), c.count > 3, case let numbers = c.compactMap(\.constant), numbers.count == c.count else { return nil }
        return Self.squareFree(numbers).map(\.double)
    }

    /// `z-1` in `(z-1)^{3} = 8i` as its slope and its value at 0
    private static func base(_ chain: Chain, _ x: String) -> (Complex, Complex) {
        var found: (Complex, Complex)?
        for e in chain.exprs {
            e.visit { node in
                guard found == nil, case .power(let u, let n) = node, n.int ?? 0 > 2, u.name == nil, u.depends(on: x) else { return }
                let (p, q, s) = (u.complex([x: Complex(0)]), u.complex([x: Complex(1)]), u.complex([x: Complex(re: 0.3, im: 2)]))
                if (q - p).size > 1e-12, (s - ((q - p) * Complex(re: 0.3, im: 2) + p)).size < 1e-9 { found = (q - p, p) }
            }
        }
        return found ?? (Complex(1), Complex(0))
    }

    /// The roots of `a(cz+d)^{n}+p` for `n > 2`.
    private static func pureRoots(_ gap: (Complex) -> Complex, around base: (Complex, Complex)) -> [Complex]? {
        func f(_ u: Complex) -> Complex { gap((u - base.1) / base.0) }
        let p = f(Complex(0)), a = f(Complex(1)) - p, probes = [Complex(re: 1.7, im: -0.6), Complex(re: 0.4, im: 1.1)], values = probes.map(f)
        guard a.isFinite, a.size > 1e-12, let n = (3...12).first(where: { n in
            zip(probes, values).allSatisfy { z, value in
                let power = (0..<n).reduce(Complex(1)) { result, _ in result * z }
                return (value - (a * power + p)).size < 1e-9 * (1 + p.size + a.size * power.size)
            }
        }) else { return nil }
        let first = Complex.power(-p / a, Complex(1 / Double(n)))
        return (0..<n).map { k in
            let angle = 2 * Double.pi * Double(k) / Double(n)
            return (first * Complex(re: cos(angle), im: sin(angle)) - base.1) / base.0
        }
    }

    /// Every value that a claim allows, complex ones as well. `nil` if that cannot be told.
    func complexValues(_ claim: Claim, _ x: String) -> [Complex]? {
        switch claim {
        case .chain(let chain):
            if chain.solvedName == x, let value = chain.right?.expr, value.variables.isEmpty { return Self.values(value) }
            // z+1 = \pm 2i
            if chain.isEquation, let l = chain.left?.expr, let r = chain.right?.expr, chain.exprs.contains(where: { $0.hasPlusMinus || $0.isComplex || $0.variables.isEmpty && abs($0.complex([:]).im) > 1e-12 }) {
                var result: [Complex] = []
                for sign in chain.exprs.contains(where: \.hasPlusMinus) ? [1.0, -1] : [1] {
                    func gap(_ z: Complex) -> Complex { l.complex([x: z], sign: sign) - r.complex([x: z], sign: sign) }
                    // Only lines and parabolas, found through three points, and z^{n} = c
                    let (p, q, s) = (gap(Complex(0)), gap(Complex(1)), gap(Complex(-1)))
                    if let roots = Self.pureRoots(gap, around: Self.base(chain, x)) { result += roots; continue }
                    let a = (q + s - p - p) / Complex(2), b = (q - s) / Complex(2), probe = Complex(re: 1.7, im: -0.6)
                    guard p.isFinite, q.isFinite, s.isFinite, (gap(probe) - (a * probe * probe + b * probe + p)).size < 1e-9 * (1 + p.size + q.size) else { return nil }
                    if a.size < 1e-12 {
                        guard b.size > 1e-12 else { return nil }
                        result.append(-p / b)
                    } else {
                        let root = Complex.power(b * b - Complex(4) * a * p, Complex(0.5))
                        result += [(-b + root) / (Complex(2) * a), (-b - root) / (Complex(2) * a)]
                    }
                }
                return result
            }
            guard let c = polynomial(chain, x), c.count > 1 else { return nil }
            return Roots.all(simple(chain, x) ?? c)
        case .any(let all):
            var result: [Complex] = []
            for part in all {
                guard let inner = complexValues(part, x) else { return nil }
                result += inner
            }
            return result
        case .member(let side, .finite(let all), false) where side.expr == .variable(x): return all.flatMap(Self.values)
        case .solutionSet(.finite(let all)): return all.flatMap(Self.values)
        case .noSolution: return []
        default: return nil
        }
    }

    private static func values(_ e: Expr) -> [Complex] { (e.hasPlusMinus ? [1.0, -1] : [1]).map { e.complex([:], sign: $0) } }

    static func isNear(_ a: Complex, _ b: Complex) -> Bool { (a - b).size <= 1e-6 * max(1, a.size) }

    /// Compares all complex solutions of two equations, or of an equation and its answer.
    func overlap(_ old: Claim, _ new: Claim, _ x: String) -> Overlap? {
        guard let a = complexValues(old, x), let b = complexValues(new, x), a.allSatisfy(\.isFinite), b.allSatisfy(\.isFinite) else { return nil }
        let isLost = a.contains { p in !b.contains { Self.isNear(p, $0) } }, isExtra = b.contains { p in !a.contains { Self.isNear(p, $0) } }
        return isLost ? (isExtra ? .different : .narrower) : isExtra ? .wider : .same
    }

    /// `x+1 = x` for `2^{x+1} = 2^{x}` or `\ln(x+1) = \ln x`: the same was undone on both sides.
    static func isUndone(_ a: Chain, _ b: Chain) -> Bool {
        guard a.exprs.count == 2, b.exprs.count == 2 else { return false }
        func hasRatio(_ f: (Expr) -> Expr) -> Bool {
            let sides = a.exprs.map(f)
            guard let ratio = (1...4).lazyCompactMap({ k -> Double? in
                let at = Dictionary(uniqueKeysWithValues: b.variables.map { ($0, 0.7 + Double(k)) }), value = sides[0].number(at) / b.exprs[0].number(at)
                return value.isFinite && value != 0 ? value : nil
            }).first else { return false }
            return zip(sides, b.exprs).allSatisfy { Compare.values($0, .multiply([Solver.precise(ratio), $1])).isEqual }
        }
        func isPower(_ e: Expr) -> Bool { if case .power(_, let n) = e.unsigned.1 { return !n.variables.isEmpty } else { return e.factors.count > 1 && e.factors.contains(where: isPower) } }
        if a.exprs.allSatisfy(isPower) { return hasRatio { .function(.ln, $0) } }
        return a.exprs.contains(where: \.hasLogarithm) && !b.exprs.contains(where: \.hasLogarithm) && (hasRatio { .power(.e, $0) } || hasRatio { .power(10, $0) })
    }

    /// Whether two equations without any unknown left, such as `4x+4 = 4x+7` and `4x = 4x+3`, are one step apart.
    func isSameContradiction(_ a: Chain, _ b: Chain, _ x: String) -> Bool? {
        let own = algebra.atom(.variable(x))
        func parts(_ e: Expr) -> (whole: Poly, open: Poly)? {
            guard let f = algebra.form(e), f.isPolynomial else { return nil }
            var open = Poly()
            for (monomial, value) in f.top.terms where monomial.power(of: own) > 0 { open.add(monomial, value) }
            return (f.top, open)
        }
        guard a.isEquation, b.isEquation, let l = parts(a.exprs[0]), let r = parts(a.exprs[1]), let m = parts(b.exprs[0]), let s = parts(b.exprs[1]), l.open == r.open, m.open == s.open else { return nil }
        guard let before = (l.whole - r.whole).constant, let after = (m.whole - s.whole).constant, let ratio = after.divided(by: before) else { return nil }
        // The unknown is gone: 4 = 7. Halving both sides would be fine as well.
        guard !m.open.isZero, !l.open.isZero else { return ratio.magnitude.isOne ? true : nil }
        return m.open == l.open.scaled(by: ratio.magnitude) || (ratio.magnitude.isOne && m.open != l.open)
    }
}
