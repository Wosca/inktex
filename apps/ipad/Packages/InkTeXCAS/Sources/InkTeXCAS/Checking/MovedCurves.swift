import Foundation

/// `2(x-1)^{2}-4` as the curve `x^{2}` that was stretched and moved.
struct MovedCurve {
    /// `x^{2}`, `\sqrt{x}`, `e^{2x}` or `\frac{1}{x}`
    let core: Expr
    /// The -1 beside x, the 2 in front, the -4 behind.
    let shift: Fraction, factor: Fraction, height: Fraction

    /// `nil` if something is still to be worked out, as in `(x-1)^{2}-1+3`, and for straight lines.
    init?(_ e: Expr, _ algebra: Algebra) {
        guard let x = e.variables.first, e.variables.count == 1, !e.usesCalculus, !e.hasMatrix, !e.hasPlusMinus else { return nil }
        let own = e.terms.filter { $0.depends(on: x) }, others = e.terms.filter { !$0.depends(on: x) }
        guard own.count == 1, others.count < 2, others.allSatisfy({ $0.rational != nil }) else { return nil }
        /// `3x` and 6 for `3x+6`
        func inside(_ u: Expr) -> (plain: Expr, shift: Fraction)? {
            guard u.terms.count < 3, u.terms.filter({ $0.depends(on: x) }).count == 1, let f = algebra.form(u), f.isPolynomial, let c = Optional(f.top.coefficients(in: algebra.atom(.variable(x)))), c.count == 2, c[1].constant != nil else { return nil }
            return (.multiply([algebra.expr(Fraction(c[1])), .variable(x)]), Fraction(c[0]))
        }
        func moved(_ e: Expr) -> (core: Expr, shift: Fraction)? {
            switch e {
            case .power(let u, let n) where !n.depends(on: x): return inside(u).map { (.power($0.plain, n), $0.shift) }
            case .power(let base, let u) where !base.depends(on: x): return inside(u).map { (.power(base, $0.plain), $0.shift) }
            case .root(let u, let n): return inside(u).map { (.root($0.plain, index: n), $0.shift) }
            case .function(let name, let u): return inside(u).map { (.function(name, $0.plain), $0.shift) }
            default: return nil
            }
        }
        var (isNegative, term) = own[0].unsigned, factor = Expr.one
        var below: Expr?
        if case .quotient(let a, let b) = term {
            if b.depends(on: x) { (term, below) = (a, b) } else { (term, factor) = (a, .quotient(.one, b)) }
        }
        let numbers = term.factors.filter { !$0.depends(on: x) }, cores = term.factors.filter { $0.depends(on: x) }
        guard numbers.count < 2, cores.count == (below == nil ? 1 : 0) else { return nil }
        let found = below.map { b in (moved(b) ?? inside(b).map { ($0.plain, $0.shift) }).map { (Expr.quotient(.one, $0.0), $0.1) } } ?? moved(cores[0])
        guard let (core, shift) = found, let k = algebra.form(.multiply([isNegative ? -1 : 1, factor] + numbers)), let d = algebra.form(others.first ?? .zero) else { return nil }
        (self.core, self.shift, self.factor, height) = (core, shift, k, d)
    }
}

extension Judge {
    /// `y = 2(x-1)^{2}-4` below `y = 2(x-1)^{2}`, or `y = \sqrt{x-3}` below `y = \sqrt{x}`: the same curve somewhere else. Nobody gets there by a slip in a calculation, unless the number beside x is gone, as in `x^{2}+9` for `(x+3)^{2}`.
    func isMovedCurve(_ a: Expr, _ b: Expr) -> Bool {
        guard let p = MovedCurve(a, algebra), let q = MovedCurve(b, algebra), p.core == q.core else { return false }
        let changes = [p.shift != q.shift, p.factor != q.factor, p.height != q.height].filter { $0 }.count
        return changes == 1 || changes > 1 && !q.shift.isZero
    }
}
