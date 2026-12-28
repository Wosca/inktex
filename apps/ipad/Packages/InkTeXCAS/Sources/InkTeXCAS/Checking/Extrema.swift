import Foundation

/// Conditions for an extremum, one line for each letter: `y+2\lambda x = 0`, then `x+2\lambda y = 0`.
extension Judge {
    /// Whether two equations can be the derivatives of one function with respect to two of its letters. The second one is then a condition of its own, not a step from the first.
    func isNextDerivative(_ new: Claim, _ old: Claim) -> Bool {
        guard let a = old.chain, let b = new.chain, a.isEquation, b.isEquation, a.exprs.count == 2, b.exprs.count == 2, a.variables.count > 1, b.variables.count > 1, !(a.exprs + b.exprs).contains(where: { $0.hasPlusMinus || $0.hasOpenPart || $0.usesCalculus }) else { return false }
        let hasMultiplier = [a, b].allSatisfy { $0.variables.contains(where: Self.isMultiplier) }, isZero = a.exprs[1].isZero && b.exprs[1].isZero
        guard hasMultiplier || isZero else { return false }
        // In c = \lambda f the letters are quantities, not places.
        if !hasMultiplier, isTakenOut(b.exprs[0], from: a.exprs[0]) { return false }
        let letters = a.variables.union(b.variables).filter { !Self.isMultiplier($0) && (isZero || Self.isCoordinate($0)) }.sorted()
        guard letters.count > 1, letters.count < 6 else { return false }
        let (f, g) = (a.exprs[0] - a.exprs[1], b.exprs[0] - b.exprs[1])
        guard let p = algebra.form(f), let q = algebra.form(g), !Set(q.top.terms.keys.filter { !$0.isOne }).isSubset(of: p.top.terms.keys) else { return false }
        for x in letters where f.depends(on: x) {
            for y in letters where y != x && g.depends(on: y) {
                // f_{xy} = f_{yx}
                if let mixed = algebra.form(f.differentiated(by: y)), !mixed.isZero, mixed == algebra.form(g.differentiated(by: x)) { return true }
                guard hasMultiplier, Self.isCoordinate(x), Self.isCoordinate(y), let turned = algebra.form(f.replacing([x: .variable(y), y: .variable(x)])) else { continue }
                if turned == q || turned == -q { return true }
            }
        }
        return false
    }

    /// `a(x+b)` for `ax+b`: a slip, although both could be derivatives of one function.
    private func isTakenOut(_ new: Expr, from old: Expr) -> Bool {
        let factors = new.unsigned.1.factors
        guard factors.count > 1, let k = factors.firstIndex(where: { $0.terms.count > 1 }), factors[k].terms.count == old.terms.count else { return false }
        let front = Expr.times(factors.indices.filter { $0 != k }.map { factors[$0] }), forms = old.terms.map(algebra.form)
        return factors[k].terms.allSatisfy { t in forms.contains(algebra.form(t)) || forms.contains(algebra.form(.multiply([front, t]))) }
    }

    /// `y^{2} = x` below `y = x^{2}`: the other curve of a region. Nobody writes that when solving for `x`.
    func isMirrored(_ new: Claim, _ old: Claim) -> Bool {
        guard let a = old.chain, let b = new.chain, a.isEquation, b.isEquation, a.exprs.count == 2, b.exprs.count == 2, a.variables == ["x", "y"], b.variables == ["x", "y"], b.exprs[0].name == nil,
              let p = algebra.form((a.exprs[0] - a.exprs[1]).replacing(["x": .variable("y"), "y": .variable("x")])), let q = algebra.form(b.exprs[0] - b.exprs[1]) else { return false }
        return p == q || p == -q
    }

    /// `\lambda(1-x) = 0` below `x-\lambda = 0`: the multiplier or the condition is zero. Nothing was taken out, as `\lambda` is not in every term above.
    func isSlackness(_ new: Claim, _ old: Claim) -> Bool {
        guard let a = old.chain, let b = new.chain, a.isEquation, b.isEquation, b.exprs.count == 2, b.exprs[1].isZero, let k = b.exprs[0].unsigned.1.factors.firstIndex(where: { $0.name.map(Self.isMultiplier) ?? false }), let name = b.exprs[0].unsigned.1.factors[k].name else { return false }
        let rest = b.exprs[0].unsigned.1.factors.enumerated().filter { $0.offset != k }.map(\.element)
        guard !rest.isEmpty, !rest.variables.contains(name), rest.variables.contains(where: Self.isCoordinate) else { return false }
        return a.variables.contains(where: Self.isCoordinate) && a.exprs.flatMap(\.terms).contains { !$0.isZero && !$0.depends(on: name) }
    }

    static func isMultiplier(_ name: String) -> Bool { name.hasPrefix("\\lambda") || name.hasPrefix("\\mu") }

    private static func isCoordinate(_ name: String) -> Bool { ["x", "y", "z"].contains(name.prefix { $0 != "_" }) }
}
