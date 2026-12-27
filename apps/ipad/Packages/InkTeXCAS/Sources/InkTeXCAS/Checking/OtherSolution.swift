import Foundation

/// What gets lost on the way with several letters: `x = b` between `(x-a)(x-b) = 0` and `x = a`. There may be a reason for it that is not on the page, so this is only a remark.
extension Judge {
    /// The remark, and the other solution where it is one more value.
    func otherSolution(_ new: Claim, _ current: Strand<Claim>) -> (note: String, claim: Claim)? {
        guard var old = current.written.chain, let chain = new.chain, old.isEquation, chain.isEquation, old.exprs.count == 2, chain.exprs.count == 2, let x = soughtLetter(chain), !state.page.bounded.contains(x) else { return nil }
        // b cannot be negative in |x-a| = b.
        if old.exprs.contains(where: { if case .function(.abs, _) = $0 { return true } else { return false } }) {
            let sides = old.exprs.map { side -> Expr in if case .function(.abs, _) = side { return side } else { return .function(.abs, side) } }
            old = Chain(sides[0], .equal, sides[1])
        }
        if let other = withOtherRoot(chain, x), solves(other, x, old) {
            return (Self.otherSign, .chain(Chain(.variable(x), .equal, other)))
        }
        guard let other = lastRoot(old, chain, x), solves(other, x, old), !solves(other, x, chain), !other.isZero || ["x", "y", "z"].contains(x) else { return nil }
        return found(x, other)
    }

    /// `y = 0` for `xy = 2y` and `x = 2`. In `mgh = \frac{1}{2}mv^{2}`, nobody thinks of `m = 0`.
    func zeroFactor(_ new: Claim, _ current: Strand<Claim>) -> (note: String, claim: Claim)? {
        guard current.written.variables.count > 1, current.written.variables.isSubset(of: ["x", "y", "z"]), let old = current.written.chain, let chain = new.chain, old.isEquation, chain.isEquation, old.exprs.count == 2, chain.exprs.count == 2, !(old.exprs + chain.exprs).contains(where: \.usesCalculus),
              case let names = old.variables.subtracting(state.page.bounded).sorted() else { return nil }
        for y in names where solves(.zero, y, old) && !solves(.zero, y, chain) { return found(y, .zero) }
        // y = 2 for (x-1)(y-2) = 0 and x = 1
        for y in names where y != chain.solvedName {
            if let other = lastRoot(old, chain, y), solves(other, y, old), !solves(other, y, chain) { return found(y, other) }
        }
        return nil
    }

    private func found(_ x: String, _ value: Expr) -> (note: String, claim: Claim) {
        let claim = Chain(.variable(x), .equal, value)
        return (remark(claim), .chain(claim))
    }

    /// `x` for `x = a`, `x+a = b` and `x-y = 0`
    private func soughtLetter(_ chain: Chain) -> String? {
        chain.solvedName ?? ["x", "y", "z"].first(where: chain.variables.contains) ?? chain.exprs[0].variables.sorted().first
    }

    /// The same where the other solution is only negative. `c = \sqrt{a^{2}+b^{2}}` and `a = b` are common for lengths, `x = y` less so.
    func negativeSolution(_ new: Claim, _ current: Strand<Claim>) -> (note: String?, claim: Claim?) {
        let value = new.chain?.solvedName == nil ? nil : new.chain?.right?.expr, isRoot = new.chain?.exprs.last.map { $0.terms.count == 1 } ?? true
        let usual = isRoot ? "There is also a negative solution. Leaving it out is fine if this is a length or another positive quantity." : Self.otherSign
        guard let old = current.written.chain, let x = new.chain.flatMap(soughtLetter) else { return (usual, nil) }
        if state.page.bounded.contains(x) { return (nil, nil) }
        guard let other = otherSolution(new, current) else {
            guard let value, old.exprs.count == 2, solves(.negative(value), x, old) else { return (usual, nil) }
            return (usual, .chain(Chain(.variable(x), .equal, .negative(value))))
        }
        let isPlain = new.variables.isSubset(of: ["x", "y", "z"]) && other.claim.chain?.right?.expr.terms.count == 1, hasRoot = new.contains { (e: Expr) in if case .root = e { return true } else { return false } }
        // x = \frac{a-3}{2} for |2x-a| = 3 need not be negative.
        let isOpposite = value.map { solves(.negative($0), x, old) } ?? isRoot
        return (isPlain || !isOpposite && !hasRoot ? other.note : usual, other.claim)
    }

    private static let otherSign = "With a minus in front of the root it is a solution as well. Leave it out only if the question says so."

    private func remark(_ other: Chain) -> String { "$\(other.latex)$ solves the line above as well. Leave it out only if the question says so." }

    private func solves(_ value: Expr, _ x: String, _ chain: Chain) -> Bool {
        Compare.values(chain.exprs[0].replacing(x, with: value), chain.exprs[1].replacing(x, with: value)) == .equal
    }

    /// `k-\sqrt{r^{2}-x^{2}}` for `y = k+\sqrt{r^{2}-x^{2}}`
    private func withOtherRoot(_ chain: Chain, _ x: String) -> Expr? {
        guard chain.solvedName == x, let value = chain.right?.expr, !value.hasPlusMinus else { return nil }
        // x = \frac{-b+\sqrt{D}}{2a}
        var sum = value.unsigned.1
        if case .quotient(let top, _) = sum { sum = top }
        guard sum.terms.count > 1 else { return nil }
        var roots: Set<Expr> = []
        value.visit { if case .root(let inside, _) = $0, !inside.variables.isEmpty { roots.insert($0) } }
        guard roots.count == 1, let root = roots.first else { return nil }
        return value.replacing(part: root, with: .negative(root))
    }

    /// What makes the other factor zero: `x-b` is left of `(x-a)(x-b)` without `x-a`.
    private func lastRoot(_ old: Chain, _ new: Chain, _ x: String) -> Expr? {
        guard let g = algebra.form(new.exprs[0] - new.exprs[1]), !g.isZero else { return nil }
        for (a, b) in [(old.exprs[0], old.exprs[1]), (old.exprs[1], old.exprs[0])] {
            // |x-a| = b is x-a = b or x-a = -b, and so is |x-a| = |b|.
            guard case .function(.abs, let inside) = a else { continue }
            var b = b
            if case .function(.abs, let other) = b { b = other }
            return [inside - b, inside + b].compactMap { algebra.form($0) }.filter { $0.top.divided(by: g.top) == nil }.compactMap { root($0.top, x) }.first
        }
        return algebra.form(old.exprs[0] - old.exprs[1]).flatMap { $0.isZero ? nil : $0.top.divided(by: g.top) }.flatMap { root($0, x) }
    }

    private func root(_ rest: Poly, _ x: String) -> Expr? {
        let parts = rest.coefficients(in: algebra.atom(.variable(x)))
        guard parts.count == 2, parts[1].terms.count == 1, let value = try? algebra.divide(Fraction(-parts[0]), Fraction(parts[1])) else { return nil }
        return tidy(algebra.expr(value))
    }
}
