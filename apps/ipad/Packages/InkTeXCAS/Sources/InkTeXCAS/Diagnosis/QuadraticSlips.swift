import Foundation

/// Slips on the way from a quadratic equation to its two solutions.
extension EquationDiagnosis {
    /// The only solution of a linear equation.
    private func solution(_ l: Expr, _ r: Expr, _ x: String) -> Double? {
        let found = solver.solve(l, r, for: x)
        return found.roots.count == 1 && !found.hasMany ? found.roots[0].value : nil
    }

    /// `x^{3} = -8 \to x = \pm 2`
    func needless(_ sign: Expr, _ path: Isolation) -> Mistake? {
        guard sign.hasPlusMinus, let right = path.rights.last, !right.hasPlusMinus, right.variables.isEmpty, [1, -1].contains(where: { isSame(right, sign.branch($0)) }) else { return nil }
        let power = path.steps.lazy.compactMap { step -> Expr? in if case .power(_, let n) = step.before, n.int.map({ $0 % 2 == 1 }) == true { return step.before } else { return nil } }.first
        let hint = power.map { "An odd power keeps the sign of the number, so \($0.inline) takes every value only once. There is no $\\pm$ here." }
        return Mistake(.extraneousSolution, hint ?? "There is only one solution. A $\\pm$ comes from taking the root of a square.", weight: 8)
    }

    /// `x-1 = \pm 3 \to x = \pm 4`: a number was moved into the double sign.
    func separateSigns(_ old: Chain, _ target: Target) -> Found? {
        let names = old.variables
        guard names.count == 1, let x = names.first, old.isEquation, old.exprs.contains(where: \.hasPlusMinus) || isSquare(old) else { return nil }
        let new: [Double?]
        switch target {
        case .values(x, let all): new = all.count == 1 && all[0].hasPlusMinus ? all[0].branches.map { solution(.variable(x), $0, x) } : []
        case .relation(let chain) where chain.isEquation && chain.variables == [x] && chain.exprs.contains(where: \.hasPlusMinus): new = [1, -1].map { solution(chain.exprs[0].withSign($0), chain.exprs[1].withSign($0), x) }
        default: return nil
        }
        guard new.count == 2, let a = new[0], let b = new[1], abs(a - b) > 1e-9 else { return nil }
        let hasSign = old.exprs.contains(where: \.hasPlusMinus)
        let roots = hasSign ? [1, -1].compactMap { solution(old.exprs[0].withSign($0), old.exprs[1].withSign($0), x) } : solver.solve(old.exprs[0], old.exprs[1], for: x).roots.map(\.value)
        func isNear(_ p: Double, _ q: Double) -> Bool { abs(p - q) < 1e-8 * max(1, abs(p)) }
        guard roots.count == 2, !isNear(roots[0], -roots[1]), roots.filter({ isNear($0, a) || isNear($0, b) }).count == 1 else { return nil }
        guard hasSign else { return Found(mistake: Mistake(.wrongSign, "The two solutions are not just opposite numbers here. Take the root first, then work out plus and minus separately.", weight: 8)) }
        let (plus, minus) = (old.exprs.map { $0.withSign(1) }, old.exprs.map { $0.withSign(-1) })
        return Found(mistake: Mistake(.wrongSign, "Work out plus and minus separately: \(Self.equation(plus[0], plus[1])) and \(Self.equation(minus[0], minus[1])).", weight: 8))
    }

    /// `(x-1)^{2} = 9`
    private func isSquare(_ chain: Chain) -> Bool {
        zip(chain.exprs, chain.exprs.reversed()).contains { square, value in if case .power(let base, .number(2)) = square { return base.terms.count > 1 && value.variables.isEmpty } else { return false } }
    }

    /// `x = -4\pm 3` for `x^{2}+4x-5 = 0`: which part of the formula is right, the one in front of the root or the root itself.
    func formulaPart(_ value: Expr, _ old: Chain, _ x: String) -> Found? {
        guard value.hasPlusMinus, let f = algebra.form(old.exprs[0] - old.exprs[1]), let c = solver.polynomial(old, x), c.count == 3 else { return nil }
        let p = f.top.coefficients(in: algebra.atom(.variable(x))).map(algebra.expr), values = [1.0, -1].map { value.complex([:], sign: $0) }
        guard p.count == 3, !p[1].isZero, values.allSatisfy(\.isFinite) else { return nil }
        let lines = FormulaLines(x: x, a: p[2], b: p[1], c: p[0], algebra: algebra)
        func found(_ mistake: Mistake, _ right: Expr?) -> Found { Found(mistake: mistake, right: right.map { Chain(.variable(x), .equal, $0) }) }
        if let (mistake, right) = lines.short(value) { return found(mistake, right) }
        let right = lines.long(like: value)
        let centre = (values[0] + values[1]) / Complex(2), half = (values[0] - values[1]) / Complex(2)
        let isCentred = Solver.isNear(centre, Complex(-c[1] / (2 * c[2]))), isSpread = Solver.isNear(half * half, Complex((c[1] * c[1] - 4 * c[2] * c[0]) / (4 * c[2] * c[2])))
        if isCentred, isSpread { return nil }
        if isCentred || isSpread { return found(formulaPart(value, lines, isCentred: isCentred), right) }
        let isShort = p[2].isOne && !value.isOneFraction, (front, rest) = (c[1] / c[2], c[0] / c[2])
        // x = -p\pm\sqrt{p^{2}-q}
        if isShort, Solver.isNear(centre, Complex(-front)), Solver.isNear(half * half, Complex(front * front - rest)) { return found(Mistake(.quadraticFormula, "Take half of $p=\(p[1].latex)$, both in front of the root and under it.", weight: 9), right) }
        return found(Mistake(.quadraticFormula, "Go through the formula again with " + (isShort ? "$p=\(p[1].latex)$ and $q=\(p[0].latex)$." : "$a=\(p[2].latex)$, $b=\(p[1].latex)$ and $c=\(p[0].latex)$."), weight: 2), right)
    }

    /// Only the part in front of `\pm` is right, or only the root.
    func formulaPart(_ value: Expr, _ lines: FormulaLines, isCentred: Bool) -> Mistake {
        let (a, b, c) = (lines.a.latex, lines.b.latex, lines.c.latex)
        // x = -\frac{p}{2}\pm\sqrt{\left(\frac{p}{2}\right)^{2}-q}
        let isShort = lines.a.isOne && !value.isOneFraction, isGeneral = (a, b, c) == ("a", "b", "c")
        let right = "The part in front of $\\pm$ is right. Check the root: "
        let hint: String
        switch (isCentred, isShort) {
        case (true, true): hint = right + "it is $\\sqrt{\\left(\\frac{p}{2}\\right)^{2}-q}$ with $p=\(b)$ and $q=\(c)$."
        case (true, false): hint = lines.underRoot(value) ?? right + "it is $\\sqrt{b^{2}-4ac}$\(isGeneral ? "" : " with $a=\(a)$, $b=\(b)$ and $c=\(c)$"), over $2a$."
        case (false, true): hint = "The root is right. Check the part in front of $\\pm$: it is $-\\frac{p}{2}$ with $p=\(b)$."
        case (false, false): hint = "The root is right. Check the part in front of $\\pm$: it is $-b$ over $2a$\(isGeneral ? "" : ", with $a=\(a)$ and $b=\(b)$")."
        }
        return Mistake(.quadraticFormula, hint, weight: 7)
    }
}
