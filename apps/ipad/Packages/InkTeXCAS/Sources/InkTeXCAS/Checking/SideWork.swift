import Foundation

/// Work on a part of the equation above: `(x^{3}-6x^{2}+11x-6):(x-1) = x^{2}-5x+6`, or `x^{2}-5x+6 = (x-2)(x-3)`, and what comes out of it.
extension Judge {
    /// `x^{2}-5x+6 = (x+2)(x-3)` below `x^{2}-5x+6 = 0`: its left side in another form, with a slip. The next lines go on with that form.
    mutating func rewritten(_ left: Expr, _ right: Expr) -> Finding? {
        guard left.terms.count > 1, let x = left.variables.first, left.variables == [x], right.variables == [x], let current = state.trail.claims.last(where: { $0.written.chain?.exprs.contains(left) == true }) else { return nil }
        guard let above = current.written.chain, above.isEquation, above.exprs.count == 2, let i = above.exprs.firstIndex(of: left), above.exprs[1 - i] != right else { return nil }
        let isFactored = right.factors.count > 1, isSquare = right.contains { if case .power(let base, _) = $0 { return base.terms.count > 1 && base.depends(on: x) } else { return false } }
        guard isFactored || isSquare, let p = solver.polynomial(Chain(left, .equal, .zero), x), let q = solver.polynomial(Chain(right, .equal, .zero), x), p.count > 2, p.count == q.count, p.last == q.last else { return nil }
        guard case .different(let diagnosis) = identity.compare(left, right) else { return nil }
        fail(.chain(Chain(right, .equal, above.exprs[1 - i])), current)
        goOn(x)
        let mistake = diagnosis?.mistake ?? Mistake(.factoring, "Multiply out to check: \(right.inline) is \((algebra.form(right).map(algebra.expr) ?? right).inline).")
        return .wrong(mistake, correction: diagnosis.flatMap { correction($0, left, right) }.map { left.latex + "=" + $0 }, follows: current.fault)
    }

    /// A long division with a slip. With the same first term on both sides, nobody means it as an equation for `x`.
    mutating func divided(_ left: Expr, _ right: Expr, _ step: Step) -> Finding? {
        guard case .quotient(let top, let bottom) = left, left.variables.count == 1, let x = left.variables.first, right.variables == [x], right.terms.count > 1, bottom.depends(on: x) else { return nil }
        guard let whole = algebra.form(left), let written = algebra.form(right), whole.isPolynomial, written.isPolynomial, whole != written else { return nil }
        guard let known = algebra.form(top), known.isPolynomial, known.top.terms.count > 1 else { return nil }
        let atom = algebra.atom(.variable(x)), p = whole.top.coefficients(in: atom), q = written.top.coefficients(in: atom)
        guard p.count == q.count, p.last == q.last else { return nil }
        let above = above(top)
        // \frac{x^{3}-8}{x-2} = x^{2}+4 could be an equation, x+2 = x+3 has no solutions.
        let isOnlyLast = p.dropFirst() == q.dropFirst(), isDivision = step.latex.contains(":") || step.latex.contains("\\div")
        guard above != nil || isDivision || isOnlyLast else { return nil }
        // A slip that explains itself, such as \frac{x^{2}-9}{x-3} = x-3 with each term divided on its own
        if above == nil, !isDivision, case .different(let found?) = identity.compare(left, right), found.isExplained, found.mistake.weight >= 3 { return nil }
        if let above {
            fail(.chain(Chain(.product([bottom, right]), .equal, .zero)), above)
            state.trail.seen += solver.solve(bottom, .zero, for: x).roots.map(\.value)
            goOn(x)
        }
        state.expression = Strand(written: right, truth: algebra.expr(whole), fault: line, line: line)
        let back = tidy(.product([bottom, right]))
        return .wrong(Mistake(.arithmetic, "Multiply back to check: $\(Expr.product([bottom, right]).latex)$ is $\(back.latex)$.", weight: 7), correction: Chain(left, .equal, algebra.expr(whole)).latex)
    }

    /// The equation that says that this polynomial is 0
    func above(_ e: Expr) -> Strand<Claim>? { state.trail.claims.last { $0.written.chain.map { $0.isEquation && Solver.isMultiple($0, Chain(e, .equal, .zero)) } == true } }

    /// `(x^{3}-7x^{2}+7x+15):(x+3) = x^{2}-8x+15`: the division does not come out even, so this is not the quotient. It is the one for `x+1`.
    mutating func wrongDivisor(_ left: Expr, _ right: Expr, _ step: Step) -> Finding? {
        guard case .quotient(let top, let bottom) = left, right.variables.count == 1, let x = right.variables.first, top.variables == [x], bottom.variables == [x], algebra.form(left)?.isPolynomial == false else { return nil }
        guard let p = solver.polynomial(Chain(top, .equal, .zero), x), let d = solver.polynomial(Chain(bottom, .equal, .zero), x), let q = solver.polynomial(Chain(right, .equal, .zero), x), d.count > 1, p.count == d.count + q.count - 1, p.count > 2 else { return nil }
        // \frac{x^{2}+1}{x-1} = x+1 may be an equation, unless the one above says that the numerator is 0.
        let above = above(top), isDivision = step.latex.contains(":") || step.latex.contains("\\div")
        guard abs(p.last! - d.last! * q.last!) < 1e-9 * abs(p.last!), above != nil || isDivision else { return nil }
        let back = tidy(.product([bottom, right])), meant = algebra.form(.quotient(top, right)).flatMap { $0.isPolynomial ? algebra.expr($0) : nil }
        var hint = "Multiply back to check: $\(Expr.product([bottom, right]).latex)$ is $\(back.latex)$."
        if let meant, d.count == 2, let root = solver.solve(meant, .zero, for: x).roots.first { hint = "The factor that belongs to the solution $\(x)=\(root.expr.latex)$ is \(meant.inline), so divide by that." }
        if let above {
            fail(.chain(Chain(.product([bottom, right]), .equal, .zero)), above)
            goOn(x)
        }
        state.expression = Strand(written: right, truth: nil, fault: line, line: line)
        let correction = meant.map { isDivision ? "\\left(\(top.latex)\\right):\\left(\($0.latex)\\right)=\(right.latex)" : Chain(.quotient(top, $0), .equal, right).latex }
        return .wrong(Mistake(.factoring, hint, weight: 7), correction: correction)
    }

    /// The search for the other solutions goes on, though with a slip: what was found so far is no longer incomplete.
    private mutating func goOn(_ x: String) {
        for pending in state.pending where !pending.isExtra && pending.x == x {
            state.trail.seen += values(pending.parts.filter(isSolved), of: pending)
            cleared.insert(pending.line)
        }
        state.pending.removeAll { !$0.isExtra && $0.x == x }
    }

    /// The equation of which one solution or all of them were found last, and these solutions.
    private func opened(_ x: String) -> (parent: Strand<Claim>, parts: [Claim])? {
        if let pending = state.pending.last(where: { !$0.isExtra && $0.x == x }) { return (Strand(written: pending.parent, line: pending.line), pending.parts) }
        guard let last = state.claim?.written, isSolved(last), let parent = state.trail.claims.last(where: { !isSolved($0.written) }), parent.fault == nil else { return nil }
        return (parent, [last])
    }

    /// `x_{1} = 1` and then `(x-1)(x^{2}-5x-6) = 0`: not the next problem, but the one above with this solution taken out.
    mutating func takenOut(_ new: Claim) -> Finding? {
        guard let x = single(new), let chain = new.chain, chain.isEquation, chain.exprs[1].isZero, let (parent, parts) = opened(x) else { return nil }
        guard chain.exprs[0].factors.filter({ $0.depends(on: x) }).count > 1, let old = parent.written.chain, let p = solver.polynomial(old, x), let q = solver.polynomial(chain, x) else { return nil }
        guard p.count > 2, p.count == q.count, let a = p.last, let b = q.last, a != 0, b != 0 else { return nil }
        var changed = 0
        for (s, t) in zip(p, q) where abs(s * b - t * a) > 1e-9 * max(1, abs(s * b)) { changed += 1 }
        // All solutions stand there already: only a cubic equation or a higher one is still taken apart.
        let isDone = !state.pending.contains { !$0.isExtra && $0.x == x }
        guard !isDone || p.count > 3 && p[0] != 0 && abs(p[0] * b - q[0] * a) <= 1e-9 * abs(p[0] * b) else { return nil }
        let holds = parts.contains { fit(new, $0) != .different && region(x).compare(new, $0)?.shared.isEmpty == false }
        guard changed > 0, changed < p.count - 1, holds else { return nil }
        let found = explain(parent.written, new)
        goOn(x)
        fail(new, parent)
        return .wrong(found?.mistake ?? Mistake(.differentSolution, "This has other solutions than the equation above."), correction: found?.latex)
    }
}
