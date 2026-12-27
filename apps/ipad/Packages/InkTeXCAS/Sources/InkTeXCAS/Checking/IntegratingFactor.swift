import Foundation

/// `e^{2x}y'+2e^{2x}y = 6` below `y'+2y = 6`: the whole equation has to be multiplied by the integrating factor.
extension Judge {
    func integratingFactor(_ old: Chain, _ new: Chain, _ x: String, _ y: String) -> (mistake: Mistake, correction: String?)? {
        guard old.isEquation, new.isEquation, old.exprs.count == 2, new.exprs.count == 2 else { return nil }
        let sides = (old.exprs + new.exprs).compactMap { withPrime($0, x, y) }
        guard sides.count == 4 else { return nil }
        let (l, r, left, right) = (sides[0], sides[1], sides[2], sides[3])
        func at(_ e: Expr, _ n: Expr) -> Expr { e.replacing(part: Self.prime, with: n) }
        func front(_ e: Expr) -> Expr { at(e, .one) - at(e, .zero) }
        // The equation as it is mostly written: everything with y on the left
        guard !r.depends(on: y), !r.contains(where: { $0 == Self.prime }), !r.isZero, let a = algebra.form(front(l)), !a.isZero, let b = algebra.form(front(left)), let quotient = algebra.form(.quotient(algebra.expr(b), algebra.expr(a))) else { return nil }
        let m = algebra.expr(quotient)
        guard m.depends(on: x), !m.depends(on: y), !m.contains(where: { $0 == Self.prime }), budget.check() else { return nil }
        func times(_ e: Expr) -> Expr { .total(e.terms.map { algebra.neat(.multiply([m, $0])) }) }
        let isRight = isSame(right, .multiply([m, r])) == true, isLeft = isSame(left, .multiply([m, l])) == true, whole = new.left!.latex + "=" + times(old.exprs[1]).latex
        if isLeft, !isRight {
            if case .quotient(.one, let d) = m, isSame(right, r) == true { return (Mistake(.oneSided, "Only the left side was divided by \(d.inline). Divide the right side by it as well.", weight: 8), whole) }
            guard isSame(right, r) == true else { return (Mistake(.oneSided, "The left side was multiplied by \(m.inline). Do the same with the right side: \(Expr.multiply([m, r.neat]).inline).", weight: 6), whole) }
            return (Mistake(.oneSided, "Only the left side was multiplied by \(m.inline). Multiply the right side by it as well.", weight: 8), whole)
        }
        guard !isLeft, isRight || isSame(right, r) == true else { return nil }
        let rest = at(l, .zero), own = at(left, .zero)
        if case .derivative = new.exprs[0] {
            let lead = algebra.expr(a), first = Expr.multiply([lead, .variable(y)])
            // (x^{2}y)' = x^{2} for xy'+y = x^{2}
            if !lead.isOne, isSame(rest, .multiply([lead.differentiated(by: x), .variable(y)])) == true {
                return (Mistake(.differentialEquation, "The left side of the equation is already a derivative, the one of \(first.inline).", weight: 7), "(\(first.latex))^{\\prime}=\(old.exprs[1].latex)")
            }
            // (x^{2}y)' = \ldots for y'+3y = \ldots
            let factor = algebra.expr(b), product = Expr.multiply([factor, .variable(y)]), open = Expr.total([.multiply([factor, Expr.variable(y + "^{\\prime}")]), algebra.neat(own)])
            var text = "\(product.inline) has the derivative \(open.inline), but the line above multiplied by \(m.inline) has \(algebra.neat(.multiply([m, rest])).inline) at the end."
            if let p = algebra.form(.quotient(rest, .multiply([algebra.expr(a), .variable(y)]))).map(algebra.expr), !p.depends(on: y), let power = p.antiderivative(by: x, algebra), let factor = algebra.form(.power(.e, power.map { if case .function(.abs, let u) = $0 { return u } else { return $0 } })).map(algebra.expr) { text += lead.isOne ? " The integrating factor is \(factor.inline)." : " Divide the equation by \(lead.inline) first. The integrating factor is then \(factor.inline)." }
            return (Mistake(.differentialEquation, text, weight: 7), nil)
        }
        guard isSame(own, rest) == true, !rest.isZero else { return nil }
        return (Mistake(.oneSided, "Multiply every term by \(m.inline), also \(algebra.neat(rest).inline).", weight: 7), times(l).replacing(part: Self.prime, with: .variable(y + "^{\\prime}")).latex + "=" + times(old.exprs[1]).latex)
    }

    /// A side with `\upsilon` for `y'` and the derivative of a product opened.
    private func withPrime(_ e: Expr, _ x: String, _ y: String) -> Expr? {
        var isKnown = true
        let open = plain(e, x, y).map { node -> Expr in
            switch node {
            case .apply(y, 1, [.variable(x)]): return Self.prime
            case .derivative(let a, x, 1): return derivative(a, x, y) ?? { isKnown = false; return node }()
            case .apply(y, _, _): isKnown = false; return node
            default: return node
            }
        }
        return isKnown && !open.usesCalculus && !open.variables.contains(where: Expr.isDifferential) ? open : nil
    }
}
