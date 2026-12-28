import Foundation

/// Where a logarithm belongs to a derivative or an integral: the power rule cannot give `\int\frac{1}{x}\,dx`, and `\frac{y'}{y}` is not yet `y'`.
extension Judge {
    /// `\int\frac{1}{x}\,dx = \frac{x^{0}}{0}+C`
    func powerRuleForReciprocal(_ claim: Claim, _ before: Derivation) -> Finding? {
        func zero(_ e: Expr) -> Bool { e.variables.isEmpty && e.fractionValue?.isZero == true }
        var place: Expr?
        for e in claim.exprs { e.visit { if case .quotient(.power(let a, let n), let b) = $0, a.name != nil, zero(n), zero(b) { place = a } } }
        guard let place, before.expression?.written.hasIndefiniteIntegral == true || claim.exprs.contains(where: \.hasIndefiniteIntegral) else { return nil }
        return .wrong(Mistake(.integral, "The power rule would divide by $0$ here, so it does not work for $\\frac{1}{\(place.latex)}$. Which function has the derivative $\\frac{1}{\(place.latex)}$?", weight: 9), correction: "\\ln|\(place.latex)|+C")
    }

    /// `y' = \ln x+1` below `\frac{y'}{y} = \ln x+1`
    func forgottenDenominator(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard chain.isEquation, chain.exprs.count == 2, let old = before.claim?.written.chain ?? before.known.last, old.isEquation, old.exprs.count == 2, let i = old.exprs.firstIndex(where: { if case .quotient = $0 { return true } else { return false } }), case .quotient(let top, let bottom) = old.exprs[i], bottom.name != nil, top == chain.exprs[0], chain.exprs[1] == old.exprs[1 - i] || Compare.values(chain.exprs[1], old.exprs[1 - i]).isEqual else { return nil }
        // U = 0 is right for \frac{U}{R} = 0.
        guard !Compare.values(old.exprs[1 - i], .zero).isEqual else { return nil }
        // a = -1 below a+1 = 0 and a/c = -1 comes from the other equation.
        if let name = top.name, before.known.contains(where: { $0 != old && $0.isEquation && $0.variables.contains(name) }) { return nil }
        let body = bottom.name.flatMap { before.slopes.curves[$0] ?? before.scope.values[$0] }
        return .wrong(Mistake(.oneSided, "The line above has $\(old.exprs[i].latex)$ on the \(i == 0 ? "left" : "right"): multiply the \(i == 0 ? "right" : "left") side by $\(bottom.latex)$ as well.", weight: 8), correction: top.latex + "=" + Expr.product([body ?? bottom, old.exprs[1 - i]]).latex)
    }
}
