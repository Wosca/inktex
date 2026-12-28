import Foundation

/// The second root of an even power that makes no sense for what the letter stands for: growth factors, rates, probabilities, edges.
extension Judge {
    /// Why a solution may be left out that solves the equation: `p = 1.8` for `(1-p)^{2} = 0.64`, `q = -\sqrt[10]{2}` for `1000q^{10} = 2000`.
    func senselessNote(_ x: String, _ lost: [Root], _ kept: [Root], _ new: Claim) -> String? {
        let page = (state.known + state.trail.claims.flatMap(\.written.chains)).filter { $0.variables.contains(x) }
        if let base = rate(x, page), lost.allSatisfy({ region(x).value(base, at: $0.value) < 0 }), kept.allSatisfy({ region(x).value(base, at: $0.value) > 0 }) { return " Leaving it out is fine if \(base.inline) is positive." }
        if ["p", "q", "w"].contains(x), lost.allSatisfy({ !(0...1).contains($0.value) }), kept.allSatisfy({ (0...1).contains($0.value) }), page.contains(where: { $0.exprs.contains { hasOpposite($0, x) } }) { return " Leaving it out is fine for a probability." }
        guard lost.allSatisfy({ $0.value < 0 }), kept.allSatisfy({ $0.value > 0 }) else { return nil }
        if isSolved(new), let log = logarithm(of: x, page.filter { $0.variables.count > 1 }) { return " Leaving it out is right, for \(log.inline) needs $\(x)>0$." }
        return x == "q" && page.contains { isMultipleOfPower($0, x, isPlain: true) } || page.contains { isMultipleOfPower($0, x) } ? " Leaving it out is fine for a positive quantity." : nil
    }

    /// `1+\frac{p}{100}`, `1-p` or `1+r` with a power: what is left or added in every step
    private func rate(_ x: String, _ page: [Chain]) -> Expr? {
        var found: Expr?
        for e in page.flatMap(\.exprs) where found == nil {
            e.visit { node in
                guard case .power(let base, let n) = node, n.rational?.isInteger != false, base.terms.count == 2, base.terms.contains(.one), let part = base.terms.first(where: { $0 != .one }), part.variables == [x], let factor = tidy(.quotient(part, .variable(x))).rational else { return }
                if factor.magnitude == Rational(1, 100) || factor.magnitude.isOne && ["p", "r", "i", "q", "j"].contains(x) { found = base }
            }
        }
        return found
    }

    /// `1-p` stands next to p.
    private func hasOpposite(_ e: Expr, _ x: String) -> Bool { e.contains { $0.terms.count == 2 && $0.terms.contains(.one) && $0.terms.contains(.negative(.variable(x))) } }

    /// `\log x` in `\log x+\log y = 2`
    private func logarithm(of x: String, _ page: [Chain]) -> Expr? {
        var found: Expr?
        for e in page.flatMap(\.exprs) where found == nil { e.visit { if let (u, _) = LogarithmDiagnosis.parts($0), u.name == x { found = $0 } } }
        return found
    }

    /// `1000q^{10} = 2000`, `6a^{2} = 150`, `80 = 5t^{2}`: a formula with a value put in, and not `x^{2} = 9`.
    private func isMultipleOfPower(_ chain: Chain, _ x: String, isPlain: Bool = false) -> Bool {
        guard chain.isEquation, chain.exprs.count == 2, chain.variables == [x], !["x", "y", "z", "u", "w", "n", "k", "m"].contains(x) else { return false }
        return zip(chain.exprs, chain.exprs.reversed()).contains { side, value in
            guard value.variables.isEmpty, number(value) > 0, let part = side.factors.first(where: { $0.depends(on: x) }), case .power(.variable(x), let n) = part, n.int.map({ $0 > 1 }) == true else { return false }
            return isPlain || side.factors.count > 1
        }
    }
}
