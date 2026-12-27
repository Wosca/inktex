import Foundation

/// `T_{1/2} = \frac{\ln 2}{0.2}` for `N(t) = 100e^{-0.2t}`, and the time after which there is twice as much.
extension Judge {
    func halfLife(_ chain: Chain, _ before: Derivation) -> [KnownValue] {
        guard let name = chain.left?.expr.name, let term = Scope.term(name), ["t", "T", "\\tau"].contains(String(term.base)) else { return [] }
        let index = String(term.index), isHalf = ["1,2", "1/2", "\\frac{1}{2}", "0.5", "H", "h"].contains(index)
        guard isHalf || ["2", "D", "d", "V", "v"].contains(index) else { return [] }
        let growths = before.scope.functions.values.filter { $0.parameters.count == 1 }.compactMap { f -> (base: Expr, rate: Expr, power: Expr)? in
            let t = f.parameters[0], powers = before.scope.resolve(f.body).factors.filter { $0.depends(on: t) }
            guard powers.count == 1, case .power(let base, let exponent) = powers[0], base.variables.isEmpty, base.number() > 0, exponent.replacing(t, with: .zero).number() == 0 else { return nil }
            let rate = tidy(exponent.differentiated(by: t))
            return rate.variables.isEmpty ? (base, rate, powers[0]) : nil
        }
        guard growths.count == 1, case let (base, rate, power) = growths[0], case let speed = rate.number() * log(base.number()), speed.isFinite, isHalf ? speed < 0 : speed > 0 else { return [] }
        let isNatural = base == .e, share = isHalf ? .one / .two : Expr.two
        let right = isNatural ? Expr.function(.ln, .two) / tidy(isHalf ? rate.negated : rate) : .function(.ln, share) / (rate.isOne ? .function(.ln, base) : rate * .function(.ln, base))
        let solve = "Solve $\(power.latex)=\(share.latex)$ for the time.", own = abs(isNatural ? rate.number() : base.number())
        var slips: [KnownValue.Slip] = [.init(right.negated, .wrongSign, "This time cannot be negative. " + solve)]
        if let own = Judge.plain(own) { slips.append(.init(share / own, .wrongInverse, "The time stands in the exponent, so a logarithm is needed. " + solve)) }
        if !isNatural, rate.isOne, let gap = Judge.plain(abs(1 - own)) { slips.append(.init((isHalf ? share : .one) / gap, .wrongInverse, "The same share \(isHalf ? "goes" : "is added") each time, not the same amount. " + solve)) }
        return [KnownValue(right: right, slips: slips, isGuess: !index.contains("1"), isNamed: true)]
    }
}
