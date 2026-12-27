import Foundation

/// Formulas that everybody knows by their letters: `W = G\cdot p` for percentages, `z = \frac{x-\mu}{\sigma}` for the normal distribution.
extension Judge {
    /// `W = 20` for `G = 80` and `p = 25\%`
    func percentParts(_ chain: Chain, _ before: Derivation) -> [KnownValue] {
        guard let name = chain.left?.expr.name, ["G", "W", "p"].contains(name) else { return [] }
        let values = ["G", "W", "p"].reduce(into: [String: Expr]()) { all, name in all[name] = before.scope.values[name].flatMap { $0.variables.isEmpty && !$0.hasMatrix ? $0 : nil } }
        // p = 25\%, or 25 without the sign
        func share(_ p: Expr) -> Expr { p.number() > 1 && !p.contains(where: { $0.percentage != nil }) ? p / Expr(100) : p }
        let rule = "$W=G\\cdot p$"
        if name == "W", let whole = values["G"], let p = values["p"].map(share), p.number() > 0 {
            let hundred = "$p$ means hundredths: $\(Difference.text(p.number() * 100, 6))\\%=\(Difference.text(p.number(), 6))$."
            // 200\cdot\frac{p}{100} with p = 15\%
            let twice = chain.exprs[1].depends(on: "p") ? [KnownValue(right: whole * p / Expr(100), isGuess: true)] : []
            return twice + [KnownValue(right: whole * p, way: whole * p, slips: [
                .init(whole / p, .percentage, "Multiply for the part: \(rule)."), .init(whole / (Expr(100) * p), .percentage, "\(hundred) Multiply by that: \(rule)."), .init(whole * Expr(100) * p, .percentage, hundred),
                .init(whole * (.one - p), .percentage, "This is what is left. The part itself is \(rule).")
            ])]
        }
        if name == "G", let part = values["W"], let p = values["p"].map(share), p.number() > 0 {
            let twice = chain.exprs[1].depends(on: "p") ? [KnownValue(right: part / p * Expr(100), isGuess: true)] : []
            return twice + [KnownValue(right: part / p, way: part / p, slips: [.init(part * p, .percentage, "The part is given here, so divide by $p$: \(rule)."), .init(part / (Expr(100) * p), .percentage, "With \(rule) divide by $\(Difference.text(p.number(), 6))$, not by $\(Difference.text(p.number() * 100, 6))$.")])]
        }
        guard name == "p", let whole = values["G"], let part = values["W"], whole.number() != 0, part.number() != 0 else { return [] }
        return [KnownValue(right: part / whole, way: part / whole, slips: [.init(whole / part, .percentage, "This is upside down: the part belongs on top, $p=\\frac{W}{G}$.")]), KnownValue(right: Expr(100) * part / whole)]
    }

    /// `q = 1.05` for `p = 5\%`, and `q = 0.7` for the chance `p = 0.3`
    func growthFactor(_ chain: Chain, _ before: Derivation) -> [KnownValue] {
        guard chain.left?.expr.name == "q" else { return [] }
        let shares = ["p", "i", "r"].compactMap { before.scope.values[$0] }.filter { $0.variables.isEmpty && !$0.hasMatrix && $0.number() > 0 }
        guard shares.count == 1, case let p = shares[0], let own = Judge.plain(p.number()) else { return [] }
        let isPercent = p.contains { $0.percentage != nil }, isGrowth = isPercent || before.scope.values["K_{0}"] != nil, isWhole = !isPercent && p.number() >= 1
        guard isGrowth, let share = isWhole ? Judge.plain(p.number() / 100) : own, share.number() < 1, let up = Judge.plain(1 + share.number()), let down = Judge.plain(1 - share.number()), let whole = Judge.plain(share.number() * 100) else {
            return p.number() < 1 ? [KnownValue(right: tidy(.one - p), isGuess: true)] : []
        }
        let hundredths = "$\(whole.latex)\\%$ is $\(share.latex)$, so the factor is $1+\(share.latex)$, or $1-\(share.latex)$ for a loss."
        var slips: [KnownValue.Slip] = [.init(share, .percentage, "This is only the share. What was there before stays: the factor is $1+\(share.latex)$, or $1-\(share.latex)$ for a loss."), .init(.one + whole, .percentage, hundredths)]
        if share.number() < 0.1 { slips.append(.init(.one + share * Expr(10), .percentage, hundredths)) }
        return [KnownValue(right: up, slips: slips, isGuess: true, isNamed: true), KnownValue(right: down, isGuess: true)]
    }

    /// `z = \frac{130-100}{15}` for `\mu = 100`, `\sigma = 15` and `x = 130`
    func standardised(_ chain: Chain, _ before: Derivation) -> [KnownValue] {
        guard let name = chain.left?.expr.name, name == "z" || name == "Z", let mean = before.scope.values["\\mu"], let spread = before.scope.values["\\sigma"], mean.variables.isEmpty, spread.variables.isEmpty, spread.number() > 0 else { return [] }
        var value = ["x", "X", "\\overline{x}"].lazyCompactMap { before.scope.values[$0] ?? before.found[$0] }.first { $0.variables.isEmpty }
        if value == nil, case .quotient(let top, _) = chain.exprs[1], top.terms.count == 2 {
            let numbers = top.terms.map { $0.unsigned.1 }.filter { $0.variables.isEmpty && $0.number() != mean.number() }
            value = numbers.count == 1 ? numbers[0] : nil
        }
        guard let value else { return [] }
        let rule = "$\(name)=\\frac{x-\\mu}{\\sigma}$"
        return [KnownValue(right: (value - mean) / spread, way: (value - mean) / spread, slips: [
            .init((mean - value) / spread, .wrongSign, "Take the mean away from the value, not the other way round: \(rule)."), .init((value - spread) / mean, .substitution, "$\\mu$ and $\\sigma$ changed places: \(rule)."),
            .init((value - mean) / .power(spread, .two), .probability, "Divide by $\\sigma$, not by $\\sigma^{2}$: \(rule).")
        ], isGuess: true)]
    }
}
