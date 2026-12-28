import Foundation

/// The same share more each time: `K_{0} = 1000` and `p = 5\%` belong to `K_{n} = 1000\cdot 1.05^{n}`. With a loss it is `0.95^{n}`, without interest on interest `1000(1+0.05n)`.
extension Judge {
    private struct SteadyGrowth {
        var base: String
        var start: Expr
        var name: String
        var share: Expr

        func value(_ n: Int, _ sign: Expr = .one) -> Expr { start * .raise(Judge.plain(1 + sign.number() * share.number()) ?? .one + sign * share, Expr(n)) }
        func simple(_ n: Int, _ sign: Expr = .one) -> Expr { start * (.one + sign * share * Expr(n)) }
        /// `1.05`
        var factor: String { Difference.text(1 + share.number(), 6) }
        /// `1.5` for 5%
        var tenfold: Expr? { share.number() < 0.1 ? .one + Expr(10) * share : nil }
        /// `5\%`
        var percent: String { "$\(Difference.text(share.number() * 100, 6))\\%$" }
        var asNumber: String { "\(percent) is $\(Difference.text(share.number(), 6))$" }
    }

    private func growths(_ before: Derivation) -> [SteadyGrowth] {
        let values = before.scope.values.filter { $0.value.variables.isEmpty && !$0.value.hasMatrix && !$0.value.isComplex && !$0.value.hasPlusMinus }
        let shares = ["p", "r", "i", "z"].compactMap { name in values[name].map { (name, $0) } }
        guard shares.count == 1, case (let name, var share) = shares[0] else { return [] }
        // p = 3 as in K_{n} = K_{0}(1+\frac{p}{100})^{n}
        if name == "p", values["K_{0}"] != nil, share.number() >= 1, share.number() < 100, let part = Judge.plain(share.number() / 100) { share = part }
        guard share.number() > 0, share.number() < 1 else { return [] }
        return values.keys.sorted().compactMap { key in Scope.term(key).flatMap { $0.index == "0" ? SteadyGrowth(base: String($0.base), start: values[key]!, name: name, share: share) : nil } }
    }

    /// `K_{3} = 1000\cdot 1.05^{3}`
    func growth(_ base: String, _ k: Int, _ before: Derivation) -> [KnownValue] {
        guard k > 0, let one = growths(before).first(where: { $0.base == base }) else { return [] }
        let power = "Raise the factor to the power of the number of steps, do not multiply it by that number.", less = Expr.one.negated
        var slips = [k - 1, k + 1].filter { $0 > 0 }.map { KnownValue.Slip(one.value($0), .counting, "From $\(base)_{0}$ to $\(base)_{\(k)}$ there \(k == 1 ? "is $1$ step" : "are $\(k)$ steps"), so the exponent is $\(k)$.") }
        if k == 1 { slips.append(.init(one.start * one.share, .percentage, "This is only the share of \(one.percent). $\(base)_{1}$ is what is there afterwards, together with the old amount.")) }
        if k > 1 { slips.append(.init(one.start * (.one + one.share) * Expr(k), .addedExponents, power)) }
        if let factor = one.tenfold { slips.append(.init(one.start * .raise(factor, Expr(k)), .percentage, "\(one.asNumber), so the factor is $\(one.factor)$.")) }
        var all = [KnownValue(right: one.value(k), way: one.value(k), slips: slips, isGuess: true, isNamed: true), KnownValue(right: one.value(k, less), isGuess: true), KnownValue(right: one.simple(k), isGuess: true), KnownValue(right: one.simple(k, less), isGuess: true)]
        // 1050\cdot 1.05 from the year before
        if let last = before.scope.values["\(base)_{\(k - 1)}"], k > 1, last.variables.isEmpty { all += [one.share, one.share.negated].map { KnownValue(right: last * (.one + $0), isGuess: true) } }
        return all
    }

    /// `K_{n} = 1000\cdot 0.05^{n}` or `K(t) = 1000\cdot 1.5^{t}`
    func growthFormula(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard chain.isEquation, chain.sides.count == chain.exprs.count, let left = chain.left?.expr, let body = chain.exprs.last, body.variables.count == 1, let n = body.variables.first, !body.usesCalculus, !body.hasUnknownFunction else { return nil }
        let base: String
        switch left {
        case .apply(let name, 0, [.variable(n)]): base = name
        default:
            guard let name = left.name, let term = Scope.term(name), term.index == n else { return nil }
            base = String(term.base)
        }
        guard let one = growths(before).first(where: { $0.base == base }) else { return nil }
        func fits(_ right: (Int) -> Expr) -> Bool { (1...3).allSatisfy { k in Compare.values(body.replacing(n, with: Expr(k)), right(k)).isEqual } }
        let less = Expr.one.negated
        if fits({ one.value($0) }) || fits({ one.value($0, less) }) || fits({ one.simple($0) }) || fits({ one.simple($0, less) }) { return .correct() }
        func wrong(_ hint: String, _ kind: MistakeKind, isUp: Bool = true) -> Finding { .wrong(Mistake(kind, hint, weight: 7), correction: isUp ? chain.left!.latex + "=\(one.start.latex)\\cdot \(one.factor)^{\(n)}" : nil) }
        let share = Difference.text(one.share.number(), 6)
        if fits({ one.start * .raise(one.share, Expr($0)) }) { return wrong("With the factor $\(share)$ only that share would be left each time. The old amount belongs to the factor as well: $1+\(share)$, or $1-\(share)$ for a loss.", .percentage, isUp: false) }
        if let factor = one.tenfold, fits({ one.start * .raise(factor, Expr($0)) }) { return wrong("\(one.asNumber), so the factor is $\(one.factor)$.", .percentage) }
        if fits({ one.start * (.one + one.share) * Expr($0) }) { return wrong("Raise the factor to the power of $\(n)$, do not multiply it by $\(n)$.", .addedExponents) }
        return nil
    }
}
