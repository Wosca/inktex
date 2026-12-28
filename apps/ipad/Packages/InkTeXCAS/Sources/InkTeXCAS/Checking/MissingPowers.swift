import Foundation

/// Corrections for sides of a triangle and the like.
extension Judge {
    /// `\sqrt{3^{2}+4^{2}}` for `\sqrt{3+4}`: the student's own line with the powers that are missing in it.
    func withPowers(_ e: Expr, where isRight: (Expr) -> Bool) -> Expr? {
        for n in 2...3 where budget.check() {
            let others = e.changed { node -> [(Expr, Int)] in
                guard case .sum(let all) = node, all.count < 5, node.variables.isEmpty, all.allSatisfy({ $0.unsigned.1.rational != nil }) else { return [] }
                return [(.sum(all.map { $0.unsigned.isNegative ? .negative($0.unsigned.1 ^ n) : $0 ^ n }), n)]
            }
            if let right = others.first(where: { isRight($0.0) }) { return right.0 }
        }
        return nil
    }

    /// The line `c = \sqrt{3+4}` as it should be, below a formula and the values that go into it.
    func putRight(_ new: Claim, _ mistake: Mistake) -> String? {
        guard let chain = new.chain, chain.isEquation, let x = chain.solvedName, let value = chain.right?.expr, value.variables.isEmpty else { return nil }
        let values = state.found.merging(state.given) { $1 }.filter { $0.key != x }
        guard let formula = state.known.last(where: { $0.isEquation && $0.variables.count > 1 && $0.variables.contains(x) && $0.variables.subtracting([x]).isSubset(of: values.keys) }) else { return nil }
        let claim = Claim.chain(formula.replacing(values))
        if mistake.kind == .powerOfProduct, let right = withPowers(value, where: { includes(claim, x, number($0)) }) { return "\(x)=\(right.latex)" }
        return positiveValue(claim, x, like: new)
    }

    /// `c = 5` rather than `c = \pm 5` for `c^{2} = 3^{2}+4^{2}`, if the student has a positive value as well.
    private func positiveValue(_ claim: Claim, _ x: String, like new: Claim) -> String? {
        guard let own = new.chain?.exprs.last.map({ number($0) }), own > 0, let spans = region(x).spans(claim), spans.count == 2, spans.allSatisfy(\.isPoint), let root = spans[1].from, root.value > 0, abs(spans[0].from!.value + root.value) < 1e-9 * root.value else { return nil }
        let value = shown(root, like: new.hasDecimals ? new : nil)
        return Printer.join(x + (value.isExact ? "=" : Relation.approximately.rawValue + " "), value.text)
    }
}
