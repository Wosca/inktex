import Foundation

/// Lines in which each term was changed on its own although nothing allows it, and where one of the solutions fits by chance: `2u-6u+8 = 0` below `u^{2}-6u+8 = 0`, `x-3+2 = 0` below `x^{2}-3x+2 = 0`, `2x-3x+\ln 2 = 0` below `e^{2x}-3e^{x}+2 = 0`.
extension Judge {
    /// The slip in such a line. Without it, the line above would only be said to have lost a solution. With the same solutions, `2x-\ln 3-x = 0` below `e^{2x}-3e^{x} = 0` is right.
    mutating func changedTermwise(_ new: Claim, _ current: Strand<Claim>, _ step: Step, _ x: String, isSame: Bool = false) -> Finding? {
        guard let old = current.written.chain, let chain = new.chain, old.isEquation, chain.isEquation, old.exprs.count == 2, chain.exprs.count == 2, !isSame || !isTranscendental(old), isChangedTermwise(old, chain, x) else { return nil }
        let before = state, finding = elsewhere(new, current, step, isDifferent: true)
        if finding.rank == 3 { return finding }
        state = before
        fail(new, current)
        return .wrong(termwiseSlip(old, chain, x), follows: current.fault)
    }

    /// Terms that belong together still stand side by side, so nothing was divided out.
    private func isChangedTermwise(_ old: Chain, _ new: Chain, _ x: String) -> Bool {
        guard new.solvedName == nil, new.exprs.contains(where: { hasLikeTerms($0) }), new.exprs.contains(where: \.isZero) || !isDividedCleanly(old, new), let f = algebra.form(old.exprs[0] - old.exprs[1]), let g = algebra.form(new.exprs[0] - new.exprs[1]), f.isPolynomial, g.isPolynomial, !g.isZero else { return false }
        // The logarithm of every term
        guard f.atoms == g.atoms else { return isTranscendental(old) && !isTranscendental(new) && old.exprs.contains { $0.terms.filter { $0.depends(on: x) }.count > 1 } && new.exprs.contains { hasLikeTerms($0, about: x) } }
        guard let factor = try? algebra.divide(f, g), factor.isPolynomial else { return false }
        // x-5+2 = 0 for x^{2}-5x+2x = 0: every term had the factor.
        return !old.exprs.flatMap(\.terms).allSatisfy { term in algebra.form(term).flatMap { try? algebra.divide($0, factor) }?.isPolynomial == true }
    }

    private func isTranscendental(_ chain: Chain) -> Bool { chain.exprs.contains { $0.contains { if case .power(_, let n) = $0 { return !n.variables.isEmpty } else { return false } } } }

    private func hasLikeTerms(_ e: Expr, about x: String? = nil) -> Bool {
        let terms = e.terms.filter { x == nil || $0.depends(on: x!) }
        guard terms.count > 1, let f = algebra.form(Expr.total(terms)), f.isPolynomial else { return false }
        return f.top.terms.count < terms.count
    }

    private func termwiseSlip(_ old: Chain, _ new: Chain, _ x: String) -> Mistake {
        if isTranscendental(old) { return Mistake(.logOfSum, "The logarithm of a sum is not the sum of the logarithms, so it cannot be taken term by term.", weight: 7) }
        let was = old.exprs.flatMap(\.terms).filter { !$0.isZero }, now = new.exprs.flatMap(\.terms).filter { !$0.isZero }
        if was.count == now.count, let left = zip(was, now).first(where: { $0 == $1 })?.0, zip(was, now).allSatisfy({ $0 == $1 || Compare.values($0, .multiply([$1, .variable(x)])).isEqual }), zip(was, now).contains(where: { $0 != $1 }) {
            return Mistake(.partOfSideDivided, "Dividing by \(Expr.variable(x).inline) changes every term, also \(left.unsigned.1.inline).", weight: 7)
        }
        return Mistake(.differentSolution, "This does not have the same solutions as the line above. Check what changed in each term.", weight: 5)
    }
}
