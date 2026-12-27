import Foundation

/// `x^{2} = x+2` and `x^{2}-x-2 = 0` as the first line below `f(x) = x^{2}` and `g(x) = x+2`: where the two graphs meet
extension Judge {
    func meetingCurves(_ chain: Chain, _ before: Derivation) -> Finding? {
        let text = chain.latex.replacingOccurrences(of: "\\left", with: "")
        guard !text.contains("circ"), !before.scope.functions.keys.contains(where: { text.contains($0 + "(") }) else { return nil }
        guard chain.isEquation, chain.sides.count == 2, chain.exprs.count == 2, chain.variables.count == 1, let x = chain.variables.first, chain.solvedName == nil, before.scope.functions.count == 2, before.slopes.entries.isEmpty, before.claim.map({ $0.written.chain.map { if case .apply(_, 0, [.variable(x)])? = $0.left?.expr { return true } else { return false } } ?? false }) ?? true, case let all = before.scope.functions.sorted(by: { $0.key < $1.key }).map(\.value), all.allSatisfy({ $0.parameters == [x] && $0.body.variables == [x] && !$0.body.usesCalculus && !$0.body.hasUnknownFunction }) else { return nil }
        let (f, g) = (all[0].body, all[1].body), meeting = Chain(f, .equal, g)
        if EquationDiagnosis.ratio(f, g, chain.exprs[0], chain.exprs[1]) != nil { return .correct() }
        // One of the two or both together may be meant.
        for other in [f, g, f + g, f * g] where EquationDiagnosis.ratio(other, .zero, chain.exprs[0], chain.exprs[1]) != nil { return nil }
        guard let found = explain(.chain(meeting), .chain(chain)), found.mistake.weight >= 5, before.latex.contains("=") else { return nil }
        return .wrong(found.mistake, correction: found.latex)
    }
}
