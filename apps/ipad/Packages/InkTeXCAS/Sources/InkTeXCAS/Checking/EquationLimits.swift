import Foundation

/// Conditions that stand below an equation and shut out numbers that it allows: `x \geq 5` for `\sqrt{5-x} = 2`.
extension Judge {
    /// The slip in `x \geq 5` below `5-x \geq 0`, or in `x > -3` for `\log_{2}(x-3)`. A condition that may have another reason stays without a mark.
    mutating func wrongLimit(_ new: Claim, _ x: String) -> Finding? {
        guard let chain = new.chain, chain.exprs.count == 2, chain.relations[0].isInequality, state.bounds.question == nil, state.claim?.fault == nil,
              let source = state.bounds.origin ?? state.origin, source.chain?.isEquation == true, let needs = source.requirements(on: x)?.filter({ $0.denominator == nil }), !needs.isEmpty else { return nil }
        let region = region(x), whole = Claim.all(needs.map(\.claim))
        guard let edge = region.edges(new)?.first, region.edges(new)?.count == 1, region.compare(whole, new)?.isEqual != true else { return nil }
        // x > -3 below 2x > -6
        if let slip = state.bounds.slip, slip.line + 1 >= line, region.compare(slip.written, new)?.isEqual == true {
            state.bounds.slip = new.isAnswer ? nil : Strand(written: new, fault: slip.fault, line: line)
            return .correct(follows: slip.fault)
        }
        // The condition above that is not solved yet
        let above = state.limits.filter { single($0) == x && $0.isBound }, solved = above.filter(\.isAnswer)
        if let open = above.first(where: { claim in !claim.isAnswer && !solved.contains { region.compare($0, claim)?.isEqual == true } }) {
            if edge == 0, new.isAnswer { return nil }
            guard let result = misworked(new, open) else { return new.isAnswer && cutsOff(new, source, x) ? .silent : nil }
            if !new.isAnswer { state.bounds.slip = Strand(written: new, fault: line, line: line) }
            return result
        }
        guard above.isEmpty, new.isAnswer, edge != 0 else { return nil }
        func ends(_ claim: Claim, at value: Double) -> Bool { region.edges(claim).map { $0.count == 1 && abs($0[0] - value) < 1e-9 } == true }
        let isOther = source.contains { (e: Expr) in e.depends(on: x) && abs(region.value(e, at: edge)) < 1e-9 }
        if !isOther, let need = needs.first(where: { ends($0.claim, at: -edge) }), let inside = need.claim.chain?.exprs.first {
            return .wrong(Mistake(.domain, "\(inside.inline) is zero for $\(x)=\(Difference.text(-edge))$, not for $\(x)=\(Difference.text(edge))$."), correction: solutions(need.claim, x))
        }
        // x \geq 5 for \sqrt{5-x}, and x > 6 for \ln(x-3), if that costs a solution
        guard cutsOff(new, source, x), let spans = region.spans(whole), spans.count == 1, case let last = [spans[0].from, spans[0].to].compactMap(\.?.value), last.count == 1, let need = needs.first(where: { ends($0.claim, at: last[0]) }) else { return nil }
        return .wrong(Mistake(.domain, "\(need.text). Solve this for $\(x)$ again."), correction: solutions(need.claim, x))
    }

    /// Goes from one condition to the next as in a page of inequalities.
    private func misworked(_ new: Claim, _ open: Claim) -> Finding? {
        var page = self
        page.state.claim = Strand(written: open, line: line - 1)
        (page.state.origin, page.state.bounds, page.state.pending) = (open, Bounds(), [])
        guard let result = page.bounded(new, Step(claim: new)), case .wrong(let mistake, _, _) = result, new.isAnswer || mistake.weight >= 5 else { return nil }
        return result
    }

    /// Whether an equation has a solution that breaks a condition.
    private func cutsOff(_ new: Claim, _ source: Claim, _ x: String) -> Bool {
        guard let chain = source.chain, chain.exprs.count == 2 else { return false }
        return solver.solve(chain.exprs[0], chain.exprs[1], for: x).roots.contains { !region(x).holds(new, at: $0.value) }
    }
}
