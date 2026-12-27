import Foundation

/// Names with an index below an equation in `x`: `x_{1}` and `x_{2}` are its solutions, or the steps of an iteration.
extension Judge {
    /// Whether `x_{1} = 1.5` below `x^{2}-2 = 0` is only a start for better and better values and does not claim to solve it.
    ///
    /// - Parameter claim: The step with `x` in place of `x_{1}`, for which `finding` came out.
    private func startsIteration(_ step: Step, as claim: Claim, _ finding: Finding) -> Bool {
        guard case .wrong(let mistake, _, _) = finding, let chain = claim.chain, chain.sides.count == 2, let x = chain.solvedName, let name = step.claim.chain?.solvedName, name.hasPrefix(x + "_{"),
              let value = chain.right?.expr, !value.hasPlusMinus, value.variables.isEmpty else { return false }
        if name == x + "_{0}" { return true }
        guard value.rational != nil, let problem = problem(x), !isSolved(problem), let equation = problem.chain, equation.isEquation else { return false }
        let roots = solver.solve(equation.exprs[0], equation.exprs[1], for: x).roots
        guard !roots.contains(where: { tidy($0.expr).rational != nil && !$0.expr.hasDecimals }) else { return false }
        return mistake.weight < 5 || roots.contains { $0.expr.hasDecimals }
    }

    /// Goes back to `before` and takes the step as a statement of its own, if it belongs to an iteration.
    mutating func iterated(_ step: Step, as claim: Claim, _ finding: Finding, from before: Derivation) -> Finding {
        guard step.claim != claim else { return finding }
        let after = state
        state = before
        guard startsIteration(step, as: claim, finding) else {
            state = after
            return finding
        }
        if let pending = state.pending.last, !pending.isExtra { cleared.insert(pending.line) }
        begin(step.claim)
        return .silent
    }

    /// `x_{1} = 2`, `x_{2} = -3`: the values that a claim gives to names with an index
    func numberedValues(_ claim: Claim) -> [String: Expr] {
        claim.chains.reduce(into: [:]) { all, chain in
            guard let name = chain.left?.expr.name, name.contains("_{"), chain.modulus == nil, chain.sides.count > 1, chain.relations.allSatisfy(\.claimsEquality) else { return }
            // x_{2} = 7-x_{1} takes the value from its neighbour.
            if let value = chain.right?.expr.replacing(all), value.variables.isEmpty { all[name] = value }
        }
    }

    /// Whether the page has `x_{1} = 2` or the like with this value.
    func isNumbered(_ value: Double, _ x: String) -> Bool {
        state.trail.values.contains { $0.key.hasPrefix(x + "_{") && abs(number($0.value) - value) <= ($0.value.hasDecimals ? 1e-2 : 1e-7) * max(1, abs(value)) }
    }

    /// Whether this was written as `x_{1} = 5`, so that `x_{2}` is still to come.
    func isNumbered(_ claim: Claim, _ x: String) -> Bool {
        guard let value = claim.chain?.right?.expr else { return false }
        return state.trail.values.contains { $0.key.hasPrefix(x + "_{") && $0.value == value }
    }

    /// `x_{3} = -2` or `x_{3,4} = \pm 4` after other solutions of the same equation: with an index it is certainly meant as one of them. So is `u = 8` below `x = \pm 2`, if `u = x^{2}`.
    mutating func numberedValue(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let x = single(new), isSolved(new), isSolved(current.written), case .values(_, let values) = target(new).asValues, case let above = single(current.written) else { return nil }
        let isLinked = above != nil && above != x && link(x)?.variables == above.map { [$0] }
        // L = \{0, 1\} after a case without solutions
        var isSet = false
        if case .member = new, current.written == .noSolution { isSet = true }
        guard isLinked || isSet || above == x && isNumbered(new, x) && (values[0].hasPlusMinus || !current.written.exprs.contains(where: \.hasPlusMinus)),
              let problem = problem(x), let equation = problem.chain, equation.isEquation, !solver.solve(equation.exprs[0], equation.exprs[1], for: x).roots.isEmpty,
              let wrong = values.flatMap(\.branches).first(where: { number($0).isFinite && !includes(problem, x, number($0)) }) else { return nil }
        // The remark about lost solutions is no longer needed next to this one.
        for pending in state.pending where !pending.isExtra && pending.x == x { cleared.insert(pending.line) }
        state.pending.removeAll { !$0.isExtra && $0.x == x }
        fail(new, Strand(written: problem, line: line))
        // y = 2\cdot 3+1 is only worked out.
        if equation.solvedName == x, let found = explain(problem, new) { return .wrong(found.mistake, correction: found.latex) }
        return .wrong(Mistake(.differentSolution, reason(Root(value: number(wrong), expr: tidy(wrong)), x, problem)), correction: solutions(problem, x))
    }
}
