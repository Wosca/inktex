import Foundation

/// Values that are put into a formula on the same line.
extension Judge {
    /// `\frac{a}{b} = 3` below `(\frac{a}{b})^{m} = 3`: a part gets a value that does not follow, as `m` is not known. What the equation says then is `3^{m} = 3`.
    func withPart(_ all: Line) -> Chain? {
        guard let first = all.steps.first, !first.isDerived, all.steps.count == 1 || all.steps[1].isDerived, first.conditions.isEmpty, let chain = first.claim.chain, chain.isEquation, chain.sides.count == 2, let part = chain.left?.expr, let value = chain.right?.expr,
              part.name == nil, !part.variables.isEmpty, value.variables.isEmpty, let old = state.claim?.written.chain, old.isEquation, old.exprs.contains(where: { e in e != part && e.contains { $0 == part } }) else { return nil }
        let new = old.map { $0.replacing(part: part, with: value) }, rest = new.variables
        // 3x+2y = 7 and y = 2 say what 3x is.
        guard !state.known.contains(where: { $0 != old && !$0.variables.isDisjoint(with: old.variables) }), rest.allSatisfy({ state.scope.values[$0] == nil && state.given[$0] == nil }) else { return nil }
        // 2x = 6 below 2x+3y = 6 is about the point with y = 0.
        if old.hasSingleLetters, rest.isDisjoint(with: part.variables), case let zeros = Dictionary(uniqueKeysWithValues: rest.map { ($0, Expr.zero) }), identity.compare(new.exprs[0].replacing(zeros), new.exprs[1].replacing(zeros), explains: false).isEqual { return nil }
        // xy = 1 follows from v+xy = 1+v.
        if !rest.isEmpty, identity.compare(new.exprs[0], new.exprs[1], explains: false).isEqual { return nil }
        return rest.isEmpty || !rest.isDisjoint(with: part.variables) || all.steps.dropFirst().contains(where: { !$0.claim.variables.isSubset(of: rest) }) ? nil : new
    }

    /// `x = 2 \Rightarrow y = 7` below `y = 3x+1`
    mutating func pair(_ all: Line) -> Finding? {
        guard all.steps.count == 2, all.steps[1].isDerived, !all.steps[0].isDerived, all.steps.allSatisfy({ $0.conditions.isEmpty }) else { return nil }
        let first = all.steps[0].claim, second = all.steps[1].claim
        guard let x = first.chain?.solvedName, let y = second.chain?.solvedName, x != y, [first, second].allSatisfy({ $0.chain?.right?.expr.variables.isEmpty == true }) else { return nil }
        var step = all.steps[1]
        step.conditions = [first]
        return pair(second, step)
    }

    /// `x = 1, y = 2` or `x = 1 \text{ or } y = 2` for `(x-1)(y-2) = 0`: each of them is enough.
    private func solvesFactors(_ claim: Claim) -> Bool {
        var parts: [Claim] = []
        if case .any(let all) = claim { parts = all } else if case .all(let all) = claim { parts = all }
        guard parts.count > 1, parts.allSatisfy({ isSolved($0) && $0.chain?.right?.expr.variables.isEmpty == true }), let old = state.claim?.written.chain, old.isEquation, old.exprs.count == 2, state.claim?.truth == nil,
              Set(parts.compactMap { single($0) }).count == parts.count, state.known.filter({ $0.isEquation && !$0.variables.isDisjoint(with: old.variables) }).count < 2 else { return false }
        return parts.allSatisfy { part in
            let values = plainValues(part), sides = old.exprs.map { $0.replacing(values) }
            return !values.isEmpty && sides.variables != old.variables && Compare.values(sides[0], sides[1]) == .equal
        }
    }

    /// `x = 1, y = 7` fits `(x-1)(y-2) = 0`, although the second value has nothing to do with it.
    func isPoint(_ claim: Claim) -> Bool {
        guard case .all(let all) = claim, all.count > 1, let old = state.claim?.written.chain, old.isEquation, old.exprs.count == 2, case let values = plainValues(claim), Set(values.keys) == old.variables, values.count == all.count else { return false }
        return Compare.values(old.exprs[0].replacing(values), old.exprs[1].replacing(values)) == .equal
    }

    /// `x = 3: y = 7`, `\text{for }x = 3, y = 7` or `x = 3, y = 7` below `y = 2x+1`: a point of the graph. The next line may be about another one.
    mutating func pair(_ claim: Claim, _ step: Step) -> Finding? {
        if step.conditions.isEmpty, solvesFactors(claim) { return .correct() }
        var values = step.conditions.map(plainValues).reduce(into: [:]) { $0.merge($1) { $1 } }, new = claim
        let isSaid = !values.isEmpty
        if !isSaid, case .all(let all) = claim, let last = all.last, isSolved(last) {
            for part in all.dropLast() { values.merge(plainValues(part)) { $1 } }
            new = last
        }
        guard !values.isEmpty, !new.variables.isEmpty, state.claim?.truth == nil else { return nil }
        let above = [state.claim?.written.chain, state.formula].lazyCompactMap { $0 }.first { equation in
            equation.isEquation && values.keys.allSatisfy(equation.variables.contains) && equation.variables.subtracting(values.keys) == new.variables && !equation.exprs.contains(where: \.usesCalculus)
        }
        // x+y = 5 and x-y = 1 belong together.
        guard let above, state.known.filter({ $0.isEquation && !$0.variables.isDisjoint(with: above.variables) }).count < 2 else { return nil }
        let before = state
        startOver()
        begin(.chain(above.replacing(values)))
        let finding = judge(new, step)
        // Without a word, x = 3, y = 6 may be any other point.
        guard isSaid || finding.rank == 1 else {
            state = before
            return .silent
        }
        // x = 0: 3y = 12 goes on in the next line.
        if isSolved(new) || finding.rank == 0 { state = before }
        state.formula = above
        return finding
    }
}
