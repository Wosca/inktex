import Foundation

/// Another choice for the letters of the same equations: the next solution, the next axis. What was worked out for the last one no longer counts.
extension Derivation {
    /// Keeps the way to the values of the last letter before another letter has its turn.
    mutating func leaveTrail(for claim: Claim) {
        guard let last = trail.claims.last?.written.variables, last.count == 1, let x = last.first, claim.variables != last else { return }
        trails[x] = trail
    }
}

extension Chain {
    /// `2x+3y = 6` and `x^{2}+4y^{2} = 16`, but not `xy = 6`: with one letter zero, all that is left is about the other.
    var hasSingleLetters: Bool { exprs.flatMap(\.terms).allSatisfy { $0.variables.count < 2 } }
}

extension Judge {
    /// The equations that say how letters belong together, without values such as `x = 3`.
    private var relations: [Chain] { state.known.filter { $0.isEquation && $0.variables.count > 1 && !$0.exprs.contains(where: \.usesCalculus) } }

    /// Whether letters may still be chosen: one line in the plane, two planes in space.
    private func isOpen(_ relations: [Chain]) -> Bool { !relations.isEmpty && relations.count < relations.flatMap(\.exprs).variables.count }

    mutating func nextCase(_ new: Claim, _ current: Strand<Claim>, _ step: Step) -> Finding? {
        guard let x = single(new), new.chain?.isEquation == true else { return nil }
        return chosenZero(new, current, x) ?? intercept(new, current, step, x) ?? nextSolution(new, current, step, x)
    }

    /// `x = 0` for the other axis, below `2x+3y = 6`, `y = 0` and `x = 3`
    private mutating func chosenZero(_ new: Claim, _ current: Strand<Claim>, _ x: String) -> Finding? {
        let relations = relations
        guard plainValues(new)[x]?.isZero == true, isSolved(current.written), single(current.written).map({ plainValues(current.written)[$0]?.isZero != true }) ?? true, let old = state.found[x] ?? plainValues(current.written)[x], !old.isZero, state.found.contains(where: { $0.key != x && $0.value.isZero }), isOpen(relations), relations.contains(where: { $0.variables.contains(x) }) else { return nil }
        choose([x: .zero], relations)
        state.claim = Strand(written: new, line: line)
        state.trail = Trail(new, line: line)
        return .silent
    }

    /// `3y = 6` for `2x+3y = 6` on the y-axis. It says so itself if it has a name such as `S_{y}`, or if `y` was zero for the other axis.
    private mutating func intercept(_ new: Claim, _ current: Strand<Claim>, _ step: Step, _ y: String) -> Finding? {
        let relations = relations
        guard !step.isDerived, plainValues(new)[y]?.isZero != true, single(current.written) != y || isSolved(current.written), relations.count == 1, isOpen(relations), let relation = relations.first, relation.variables.contains(y), relation.hasSingleLetters, step.name != nil || relation.solvedName == nil || relation.solvedName == y else { return nil }
        let others = relation.variables.subtracting([y]), isKnown = others.allSatisfy { state.given[$0]?.isZero == true }, isOther = state.given[y]?.isZero == true
        // x = 10 follows from 3x+2y-2x-2y = 10 as it is.
        guard !isKnown, step.name != nil || isOther || single(current.written) == nil && state.found.isEmpty, tidy(relation.exprs[0] - relation.exprs[1]).variables.count > 1 else { return nil }
        let zeros = Dictionary(uniqueKeysWithValues: others.map { ($0, Expr.zero) }), put = relation.replacing(zeros), here = Claim.chain(put), fit = fit(here, new), isSaid = step.name != nil || isOther
        let isRight = fit == .same || isSaid && fit == .narrower([])
        guard isRight || isSaid && fit == .different && isSolved(current.written) && isSlip(new, for: put, y) else { return nil }
        choose(zeros, relations)
        state.claim = Strand(written: new, truth: isRight ? nil : here, fault: isRight ? nil : line, line: line)
        state.trail = Trail(here, line: line)
        guard isRight else {
            let sides = put.exprs.map(tidy), chosen = zeros.keys.sorted().map { "\($0)=0" }.joined(separator: ",\\ ")
            return .wrong(Mistake(.substitution, "Put $\(chosen)$ into $\(relation.latex)$ again.", weight: 5), correction: Chain(sides[0], .equal, sides[1]).latex)
        }
        state.trail.note(Strand(written: new, line: line))
        note(solution: new)
        return isSaid ? .correct() : .silent
    }

    /// `3y = 5` for `3y = 6`: one side is right.
    private func isSlip(_ new: Claim, for right: Chain, _ y: String) -> Bool {
        guard let chain = new.chain, chain.exprs.count == 2, chain.solvedName == nil, !chain.exprs.contains(where: \.hasDecimals) else { return false }
        return zip(chain.exprs, right.exprs).contains { new, old in !new.isZero && identity.compare(new, old, explains: false).isEqual }
    }

    /// Starts again from the relations alone.
    private mutating func choose(_ values: [String: Expr], _ relations: [Chain]) {
        state.known = relations + values.sorted { $0.key < $1.key }.map { Chain(.variable($0.key), .equal, $0.value) }
        (state.found, state.given, state.worked, state.trails, state.pending) = (values, values, [], [:], [])
        (state.origin, state.solved, state.ownLine) = (nil, 0, line)
    }

    /// The way to `x`, also where `y` goes the same way because of a link such as `y = x+1`.
    private func trail(of x: String) -> Trail? {
        if let known = state.trails[x] { return known }
        var trail = state.trail
        trail.claims.removeAll { single($0.written) != x }
        return trail.claims.isEmpty ? nil : trail
    }

    /// `x = -4` below `x^{2}+x-12 = 0`, `x = 3` and `y = 4`
    private mutating func nextSolution(_ new: Claim, _ current: Strand<Claim>, _ step: Step, _ x: String) -> Finding? {
        guard isSolved(new), isSolved(current.written), !current.written.variables.contains(x), let trail = trail(of: x), let last = trail.claims.last, isSolved(last.written), let equation = trail.claims.last(where: { !isSolved($0.written) })?.written.chain, equation.isEquation else { return nil }
        let all = solver.solve(equation.exprs[0], equation.exprs[1], for: x)
        guard all.hasMany || all.roots.count > 1, state.found[x].map({ value in !new.chains.contains { $0.exprs.last == value } }) ?? true else { return nil }
        let before = (state, cleared), start = trail.claims.first(where: { isSolved($0.written) })?.line ?? line
        let later = current.written.variables.union(state.trails.filter { $0.key != x && $0.value.claims.last.map { $0.line > start } == true }.keys)
        state.known.removeAll { fact in fact.solvedName.map { later.contains($0) && fact.exprs[1].variables.isEmpty } ?? false }
        state.worked = state.worked.filter { !isSolved($0.claim) || $0.claim.variables.isDisjoint(with: later) }
        for name in later { (state.found[name], state.given[name], state.trails[name]) = (nil, nil, nil) }
        let shownElsewhere = state.trail.elsewhere + state.trail.claims.map(\.written).filter { isSolved($0) && single($0) != x }
        (state.claim, state.trail) = (last, trail)
        state.trail.elsewhere = shownElsewhere
        let result = followWhole(new, step)
        // With every solution on the page, another value belongs to something else.
        let shown = trail.claims.filter { isSolved($0.written) }.flatMap { claim in all.roots.filter { includes(claim.written, x, $0.value) } }
        if result.rank == 0 || result.rank == 3 && Set(shown.map(\.value)).count == all.roots.count { (state, cleared) = before; return nil }
        return result
    }
}
