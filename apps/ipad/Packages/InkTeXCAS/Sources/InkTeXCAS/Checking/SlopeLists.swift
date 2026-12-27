import Foundation

/// Several derivatives on one line: `u^{\prime} = 2x,\ v^{\prime} = \cos x` and `f^{\prime}(x) = 3x^{2},\ f^{\prime\prime}(x) = 6x`.
extension Judge {
    /// Judges one part after the other. `nil` if none of them can be judged on its own, as with the conditions `f(2) = 0,\ f^{\prime}(2) = 3`.
    mutating func derivatives(_ claim: Claim, _ step: Step) -> Finding? {
        guard case .all(let all) = claim, case let chains = all.compactMap(\.chain), chains.count == all.count, chains.count < 9, !state.hasMatrixLetters else { return nil }
        guard chains.allSatisfy({ $0.left != nil && $0.sides.count > 1 && $0.modulus == nil }), chains.contains(where: { isRate($0.left!.expr) && $0.relations[0] == .equal }) else { return nil }
        // u = 3x+1, u' = 3 beside an integral
        if state.integration.origin != nil, let note = sideNote(claim, step) { return note }
        let before = state
        // x = 3: y = 9, y' = 6
        for values in step.conditions.map(plainValues) { state.given.merge(values) { $1 } }
        // x = 3, y' = 6
        var step = step
        if chains.filter({ isRate($0.left!.expr) }).count == 1 { step.conditions += chains.filter { !isRate($0.left!.expr) && $0.sides.count == 2 && $0.solvedName != nil && $0.exprs[1].variables.isEmpty }.map { .chain($0) } }
        var results: [Finding?] = []
        for chain in chains {
            let left = chain.left!.expr
            var result: Finding?
            if isRate(left) { result = limits(chain, step) ?? calculus(chain, step) ?? .silent }
            else if isValue(left) { result = self.chain(chain, step) }
            if result == nil { define(.chain(chain)) }
            results.append(result)
        }
        // x = 3: y = 10, y' = 6 with y = x^{2}
        if let touch = state.slopes.touches.last, touch.line == line, let body = curveValue(touch.name), body.variables.count == 1, let x = body.variables.first, let i = chains.firstIndex(where: { $0.sides.count == 2 && $0.relations[0] == .equal && $0.left?.expr.name == touch.name }), results[i] == nil, let value = chains[i].right?.expr, value.variables.isEmpty {
            var other = self
            let old = body.replacing(x, with: touch.x), finding = other.rewrite(Strand(written: old, line: line), value, isCertain: true)
            if case .wrong(let mistake, _, _) = finding { results[i] = .wrong(mistake, correction: "\(touch.name)=\(tidy(old).latex)") } else if !finding.isAccepted, Compare.values(old, value) == .different { results[i] = .silent }
        }
        let judged = results.compactMap { $0 }
        guard judged.contains(where: { $0 != .silent }) else {
            let facts = state.slopes.facts
            state = before
            state.slopes.facts = facts
            return nil
        }
        (state.usedAt, isCalculus) = (line, true)
        let worst = judged.reduce(.silent, Finding.worse)
        // r = 5, \frac{dr}{dt} = 2, \frac{dA}{dt} = 20\pi: the second is given, the last follows.
        let given = zip(chains, results).filter { chain, result in result == .silent && chain.sides.count == 2 && state.slopes.facts.values.contains { $0.line == line && $0.value == chain.right?.expr } }.count
        if case .correct = worst, judged.last == .silent || judged.filter({ $0 == .silent }).count > given { return .silent }
        guard case .wrong(let mistake, _, let follows) = worst else { return worst }
        let parts = zip(chains, results).map { chain, result -> String in
            guard case .wrong(_, let right?, _)? = result else { return chain.latex }
            return right.contains("=") ? right : chain.left!.latex + "=" + right
        }
        return .wrong(mistake, correction: parts.joined(separator: ",\\ "), follows: follows)
    }

    private func isRate(_ e: Expr) -> Bool {
        switch e {
        case .apply(let name, 0, [.variable("t")]): return ["v", "a"].contains(name) && state.scope.functions[name] == nil
        case .apply(_, let order, _): return order > 0
        case .derivative, .evaluated: return true
        default: return e.name != nil && slope(e) != nil
        }
    }

    /// `f(3)` for a function of the page
    private func isValue(_ e: Expr) -> Bool {
        guard case .apply(let name, 0, let all) = e, state.scope.functions[name] != nil else { return false }
        return all.allSatisfy { $0.variables.isEmpty }
    }
}
