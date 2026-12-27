import Foundation

/// Values that came out on the way and are tried in the equation at the start: `x_{1}:\ \sqrt{4} = 2`, `\text{LHS} = 3, \text{RHS} = -3`, `t_{2} = -2 < 0`.
extension Judge {
    /// `x_{2}:\ \sqrt{1} \neq -1` tries the value that the page gives to the name.
    func withTested(_ step: Step) -> Step {
        guard let name = step.tested, let value = state.trail.values[name], let end = name.range(of: "_{") else { return step }
        var step = step
        step.conditions.append(.chain(Chain(.variable(String(name[..<end.lowerBound])), .equal, value)))
        return step
    }

    /// `t = -2` for `t = -2 < 0`, which only says why it is left out
    func withoutSign(_ claim: Claim) -> Claim {
        guard let chain = claim.chain, chain.sides.count == 3, chain.exprs.count == 3, chain.modulus == nil, chain.relations == [.equal, .less], chain.exprs[0].name != nil, chain.exprs[2].isZero, chain.exprs[1].variables.isEmpty, number(chain.exprs[1]) < 0 else { return claim }
        return .chain(Chain([chain.sides[0], chain.sides[1]], [.equal]))
    }

    /// `\text{LHS} = \sqrt{9} = 3` and `\text{RHS} = 2-5 = -3`: a value is put into both sides. That they differ throws it out.
    mutating func sideValues(_ claim: Claim) -> Finding? {
        let names = [Verdicts.leftSide, Verdicts.rightSide], chains = claim.chains
        func side(_ chain: Chain) -> String? { chain.left?.expr.name.flatMap { names.contains($0) ? $0 : nil } }
        guard chains.contains(where: { side($0) != nil }) else { return nil }
        let x = state.claim.flatMap { single($0.written) }, problem = x.flatMap(problem)?.chain.flatMap { $0.isEquation ? $0 : nil }
        guard problem != nil || chains.allSatisfy({ $0.sides.count > 2 || side($0) == nil }) else { return nil }
        var result = Finding.silent
        for chain in chains {
            // \text{LHS} \neq \text{RHS}
            if chain.exprs.count == 2, side(chain) != nil, chain.exprs[1].name.map(names.contains) == true { continue }
            // \text{LHS: }2+3 = 5, \text{RHS: }10:2 = 5 has lost its first label.
            let name = side(chain) ?? names[0], values = side(chain) == nil ? chain : Chain(Array(chain.sides.dropFirst()), Array(chain.relations.dropFirst()))
            guard values.exprs.allSatisfy(\.variables.isEmpty), let last = values.exprs.last, number(last).isFinite else { return nil }
            if values.sides.count > 1 {
                var judge = Judge(Derivation(), line: line, budget: budget)
                result = .worse(result, judge.judge(.chain(values), Step(claim: claim)))
            }
            state.trail.sides[name] = number(last)
        }
        if let a = state.trail.sides[names[0]], let b = state.trail.sides[names[1]], result.isAccepted {
            state.trail.sides = [:]
            if let x, let problem, abs(a - b) > 1e-9 * max(1, abs(a)) { throwOut(between: a, b, x, problem) }
        }
        return result
    }

    /// Whether a line with a solution also says that a wrong one further up, on a line of its own, is none: `L = \{9\}` or `x = 9` once more, but not `x_{2} = 9` below `x_{1} = 2`.
    func leavesOut(_ new: Claim, _ x: String) -> Bool {
        guard case .values(_, let values) = target(new).asValues, values.count == 1, !new.isSet, let value = values.first, !value.hasPlusMinus else { return true }
        return state.trail.claims.dropLast().contains { old in
            guard isSolved(old.written), single(old.written) == x, case .values(_, let known) = target(old.written).asValues, known.count == 1, let one = known.first, !one.hasPlusMinus else { return false }
            return Compare.values(one, value).isEqual
        }
    }
}
