import Foundation

/// `\text{when } x = 1, \frac{dy}{dx} = 2+3 = 5`: the line itself says where the derivative is worked out.
extension Judge {
    mutating func slopeAtPlace(_ claim: Claim, _ step: Step) -> Finding? {
        if let finding = ratesTogether(claim, step) { return finding }
        guard state.slopes.timed == nil, !state.hasMatrixLetters, let (chain, step) = atPlace(claim, step), chain.sides.count > 1, chain.modulus == nil else { return nil }
        if let finding = startOfFlow(chain, step) ?? slopeThere(chain, step) { return finding }
        // (3, 4), y' = -\frac{3}{4} below x^{2}+y^{2} = 25
        guard claim.chain == nil, chain.left.flatMap({ rate($0.expr) }) != nil, chain.right?.expr.variables.isEmpty == true else { return nil }
        let before = state
        var there = step
        there.claim = .chain(chain)
        let finding = judge(there)
        guard finding == .silent else { return finding }
        state = before
        return nil
    }

    /// `r = 5, \frac{dr}{dt} = 2: \frac{dA}{dt} = 20\pi` for `A = \pi r^{2}`: the parts are judged as if they stood on lines of their own.
    private mutating func ratesTogether(_ claim: Claim, _ step: Step) -> Finding? {
        guard !step.conditions.isEmpty, state.slopes.source != nil, let own = claim.chain, case let given = step.conditions.flatMap(\.chains), given.count < 7 else { return nil }
        func isRate(_ chain: Chain) -> Bool { chain.left.flatMap { rate($0.expr) } != nil }
        guard isRate(own), given.contains(where: isRate), (given + [own]).allSatisfy({ $0.sides.count > 1 && $0.relations.allSatisfy(\.claimsEquality) && $0.right?.expr.variables.isEmpty == true }) else { return nil }
        let before = state
        for chain in given { _ = judge(Step(claim: .chain(chain))) }
        let finding = judge(Step(claim: claim))
        guard finding == .silent else { return finding }
        state = before
        return nil
    }

    /// Takes `x = 1` and `(1, 2)` next to a formula as conditions. `nil` if there are none.
    private func atPlace(_ claim: Claim, _ step: Step) -> (Chain, Step)? {
        if let chain = claim.chain { return step.conditions.isEmpty && state.claim?.line != line ? nil : (chain, step) }
        guard case .all(let all) = claim, all.count < 4 else { return nil }
        func isPlace(_ claim: Claim) -> Bool { claim.point != nil || claim.chain.map { $0.isEquation && $0.sides.count == 2 && $0.solvedName != nil && $0.right?.expr.variables.isEmpty == true } == true }
        // x = 1, y = 5: the one with a formula on the page is the value.
        func isValue(_ claim: Claim) -> Bool { claim.chain?.solvedName.flatMap(curveValue).map { !$0.variables.isEmpty } == true }
        guard let i = all.lastIndex(where: { !isPlace($0) }) ?? all.lastIndex(where: isValue), let chain = all[i].chain, all.indices.allSatisfy({ $0 == i || isPlace(all[$0]) }) else { return nil }
        var step = step
        step.conditions += all.indices.filter { $0 != i }.map { all[$0] }
        return (chain, step)
    }

    /// `\text{when } x = 1, y' = 5` below `y'' = 6x` is `y'(1) = 5`, a fact about the solution.
    private mutating func startOfFlow(_ chain: Chain, _ step: Step) -> Finding? {
        guard let known = state.flow, known.order > 1, chain.isEquation, chain.sides.count == 2, let left = chain.left?.expr, let m = chain.right?.expr, m.variables.isEmpty, let rate = rate(left), rate.y == known.y, rate.x == known.x, rate.order < known.order, let place = places(step)[rate.x] else { return nil }
        return flow(.chain(Chain(.apply(rate.y, primes: rate.order, [place]), .equal, m)), step) ?? .silent
    }

    /// The values in the conditions of a line, `x = \frac{\pi}{3}` or `(1, 2)`, and `x = 1` in front of an arrow.
    private func places(_ step: Step) -> [String: Expr] {
        var values: [String: Expr] = [:]
        let above = state.claim.flatMap { $0.line == line && $0.fault == nil ? $0.written : nil }
        for claim in [above].compactMap({ $0 }) + step.conditions {
            if case .any = claim { continue }
            if let point = claim.point { (values["x"], values["y"]) = (point[0], point[1]) }
            for chain in claim.chains where chain.isEquation {
                if let name = chain.solvedName, let value = chain.right?.expr, value.variables.isEmpty, !value.hasPlusMinus, !value.hasMatrix { values[name] = value }
            }
        }
        return values
    }

    /// `\text{when } x = 1, y = 2+3 = 5` for `y = 2x+3`. Without a calculation another curve may be meant if the value does not fit.
    func valueAtPlace(_ claim: Claim, _ step: Step) -> Finding? {
        guard let (chain, step) = atPlace(claim, step), chain.modulus == nil, chain.relations.allSatisfy({ $0 == .equal || $0 == .approximately }), let left = chain.left?.expr, let end = chain.right?.expr, end.variables.isEmpty, !end.hasMatrix, !end.hasPlusMinus, end != .noValue, case let values = places(step), values.count == 1, let (x, place) = values.first else { return nil }
        var name = left.name
        if case .apply(let f, 0, [.variable(x)]) = left { name = f }
        guard let name, name != x else { return nil }
        // y = 2x+3 and y = x^{2} on one page: the values of both have a right to stand there.
        let curves = ([curveValue(name), formula(of: name, by: x)].compactMap { $0 } + (state.slopes.others[name] ?? [])).filter { $0.variables == [x] && !$0.usesCalculus && !$0.hasOpenPart }, sides = Array(chain.replacing(x, with: place).sides.dropFirst())
        guard let first = sides.first??.expr, let f = curves.first(where: { Compare.values($0.replacing(x, with: place), first) == .equal }) ?? curves.first else { return nil }
        let value = f.replacing(x, with: place)
        if Compare.values(value, first) == .different {
            guard sides.count > 1 || first.steps > 0, !state.hasGap else { return nil }
            return .wrong(Mistake(.substitution, "Put $\(x)=\(place.latex)$ into \(f.inline) again.", weight: 5), correction: (value.hasDecimals ? value.neat : tidy(value)).latex)
        }
        var other = self
        other.state.expression = Strand(written: value, line: line)
        return other.chain(Chain([nil] + sides, chain.relations), step)
    }

    /// `x = 3: y' = 8` for `y = x^{2}` or below `y' = 2x`
    mutating func slopeThere(_ chain: Chain, _ step: Step) -> Finding? {
        guard state.slopes.timed == nil, chain.relations.first == .equal, chain.relations.allSatisfy({ $0 == .equal || $0 == .approximately || $0.isInequality }), let left = chain.left?.expr, let m = chain.right?.expr, m.variables.isEmpty, !m.hasMatrix, !m.hasPlusMinus, let rate = rate(left) else { return nil }
        let values = places(step)
        guard let place = values[rate.x] else { return nil }
        let before = state, path = Array(repeating: rate.x, count: rate.order)
        var found = Slope(name: rate.y, path: path, point: [rate.x: place])
        if curveValue(rate.y)?.variables == [rate.x] {
            guard let slope = slope(rate.y, rate.order, place), slope.point[rate.x] == place else { return nil }
            found = slope
        } else {
            // Only the derivative stands on the page, and it may depend on y as well.
            guard let own = ownRate(rate.y, path), case let others = values.filter({ $0.key != rate.x }), case let filled = own.written.replacing(others), filled.variables.isSubset(of: [rate.x]) else { return nil }
            state.slopes.add(.init(name: rate.y, path: path, body: nil, value: Strand(written: filled, truth: own.truth?.replacing(others), fault: own.fault, line: own.line)))
        }
        let there = Chain([Side(.apply(rate.y, primes: rate.order, [place]))] + chain.replacing(rate.x, with: place).sides.dropFirst(), chain.relations)
        // Below f(x) = x^{2} for x > 0 there may be no slope at 0.
        let result = m == .noValue && !state.limits.isEmpty ? .silent : judge(found, there, step)
        state.slopes = before.slopes
        guard let result, result != .silent else {
            state = before
            return result
        }
        if rate.order == 1, m != .noValue, chain.relations.allSatisfy(\.claimsEquality) { state.slopes.touches = state.slopes.touches.filter { $0.name != rate.y || $0.x != place }.suffix(5) + [Touch(name: rate.y, x: place, value: values[rate.y], slope: m, line: line)] }
        return result
    }

    /// The derivative as it stands on the page if there is no formula for the function.
    private func ownRate(_ y: String, _ path: [String]) -> Strand<Expr>? {
        if let own = state.slopes.last(y, path, of: nil) { return own }
        guard path.count == 1, let flow = state.flow, flow.y == y, flow.x == path[0], flow.order == 1, let slope = flow.slope else { return nil }
        return Strand(written: slope, truth: flow.truth, fault: flow.fault, line: line)
    }
}
