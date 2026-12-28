import Foundation

/// A point put into a formula in which one more letter is open: `400 = 100e^{2k}` for `P = 100e^{kt}` and `P(2) = 400`.
extension Judge {
    /// `nil` unless the line says that a known point lies on a known curve, or misses that by one slip.
    /// - Parameter isWrong: The line does not follow, but the reason found so far is one for solving an equation.
    mutating func placed(_ claim: Claim, below above: Chain?, isWrong: Bool) -> Finding? {
        guard let chain = claim.chain, chain.isEquation, chain.sides.count == 2, case let names = chain.variables, !names.isEmpty, names.count < 4, chain.solvedName == nil,
              !chain.exprs.contains(where: { $0.usesCalculus || $0.hasUnknownFunction || $0.hasMatrix || $0.hasOpenPart || $0.hasPlusMinus }) else { return nil }
        var slip: (Mistake, Chain)?, nearest = -1
        for (y, x, body) in openCurves where names.isSubset(of: body.variables) && !names.contains(x) {
            for (a, b) in points(x, y) where budget.check() {
                let put = Chain(b, .equal, body.replacing(x, with: a))
                guard names.isSubset(of: put.variables), names.isSubset(of: tidy(put.exprs[1]).variables) else { continue }
                if Solver.isMultiple(put, chain) {
                    state.claim = Strand(written: claim, line: line)
                    return .correct()
                }
                let again = Mistake(.substitution, "Put $\(x)=\(a.latex)$ and $\(y)=\(b.latex)$ into $\(y)=\(body.latex)$ again.", weight: 5)
                let special = misplaced(chain, body, x, a, b, y)
                guard special != nil || isWrong else { continue }
                // 2a+2b+3 = 3 is closest to 4a+2b+3 = 3, the point (2, 3).
                let terms = tidy(put.exprs[1]).terms + [b], closeness = special != nil ? 100 : chain.exprs.flatMap(\.terms).filter { terms.contains($0.neat) }.count
                if closeness > nearest { (slip, nearest) = ((special ?? again, put), closeness) }
            }
        }
        // 4 = 100e^{2k} below 400 = 100e^{2k} is a slip in solving.
        guard let (mistake, right) = slip, mistake.weight > 5 || above.map({ !Solver.isMultiple(right, $0) }) ?? true else { return nil }
        state.claim = Strand(written: claim, truth: .chain(right), fault: line, line: line)
        return .wrong(mistake, correction: right.exprs[0].latex + "=" + tidy(right.exprs[1]).latex)
    }

    /// `200 = 100e^{2k}` or `400 = 100e^{-2k}` for `P(2) = 400`: right but for one of the two numbers
    private func misplaced(_ chain: Chain, _ body: Expr, _ x: String, _ a: Expr, _ b: Expr, _ y: String) -> Mistake? {
        let value = body.replacing(x, with: a)
        // 1 = 2m+b for the point (1, 2)
        if a != b, b.variables.isEmpty, !state.spots.contains(where: { $0.place == [b, a] }), Solver.isMultiple(Chain(a, .equal, body.replacing(x, with: b)), chain) {
            let y = state.scope.functions[y] == nil ? y : "\(y)(\(x))"
            return Mistake(.substitution, "Here $\(x)$ and $\(y)$ have changed places: put in $\(x)=\(a.latex)$ and $\(y)=\(b.latex)$.", weight: 6)
        }
        for (side, other) in zip(chain.exprs, chain.exprs.reversed()) {
            if !side.variables.isEmpty, isSame(side, value) == true, isSame(other, b) == false, other.variables.isSubset(of: b.variables) {
                return Mistake(.substitution, "At $\(x)=\(a.latex)$ the value is \(b.inline), not \(other.inline).", weight: 5)
            }
            // 100 = 50e^{-3k} for 50 = 100e^{-3k}
            if !side.variables.isEmpty, !b.isZero, other.variables.isEmpty, isSame(other, b) == false, isSame(.multiply([side, other]), .multiply([value, b])) == true, isSame(other, value.unsigned.1.factors[0]) == true {
                return Mistake(.substitution, "At $\(x)=\(a.latex)$ the value is \(b.inline), and \(other.inline) is the factor in front. Here they are the wrong way round.", weight: 6)
            }
            guard isSame(other, b) == true, !a.isZero else { continue }
            // 5 = \frac{k}{2} for y = \frac{k}{x^{2}} at x = 2
            for power in powers(of: x, in: body) where isSame(side, body.replacing(part: power, with: .variable(x)).replacing(x, with: a)) == true {
                return Mistake(.substitution, "The exponent is missing: for $\(x)=\(a.latex)$, \(power.inline) is \(tidy(power.replacing(x, with: a)).inline).", weight: 6)
            }
            var places = [a.negated]
            side.visit { if let c = $0.rational, !c.isZero, places.count < 6 { places += [Expr(c), Expr(-c)] } }
            // 400 = 200e^{2k} has another factor in front.
            let isMultiple = !side.variables.isEmpty && algebra.form(.quotient(side, value))?.constant != nil
            if isMultiple || places.contains(where: { isSame(side, body.replacing(x, with: $0)) == true }) {
                return Mistake(.substitution, "Put $\(x)=\(a.latex)$ into $\(y)=\(body.latex)$ again.", weight: 5)
            }
        }
        return nil
    }

    /// `x^{2}` in `ax^{2}+3`
    private func powers(of x: String, in body: Expr) -> [Expr] {
        var found: [Expr] = []
        body.visit { if case .power(.variable(x), let n) = $0, n.int ?? 0 > 1, !found.contains($0) { found.append($0) } }
        return found
    }

    /// Formulas for y with x and at least one more letter: `P = 100e^{kt}`
    private var openCurves: [(y: String, x: String, body: Expr)] {
        let functions = state.scope.functions.filter { $0.value.parameters.count == 1 }.map { ($0.key, $0.value.parameter, state.scope.resolve($0.value.body)) }
        let values = state.scope.values.merging(state.slopes.curves) { $0.variables.isEmpty ? $1 : $0 }.compactMap { y, body -> (String, String, Expr)? in
            guard let x = state.flow?.y == y ? state.flow?.x : ["t", "x"].first(where: body.depends) else { return nil }
            return (y, x, body)
        }
        let curves = (functions + values).filter { $0.2.depends(on: $0.1) && (2...4).contains($0.2.variables.count) && !$0.2.usesCalculus && !$0.2.hasMatrix }
        return curves.flatMap { y, x, body -> [(String, String, Expr)] in
            // y = ax^{2}+3 once b = 3 is found
            let found = Dictionary(uniqueKeysWithValues: body.variables.subtracting([x, y]).compactMap { name in known(name).map { (name, $0) } })
            return found.isEmpty ? [(y, x, body)] : [(y, x, body.replacing(found)), (y, x, body)]
        }
    }

    /// `P(2) = 400`, `t = 2, P = 400`, or `(2, 400)`
    private func points(_ x: String, _ y: String) -> [(Expr, Expr)] {
        var result = ((state.flow?.starts ?? []) + state.starts).filter { $0.name == y && $0.order == 0 }.map { ($0.x, $0.y) }
        if let a = state.slopes.values[x], let b = state.slopes.values[y] { result.append((a, b)) }
        if let a = known(x), let b = known(y), !result.contains(where: { $0 == a && $1 == b }) { result.append((a, b)) }
        if x == "x", ["y", "f"].contains(y) {
            for place in [state.slopes.place].compactMap({ $0 }) + state.spots.reversed().map(\.place) where place.count == 2 && !result.contains(where: { $0 == place[0] && $1 == place[1] }) { result.append((place[0], place[1])) }
        }
        return result
    }
}

extension Finding {
    /// A step in solving an equation went wrong.
    var isAboutSolving: Bool { if case .wrong(let mistake, _, _) = self { return [.oneSided, .partOfSideDivided, .wrongInverse, .fractionScaling].contains(mistake.kind) } else { return false } }
}
