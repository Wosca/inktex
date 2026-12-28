import Foundation

/// The slope at a place that stands on lines of its own: `x = 3`, `y = 9`, `y' = 6` for `y = x^{2}`.
extension Judge {
    /// The formula of a name. It stays the formula of the curve when `y = 9` only gives a value at one place.
    func curveValue(_ name: String) -> Expr? {
        if let f = state.scope.functions[name] { return f.parameters.count == 1 ? state.scope.resolve(f.body) : nil }
        let value = state.scope.values[name]
        return value?.variables.isEmpty == false ? value : state.slopes.curves[name] ?? value
    }

    /// Keeps the formula of y when `y = 9` or the formula of another curve comes after it.
    mutating func noteCurve(_ name: String, _ right: Expr) {
        if !right.variables.isEmpty { state.slopes.timed = nil }
        guard let old = state.scope.values[name], !old.variables.isEmpty, !old.hasMatrix else {
            if !right.variables.isEmpty { state.slopes.curves[name] = nil }
            return
        }
        state.slopes.curves[name] = right.variables.isEmpty ? old : nil
        if !right.variables.isEmpty, old != right { state.slopes.others[name] = (state.slopes.others[name] ?? []).suffix(2) + [old] }
    }

    /// The y in `\int_{0}^{3}y\,dx` is the formula again, also below `y = 9` for one place.
    func withCurves(_ claim: Claim) -> Claim {
        guard !state.slopes.curves.isEmpty, claim.exprs.contains(where: \.hasIntegral) else { return claim }
        return claim.map { side in
            side.map { node in
                guard case .integral(let body, let x, let from, let to) = node else { return node }
                let isPlace = [state.given, state.found, state.slopes.values].contains { $0[x] != nil }
                let curves = state.slopes.curves.filter { y, curve in
                    guard y != x, curve.depends(on: x), body.depends(on: y), let value = state.scope.values[y] else { return false }
                    return value.isZero || isPlace && value.variables.isEmpty
                }
                return curves.isEmpty ? node : .integral(body.replacing(curves), by: x, from: from, to: to)
            }
        }
    }

    /// `m = 2a = \frac{a^{2}+3}{a-1}`: two ways to say how steep the tangent is, and an equation for a.
    mutating func twoSlopes(_ chain: Chain) -> Finding? {
        guard chain.sides.count == 3, chain.relations.allSatisfy({ $0 == .equal }), let name = chain.left?.expr.name, ["m", "k", "m_{t}", "m_{T}"].contains(name), let a = chain.sides[1]?.expr, let b = chain.right?.expr, a.variables.count == 1, a.variables == b.variables else { return nil }
        // m = f'(x) = 2x only says what the derivative is.
        if let slope = slope(a), slope.point.isEmpty { return nil }
        guard case .different(let found) = identity.compare(a, b), found?.isExplained != true else { return nil }
        condition(Chain([chain.sides[1], chain.sides[2]], [.equal]))
        return .silent
    }

    /// Whether the page has a curve for y, so that `y' = 6` says how steep it is and is no differential equation.
    func isCurve(_ y: String, by x: String) -> Bool {
        guard let body = state.slopes.curves[y] else { return state.slopes.source?.variables.isSuperset(of: [x, y]) == true && state.slopes.rates != nil }
        return body.depends(on: x) || curveValue(x).map { !$0.variables.isDisjoint(with: body.variables) } ?? false
    }

    /// Notes the point `(3, 9)`, `P(3|9)` or `P(3, 9)`, and `x = 3`.
    mutating func notePlace(_ claim: Claim) {
        for chain in claim.chains where chain.isEquation {
            guard let name = chain.solvedName, let value = chain.right?.expr, value.variables.isEmpty else { continue }
            state.slopes.values[name] = value
            if ["x", "y"].contains(name) { state.slopes.place = nil }
        }
        if case .all(let all) = claim, all.count == 2, let point = all[0].point { state.slopes.place = point } else { state.slopes.place = claim.point ?? state.slopes.place }
        // (3,9), y' = 6
        if case .all(let all) = claim, all.count == 2, let point = all[0].point, let chain = claim.chains.first(where: { $0.sides.count == 2 && $0.isEquation }), let left = chain.left?.expr, let slope = chain.right?.expr, slope.rational != nil, let rate = rate(left), rate.order == 1, curveValue(rate.y)?.variables == [rate.x] {
            state.slopes.touches = state.slopes.touches.filter { $0.name != rate.y || $0.x != point[0] }.suffix(5) + [Touch(name: rate.y, x: point[0], value: point[1], slope: slope, line: line)]
        }
    }

    /// `y' = 6`, `\frac{dy}{dx} = 6`, `m = 6`, `y' = 2x = 2\cdot 3 = 6` or `y'' = 2` if that is so at the place on the page. `nil` if it is not, because it may ask for another place.
    mutating func slopeHere(_ chain: Chain) -> Finding? {
        guard chain.relations.allSatisfy({ $0 == .equal || $0 == .approximately }), let left = chain.left?.expr, let side = chain.right, case let m = side.expr, m.variables.isEmpty, !m.hasMatrix, !m.hasPlusMinus, let rate = rate(left) else { return nil }
        // f'(x) = 0 and f'(x) = 2x = 0 ask for the place, also below S(0|-4).
        let isOpen = m.isZero && chain.exprs.dropLast().allSatisfy { !$0.variables.isEmpty }
        if case .apply(let name, _, _) = left, isOpen, name != "y" { return nil }
        var (y, x, path) = (rate.y, rate.x, Array(repeating: rate.x, count: rate.order))
        // s' = 20 for s = 5t^{2}
        if case .apply = left, x == "x", state.scope.values[x] == nil, state.scope.functions[x] == nil, let names = curveValue(y)?.variables, names.count == 1 { (x, path) = (names.first!, path.map { _ in names.first! }) }
        let body = curveValue(y).flatMap { $0.variables == [x] ? $0 : nil }
        guard body != nil || state.slopes.source != nil else { return nil }
        for (a, b) in places(x, y, chain) where budget.check() && (!isOpen || a == known(x)) {
            if let body {
                let value = body.replacing(x, with: a), right = path.reduce(body) { $0.differentiated(by: $1) }.replacing(x, with: a), own = state.slopes.last(y, path, of: body)
                let isRight = Compare.values(right, m).isEqual
                guard !value.isUndefined, isRight || own?.fault != nil && Compare.values(own!.written.replacing(x, with: a), m).isEqual else { continue }
                if path.count == 1 { state.slopes.touches = state.slopes.touches.filter { $0.name != y || $0.x != a }.suffix(5) + [Touch(name: y, x: a, value: b ?? tidy(value), slope: m, line: line)] }
                state.expression = Strand(written: m, truth: isRight ? nil : right, fault: isRight ? nil : own?.fault, line: line)
                return .correct(follows: isRight ? nil : own?.fault)
            }
            guard let b, path.count == 1 else { continue }
            let before = state
            if let result = slopeAtPoint(Chain([Side(.apply(y, primes: 1, [a, b])), side], [.equal])), result.isAccepted { return result }
            state = before
        }
        return nil
    }

    /// Whether a derivative was worked out with other numbers than those on the page.
    func isElsewhere(_ chain: Chain) -> Bool {
        guard let left = chain.left?.expr, rate(left) != nil else { return false }
        return zip(chain.exprs.dropFirst(), chain.exprs.dropFirst(2)).contains { a, b in
            guard b.variables.isEmpty, !b.isZero, !a.variables.isEmpty, a.variables.count < 5 else { return false }
            let values = Dictionary(uniqueKeysWithValues: a.variables.compactMap { name in known(name).map { (name, $0) } })
            return values.count == a.variables.count && !Compare.values(a.replacing(values), b).isEqual
        }
    }

    /// Which letter depends on which, and how often it was differentiated: `y'`, `\frac{dy}{dx}`, or `m` for the curve called y.
    func rate(_ e: Expr) -> (y: String, x: String, order: Int)? {
        switch e {
        case .apply(let y, let order, let all) where order > 0 && order < 5: return all.count == 1 ? all[0].name.map { (y, $0, order) } : nil
        case .derivative(.variable(let y), let x, let order): return order < 5 ? (y, x, order) : nil
        case .variable(let name):
            guard ["m", "k", "m_{t}", "m_{T}"].contains(name), state.scope.functions.count < 2 else { return nil }
            return state.scope.functions.first.map { ($0.key, $0.value.parameter, 1) } ?? ("y", "x", 1)
        default: return nil
        }
    }

    /// The places that the line may be about: `x = 3, y = 9` above, the last point, and `3` in `2x = 2\cdot 3`.
    private func places(_ x: String, _ y: String, _ chain: Chain) -> [(Expr, Expr?)] {
        var result: [(Expr, Expr?)] = known(x).map { [($0, known(y))] } ?? []
        if let place = state.slopes.place { result.append((place[0], place[1])) }
        for (old, new) in zip(chain.exprs, chain.exprs.dropFirst()) where old.name == nil {
            if let values = old.values(in: new), let a = values[x] { result.append((a, values[y])) }
        }
        return result
    }

    /// `6x^{2}-4` for `6x^{2}+c` once `c = -4` is found. The letters that the new line still has stay.
    func filled(_ e: Expr, keeping letters: Set<String>) -> Expr {
        let open = e.variables.subtracting(letters)
        return open.isEmpty ? e : e.replacing(Dictionary(uniqueKeysWithValues: open.compactMap { name in known(name).map { (name, $0) } }))
    }

    /// `f'(x) = 3x+4` for `f'(x) = 2ax+4` and `a = 3`. `nil` if nothing was put in.
    func putInAgain(_ old: Expr, _ filled: Expr, _ line: Chain) -> Mistake? {
        let values = old.variables.subtracting(filled.variables).sorted().compactMap { name in known(name).map { "\(name)=\($0.latex)" } }
        return values.isEmpty ? nil : Mistake(.substitution, "Put $\(values.joined(separator: ",\\ "))$ into $\(line.latex)$ again.", weight: 5)
    }

    /// `3` for `x = 3` or `x_{0} = 3` above
    func known(_ name: String) -> Expr? {
        for name in [name, name + "_{0}", name + "_{1}"] {
            let written = state.known.last { $0.solvedName == name && $0.right?.expr.variables.isEmpty == true }?.right?.expr
            if let value = state.found[name] ?? state.given[name] ?? state.slopes.facts[name]?.value ?? written ?? state.slopes.values[name], !value.hasPlusMinus, !value.hasMatrix { return value }
        }
        return nil
    }
}

extension Claim {
    /// The coordinates of a point: `(3, 9)`, `P = (3, 9)`, `P(3|9)`.
    var point: [Expr]? {
        guard let chain, chain.sides.count == 1 || chain.left?.expr.name?.first?.isUppercase == true, let e = chain.right?.expr ?? chain.left?.expr else { return nil }
        var numbers: [Expr] = []
        if case .matrix(let rows) = e, rows.allSatisfy({ $0.count == 1 }) { numbers = rows.map { $0[0] } }
        if case .apply(let name, 0, let all) = e, name.first?.isUppercase == true, chain.sides.count == 1 { numbers = all }
        return numbers.count == 2 && numbers.allSatisfy(\.variables.isEmpty) ? numbers : nil
    }
}

extension Expr {
    /// The numbers put in for the letters: 3 for x in `2\cdot 3`, if this is `2x`. `nil` if the two are built differently.
    /// - Parameter open: Letters that may stay as they are: `y'` in `2\cdot 3+2\cdot 4y' = 0`.
    func values(in other: Expr, open: Set<String> = []) -> [String: Expr]? {
        guard !variables.isEmpty, other.variables.isSubset(of: open) else { return nil }
        var values: [String: Expr] = [:]
        func fits(_ a: Expr, _ b: Expr) -> Bool {
            if let name = a.name { return open.contains(name) && b.name == name || b.variables.isEmpty && (values.updateValue(b, forKey: name) ?? b) == b }
            let (p, q) = (a.children, b.children)
            return a.variables.isEmpty || p.count == q.count && zip(p, q).allSatisfy(fits)
        }
        return fits(self, other) && Compare.values(replacing(values), other).isEqual ? values : nil
    }
}
