import Foundation

/// Position, velocity and acceleration: `v(t)` is the derivative of `s(t)`, and `a(t)` the one of `v(t)`.
extension Judge {
    private static let places = ["s", "x", "h", "y", "d"]

    /// `v(t) = 3t^{2}-12t+9` after `s(t) = t^{3}-6t^{2}+9t`. Only a known slip shows that it is wrong, for v may also be given.
    mutating func motion(_ left: Expr, _ chain: Chain, _ step: Step) -> Finding? {
        let isFunction: Bool, name: String
        switch left {
        case .apply(let f, 0, [.variable("t")]): (name, isFunction) = (f, true)
        case .variable(let f): (name, isFunction) = (f, false)
        default: return nil
        }
        guard name == "v" || name == "a", let raw = chain.sides[1]?.expr, chain.relations[0] == .equal, state.scope.functions[name] == nil, state.scope.values[name] == nil, let (place, order) = source(of: name) else { return nil }
        let new = state.scope.resolve(raw), explains = DerivativeDiagnosis(algebra: algebra, budget: budget)
        // v = \frac{s}{t} is the average.
        guard !new.hasOpenPart, !new.hasMatrix, !raw.depends(on: name), Self.places.allSatisfy({ !raw.depends(on: $0) }), new.variables.isSubset(of: place.variables) else { return nil }
        let lower = order == 2 ? explains.result(place, by: ["t"]) : place, right = explains.result(lower, by: ["t"])
        guard !right.isUndefined else { return nil }
        var result: Finding
        if identity.compare(right, new, explains: false).isEqual {
            guard !right.variables.isEmpty || isFunction else { return nil }
            result = .correct()
        } else {
            guard isFunction, new.variables.contains("t") || right.variables.isEmpty, let mistake = new == lower ? explains.explain(lower, "t", new).mistake : explains.slip(lower, "t", new), mistake.weight >= 3 || new == lower else { return nil }
            result = .wrong(mistake, correction: right.latex)
        }
        let own = formula(chain, raw), body = own.usesCalculus ? right : state.scope.resolve(own)
        if isFunction { state.scope.functions[name] = .init(parameters: ["t"], body: body) } else {
            state.scope.values[name] = body
            state.known.append(Chain(left, .equal, body))
        }
        if body != right, !identity.compare(right, body, explains: false).isEqual { state.versions.append(TwoVersions(name: name, truth: .init(parameters: isFunction ? ["t"] : [], body: right), line: line, own: isFunction ? nil : body)) }
        state.expression = Strand(written: new, truth: result.isAccepted ? nil : right, fault: result.isAccepted ? nil : line, line: line)
        if chain.sides.count > 2 {
            let rest = links(chain, from: 1, step, of: Slope(name: name, path: ["t"], body: lower))
            // v = s'(t) only says what v is; what counts is behind it.
            result = raw.usesCalculus && result == .correct() ? rest : .worse(result, rest)
        }
        return result
    }

    /// `h(t) = -9.8t^{2}+20t+2` after `v(t) = -9.8t+20`. Only a clear slip shows that it is wrong, for the position may also be given.
    mutating func position(_ chain: Chain) -> Finding? {
        guard case .apply(let name, 0, [.variable("t")]) = chain.exprs[0], let source = name == "v" ? "a" : ["s", "x", "h", "y"].contains(name) ? "v" : nil, chain.exprs.count == 2, case let new = chain.exprs[1], new.depends(on: "t"), !new.usesCalculus, !new.hasOpenPart,
              state.scope.functions[name] == nil, state.scope.values[name] == nil, let formula = state.scope.functions[source].flatMap({ $0.parameters == ["t"] ? $0.body : nil }) ?? state.scope.values[source], case let body = state.scope.resolve(formula), !body.usesCalculus, !body.hasOpenPart, !body.hasMatrix else { return nil }
        let clear: Set<MistakeKind> = [.integralPowerRule, .integralFactor, .integralSign]
        guard case .different(let found?) = identity.compare(.integral(body, by: "t", from: nil, to: nil), new), found.isExplained, found.mistake.weight >= 3, clear.contains(found.mistake.kind) else { return nil }
        state.scope.functions[name] = .init(parameters: ["t"], body: new)
        state.expression = Strand(written: new, truth: found.right, fault: line, line: line)
        return .wrong(found.mistake, correction: found.right.map { chain.left!.latex + "=" + $0.latex })
    }

    /// What has to be differentiated, and how often.
    private func source(of name: String) -> (Expr, Int)? {
        func formula(_ name: String) -> Expr? {
            let body = state.scope.functions[name].flatMap { $0.parameters == ["t"] ? $0.body : nil } ?? state.scope.values[name]
            return body.map(state.scope.resolve).flatMap { $0.depends(on: "t") && !$0.hasMatrix && !$0.usesCalculus && !$0.hasOpenPart && !$0.depends(on: "v") ? $0 : nil }
        }
        if name == "a", let v = formula("v") { return (v, 1) }
        return Self.places.lazyCompactMap(formula).first.map { ($0, name == "a" ? 2 : 1) }
    }
}
