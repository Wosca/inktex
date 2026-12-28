import Foundation

/// Differential equations for a new function: `y = C(x)e^{-2x}` when the constant is varied, and `u = \frac{y}{x}` when that makes the equation simpler.
extension Flow {
    /// `y = C(x)e^{-2x}`
    struct Varied: Equatable {
        var name: String
        /// `e^{-2x}`
        var factor: Expr
    }
}

extension Judge {
    /// `y = C(x)e^{-2x}`, `C'(x)e^{-2x} = 6`, `C(x) = 3e^{2x}+K` for `y'+2y = 6`
    mutating func varied(_ chain: Chain) -> Finding? {
        guard let flow = state.flow, flow.order == 1, chain.exprs.contains(where: \.hasUnknownFunction) || flow.varied != nil else { return nil }
        let (x, y) = (flow.x, flow.y), left = chain.exprs[0], right = chain.exprs[1], isPart = left.name.map { isParticular($0, y) } ?? false, isY = isPart || left == .variable(y) || left == .apply(y, primes: 0, [.variable(x)])
        if isY {
            var names = Set<String>()
            right.visit { if case .apply(let name, 0, [.variable(x)]) = $0 { names.insert(name) } }
            guard names.count == 1, let name = names.first, name != y, let linear = linear(flow), !linear.right.isZero else { return nil }
            let whole = Expr.apply(name, primes: 0, [.variable(x)]), factor = right.replacing(part: whole, with: .one)
            guard !factor.hasUnknownFunction, isSame(right, .multiply([whole, factor])) == true, isSame(factor.differentiated(by: x), .multiply([.negative(.divide(linear.factors[0], linear.factors[1])), factor])) == true else { return nil }
            state.flow!.varied = .init(name: name, factor: factor)
            return .correct()
        }
        guard let varied = flow.varied, let linear = linear(flow), case let c = Expr.variable(varied.name), !chain.exprs.contains(where: { $0.depends(on: y) && $0 != left }) else { return nil }
        let rate = Expr.divide(linear.right, .multiply([linear.factors[1], varied.factor]))
        func plain(_ e: Expr) -> Expr { e.replacing(part: .apply(varied.name, primes: 1, [.variable(x)]), with: Self.prime).replacing(part: .apply(varied.name, primes: 0, [.variable(x)]), with: c) }
        let (l, r) = (plain(left), plain(right))
        // y' = C'(x)e^{-2x}-2C(x)e^{-2x}
        if left == .apply(y, primes: 1, [.variable(x)]) {
            let own = Expr.multiply([Self.prime, varied.factor]) + .multiply([c, varied.factor.differentiated(by: x)])
            guard !r.hasUnknownFunction, let isRight = isSame(own, r) else { return nil }
            return isRight ? .correct() : .wrong(Mistake(.productRule, "\(Expr.variable(varied.name).inline) is a function of $\(x)$ here, so use the product rule.", weight: 5))
        }
        guard !l.hasUnknownFunction, !r.hasUnknownFunction, !(l - r).depends(on: y) else { return nil }
        if (l - r).depends(on: Self.prime.name!) {
            guard !(l - r).usesCalculus, let isRight = isSame((l - r).replacing(part: Self.prime, with: rate), .zero) else { return nil }
            if isRight { return .correct() }
            guard !(l - r).depends(on: varied.name) else { return nil }
            let factor = Expr.multiply([linear.factors[1], varied.factor]).neat, shown = factor.isOne ? "" : "\\cdot " + (factor.terms.count > 1 ? "(\(factor.latex))" : factor.latex)
            return .wrong(Mistake(.differentialEquation, "Put this \(Expr.variable(y).inline) into the equation: only the term with the derivative is left, $\(varied.name)'(\(x))\(shown)=\(linear.right.latex)$.", weight: 5), correction: "\(varied.name)'(\(x))=\(tidy(rate).latex)")
        }
        guard l == c, r.depends(on: x) else { return nil }
        switch identity.compare(.integral(tidy(rate), by: x, from: nil, to: nil), r) {
        case .equal, .missingConstant: return .correct()
        case .different(let found?): return .wrong(found.mistake, correction: found.right.map { left.latex + "=" + $0.latex })
        default: return nil
        }
    }

    /// `v(t) = 3t^{2}+2` from `a(t) = 6t`: the equation behind it is `v' = a`.
    mutating func accumulate(_ chain: Chain) {
        let (left, right) = (chain.exprs[0], chain.exprs[1]), t = Expr.variable("t"), name: String
        switch left {
        case .variable(let own), .apply(let own, 0, [t]): name = own
        default: return
        }
        guard let source = name == "v" ? "a" : ["s", "x", "h", "y"].contains(name) ? "v" : nil, state.flow.map({ $0.y != name && ($0.isAdopted || $0.isSolved || $0.isMotion) }) ?? true, state.scope.functions[name] == nil, state.scope.values[name] == nil,
              right.depends(on: "t"), !right.usesCalculus, !right.hasOpenPart, let formula = state.scope.functions[source].flatMap({ $0.parameters == ["t"] ? $0.body : nil }) ?? state.scope.values[source] else { return }
        let body = state.scope.resolve(formula)
        guard !body.usesCalculus, !body.hasOpenPart, !body.hasMatrix, body.variables.isDisjoint(with: ["s", "x", "h", "y", "v"]) else { return }
        guard state.starts.contains(where: { $0.name == name }) || isSame(right.differentiated(by: "t"), body) == true else { return }
        state.flow = Flow(x: "t", y: name, equation: Chain(.apply(name, primes: 1, [t]), .equal, body), slope: body, parameters: body.variables.subtracting(["t"]), isMotion: true)
        takeStarts()
    }

    /// `xu' = 1` for `y' = \frac{x+y}{x}` with `u = \frac{y}{x}`: the same equation for the new function.
    mutating func changed(_ slope: Expr, _ chain: Chain, _ x: String, _ u: String) -> Finding? {
        guard let flow = state.flow, flow.x == x, flow.y != u, flow.order == 1, let old = flow.slope, !old.depends(on: u), !old.usesCalculus, !chain.variables.contains(flow.y) else { return nil }
        // In e = x-\hat{x} and y = h(x), more than x changes with the time.
        let known = [state.scope.values[flow.y], state.scope.values[u]].compactMap { $0 }
        guard !known.contains(where: { $0.hasUnknownFunction || $0.variables.contains { $0 != flow.y && $0.hasSuffix("{\(flow.y)}") } }) else { return nil }
        // \Phi_{B} = BA\cos\theta = BA: the last side holds here.
        if state.known.contains(where: { $0.exprs.count > 2 && [flow.y, u].contains($0.exprs[0].name) || known.contains($0.exprs[0]) }) { return nil }
        let expected: Expr, isRight: Bool?, relation: String
        let (rateU, rateY) = (Expr.apply(u, primes: 1, [.variable(x)]), Expr.apply(flow.y, primes: 1, [.variable(x)]))
        if let value = state.scope.values[flow.y], value.depends(on: u), !value.depends(on: flow.y) {
            // y = ux
            expected = .divide(old.replacing(flow.y, with: value) - value.differentiated(by: x), value.differentiated(by: u))
            isRight = isSame(expected, slope)
            relation = "$\(flow.y)=\(value.latex)$: this gives $\(flow.y)'=\((value.differentiated(by: x) + .multiply([value.differentiated(by: u), rateU])).latex)$"
        } else if let value = state.scope.values[u], value.depends(on: flow.y), !value.depends(on: u) {
            // u = \frac{y}{x}
            expected = value.differentiated(by: x) + .multiply([value.differentiated(by: flow.y), old])
            isRight = isSame(expected, slope.replacing(u, with: value))
            // y = \sin u and \frac{du}{dx} = 2x: y' = 2x\cos x^{2} was worked out with u, which is not a new function.
            if isRight != true, slope.variables.isDisjoint(with: [u, flow.y]), tidy(expected).depends(on: flow.y) { return nil }
            // y = ux is easier to differentiate.
            let isRatio = isSame(value, .quotient(.variable(flow.y), .variable(x))) == true
            relation = isRatio ? "$\(flow.y)=\(u)\(x)$: this gives $\(flow.y)'=\(u)'\(x)+\(u)$" : "$\(u)=\(value.latex)$: this gives $\(u)'=\((value.differentiated(by: x) + .multiply([value.differentiated(by: flow.y), rateY])).latex)$"
        } else { return nil }
        guard let isRight, !expected.isUndefined, isRight || !slope.variables.isEmpty else { return nil }
        var new = Flow(x: x, y: u, equation: chain, slope: slope, parameters: flow.parameters)
        new.above = [flow]
        state.flow = new
        if isRight { return .correct(follows: flow.fault) }
        state.flow!.fault = line
        state.flow!.truth = expected.depends(on: flow.y) ? nil : tidy(expected)
        return .wrong(Mistake(.differentialEquation, "Differentiate \(relation). Then put both into the equation again.", weight: 4))
    }
}
