import Foundation

/// Differential equations that are solved between bounds: `\int_{y_{0}}^{y}\frac{dy}{y} = \int_{0}^{t}k\,dt`, `[\ln y]_{y_{0}}^{y} = kt`, `y = 2+\int_{0}^{x}f(t)\,dt`.
extension Judge {
    /// An integral from a fixed place up to x or y
    private struct Reach {
        var letter: String
        var lower: Expr
        /// What stands under the integral at the upper end
        var rate: Expr
        var isIntegral: Bool
    }

    mutating func bounded(_ chain: Chain) -> Finding? {
        guard chain.isEquation, chain.exprs.count == 2, chain.exprs.contains(where: { $0.contains(where: state.flow == nil ? \.hasUpperEnd : \.hasEnds) }), !chain.exprs.contains(where: \.hasIndefiniteIntegral), let (x, y) = ends(chain) else { return nil }
        guard state.integration.origin.map({ origin in !chain.exprs.contains { $0.contains { $0 == origin } } }) ?? true, let (open, reaches) = opened(chain, x, y), let slope = slope(along: open, reaches, x, y) else { return nil }
        let lower = [x, y].compactMap { name in reaches.first { $0.letter == name }?.lower }
        guard var flow = state.flow, flow.x == x, flow.y == y, flow.order == 1, let old = flow.slope, !flow.isSolved || isSame(old, slope) == true else {
            guard lower.count == 2 else { return nil }
            state.flow = Flow(x: x, y: y, equation: chain, slope: slope, parameters: slope.variables.subtracting([x, y]), starts: lower[1].isPlace(of: y) ? [.init(name: y, x: lower[0], y: lower[1])] : [])
            takeStarts()
            return .silent
        }
        var isRight = isSame(old, slope)
        if isRight == false, let truth = flow.truth, isSame(truth, slope) == true { (flow.slope, flow.truth, flow.fault, isRight) = (truth, nil, nil, true) }
        guard let isRight else { return nil }
        let before = flow.equation
        if flow.starts.isEmpty, lower.count == 2, lower[1].isPlace(of: y) { flow.starts = [.init(name: y, x: lower[0], y: lower[1])] }
        // y = 2+\int_{0}^{x}f(t)\,dt goes through (0, 2).
        if flow.starts.isEmpty, lower.count == 1, reaches[0].letter == x, plain(chain.exprs[0], x, y).name == y, case let value = tidy(at(.init(name: y, x: lower[0], y: .zero), chain.exprs[1], x, y)), value.variables.isEmpty, !value.usesCalculus, !value.isUndefined { flow.starts = [.init(name: y, x: lower[0], y: value)] }
        flow.equation = chain
        defer { state.flow = flow }
        guard isRight else {
            if namesConstantAgain(old, slope, before, x, y) || hasCallAsProduct(old, slope, x, y) {
                flow.slope = slope
                return .silent
            }
            let found = slip(before, chain, x, y, old, slope), follows = flow.fault
            (flow.truth, flow.fault, flow.slope) = (flow.truth ?? old, flow.fault ?? line, slope)
            return .wrong(found.mistake, correction: found.correction, follows: follows)
        }
        // The curve has to go through the point where it starts.
        for start in flow.starts where start.order == 0 {
            let isElsewhere = lower.count == 2 && isSame(lower[0], start.x) == true && isSame(lower[1], start.y) == false
            guard isElsewhere || isMissed(start, chain, x, y) else { continue }
            let follows = flow.fault
            flow.fault = flow.fault ?? line
            return .wrong(missed(start, chain, lower, x, y), correction: lower.count < 2 ? nil : Chain(chain.exprs.map { Side(moved($0, [x: start.x, y: start.y])) }, [.equal]).latex, follows: follows)
        }
        return .correct(follows: flow.fault)
    }

    /// `y(2) = 5+\int_{0}^{2}3x^{2}\,dx = 13` for `y' = 3x^{2}` and `y(0) = 5`: the curve at another place
    mutating func reached(_ chain: Chain) -> Finding? {
        guard let flow = state.flow, flow.order == 1, flow.fault == nil, let slope = flow.slope, !slope.depends(on: flow.y), !slope.hasUnknownFunction, let start = flow.starts.first(where: { $0.order == 0 }), state.scope.functions[flow.y] == nil, let left = chain.left?.expr else { return nil }
        var places: [Expr] = []
        left.visit { if case .apply(flow.y, 0, let all) = $0, all.count == 1, all[0].variables.isEmpty, !places.contains(all[0]) { places.append(all[0]) } }
        guard !places.isEmpty, places.count < 3, places.contains(where: { isSame($0, start.x) == false }), chain.exprs.count == chain.sides.count else { return nil }
        func known(_ e: Expr) -> Expr {
            places.reduce(e) { e, place in
                let value = isSame(place, start.x) == true ? start.y : .total([start.y, .integral(slope, by: flow.x, from: start.x, to: place)])
                return e.replacing(part: .apply(flow.y, primes: 0, [place]), with: value)
            }
        }
        let sides = chain.exprs.map(known)
        guard !sides.contains(where: \.hasUnknownFunction) else { return nil }
        if zip(sides, sides.dropFirst()).allSatisfy({ isSame($0, $1) == true }) { return .correct() }
        guard chain.exprs.contains(where: \.hasIntegral), let place = places.first, left == .apply(flow.y, primes: 0, [place]), isSame(sides[0], sides[1] + start.y) == true, isSame(start.y, .zero) == false, zip(sides.dropFirst(), sides.dropFirst(2)).allSatisfy({ isSame($0, $1) == true }) else { return nil }
        let hint = "The integral says how much $\(flow.y)$ changes. Add the value at the start, $\(flow.y)(\(start.x.latex))=\(start.y.latex)$."
        return .wrong(Mistake(.differentialEquation, hint, weight: 6), correction: "\(chain.left!.latex)=\(tidy(sides[0]).latex)")
    }

    private func missed(_ start: Flow.Start, _ chain: Chain, _ lower: [Expr], _ x: String, _ y: String) -> Mistake {
        if lower.count == 2 { return Mistake(.differentialEquation, "The lower bounds belong together: at $\(x)=\(start.x.latex)$ there has to be $\(y)=\(start.y.latex)$.", weight: 5) }
        let value = plain(chain.exprs[0], x, y).name == y ? tidy(at(start, chain.exprs[1], x, y)) : nil
        guard let value, !value.usesCalculus else { return Mistake(.differentialEquation, "At $\(x)=\(start.x.latex)$ there has to be $\(y)=\(start.y.latex)$.", weight: 5) }
        return Mistake(.differentialEquation, "At $\(x)=\(start.x.latex)$ this gives $\(y)=\(value.latex)$, not $\(start.y.latex)$.", weight: 5)
    }

    /// The letters x and y of `\int_{1}^{y}\frac{dy}{y} = \int_{0}^{x}x\,dx`, or those of the equation above.
    private func ends(_ chain: Chain) -> (x: String, y: String)? {
        var names: [String] = [], isIntegral = true, isNumber = false
        chain.exprs.forEach { side in
            var own: String?
            side.visit { node in
                guard let (_, z, p, q, isOpen) = node.span, !p.variables.contains(z) else { return }
                if !isOpen { isIntegral = false }
                own = q.name ?? { if case .apply(let y, 0, let all) = q, all.count == 1, all[0].name != nil { return y } else { return nil } }() ?? { isNumber = true; return z }()
            }
            if let own { names.append(own) }
        }
        if let flow = state.flow, flow.order == 1, flow.slope != nil, !names.isEmpty, !isNumber || Set(names).count == 2, names.allSatisfy({ $0 == flow.x || $0 == flow.y }) { return (flow.x, flow.y) }
        guard isIntegral, !isNumber, names.count == 2, names[0] != names[1], let x = ["x", "t", "\\theta", "s", "z", "h"].first(where: names.contains), let y = names.first(where: { $0 != x }), state.scope.values[y] == nil, state.scope.functions[y] == nil, state.scope.values[x] == nil else { return nil }
        return (x, y)
    }

    /// The two sides with a letter for every integral, and what the integrals are.
    private func opened(_ chain: Chain, _ x: String, _ y: String) -> (Chain, [Reach])? {
        var reaches: [Reach] = [], isKnown = true
        func open(_ e: Expr) -> Expr {
            e.map { node in
                guard let (body, z, p, q, isIntegral) = node.span else { return node }
                let name = q.name == y || q == .apply(y, primes: 0, [.variable(x)]) ? y : q.name == x ? x : z
                guard name == x || name == y, p.variables.isDisjoint(with: [x, y]), z == name || body.variables.isDisjoint(with: [x, y]), reaches.count < 6 else { isKnown = false; return node }
                let rate = isIntegral ? body : body.differentiated(by: z)
                reaches.append(Reach(letter: name, lower: p, rate: rate.replacing(z, with: .variable(name)), isIntegral: isIntegral))
                return .variable("\\int_{\(reaches.count - 1)}")
            }
        }
        let result = chain.map { plain(open($0), x, y) }
        return isKnown && !reaches.isEmpty && !result.exprs.contains(where: \.usesCalculus) ? (result, reaches) : nil
    }

    /// `\frac{dy}{dx}` from the derivative of both sides
    private func slope(along chain: Chain, _ reaches: [Reach], _ x: String, _ y: String) -> Expr? {
        let whole = chain.exprs[0] - chain.exprs[1]
        var parts = [whole.differentiated(by: x), .multiply([whole.differentiated(by: y), Self.prime])]
        for (i, reach) in reaches.enumerated() {
            parts.append(.multiply([whole.differentiated(by: "\\int_{\(i)}"), reach.rate] + (reach.letter == y ? [Self.prime] : [])))
        }
        let result = Expr.add(parts)
        return result.isUndefined || result.variables.contains(where: { $0.hasPrefix("\\int_{") }) ? nil : isolated(result)
    }

    private func isMissed(_ start: Flow.Start, _ chain: Chain, _ x: String, _ y: String) -> Bool {
        let sides = chain.exprs.map { at(start, $0, x, y) }
        return Compare.values(sides[0], sides[1]) == .different && sides.allSatisfy { $0.variables.isEmpty && !$0.hasUnknownFunction }
    }

    /// A side at the place where the curve starts
    private func at(_ start: Flow.Start, _ side: Expr, _ x: String, _ y: String) -> Expr {
        plain(side, x, y).map { node -> Expr in
            guard let (body, z, p, q, isIntegral) = node.span, let name = q.name, name == x || name == y else { return node }
            let end = name == x ? start.x : start.y
            if isSame(p, end) == true { return .zero }
            return isIntegral ? .integral(body, by: z, from: p, to: end) : .evaluated(body, by: z, from: p, to: end)
        }.replacing([x: start.x, y: start.y])
    }

    /// With other lower bounds
    private func moved(_ side: Expr, _ start: [String: Expr]) -> Expr {
        side.map { node in
            guard let (body, z, _, q, isIntegral) = node.span, let name = q.name, let p = start[name] else { return node }
            return isIntegral ? .integral(body, by: z, from: p, to: q) : .evaluated(body, by: z, from: p, to: q)
        }
    }

    /// `F = A+B\int_{0}^{x}e^{-s^{2}}\,ds` after `F' = Ce^{-x^{2}}`: the constant has another name.
    private func namesConstantAgain(_ old: Expr, _ new: Expr, _ above: Chain, _ x: String, _ y: String) -> Bool {
        let ratio = tidy(.divide(new, old)), names = ratio.variables
        return names.count == 2 && names.isDisjoint(with: [x, y]) && names.contains { !above.variables.contains($0) } && ratio.factors.count < 3 && !ratio.hasUnknownFunction && ratio.size(limit: 8) < 8
    }

    /// `\int_{0}^{t}e^{-as}u(s)\,ds` where nothing says that u is a function, below `e^{-at}u(t)` or `e^{-at}u`
    private func hasCallAsProduct(_ old: Expr, _ new: Expr, _ x: String, _ y: String) -> Bool {
        let plain = old.map { node -> Expr in if case .apply(let name, 0, [.variable(x)]) = node { return .variable(name) } else { return node } }
        return new.variables.subtracting([x, y]).contains { name in isSame(new.replacing(name, with: .divide(.variable(name), .variable(x))), plain) == true }
    }

    /// Why the slope is another one now
    private func slip(_ old: Chain, _ new: Chain, _ x: String, _ y: String, _ goal: Expr, _ own: Expr) -> (mistake: Mistake, correction: String?) {
        for (i, (a, b)) in zip(old.exprs, new.exprs).enumerated() where a.contains(where: \.hasUpperEnd) {
            guard case .different(let found?) = identity.compare(a, b), found.isExplained, found.mistake.weight >= 3 else { continue }
            let right = found.right.map { i == 0 ? Chain($0, .equal, new.exprs[1]) : Chain(new.exprs[0], .equal, $0) }
            return (found.mistake, right?.latex)
        }
        return (Mistake(.differentialEquation, "Differentiate both sides to check: this gives $\(rate(x, y))=\(own.neat.latex)$, not \(goal.inline).", weight: 3), nil)
    }
}

extension Expr {
    /// The parts of `\int_{p}^{q}a\,dz` or `[a]_{p}^{q}`
    fileprivate var span: (body: Expr, letter: String, from: Expr, to: Expr, isIntegral: Bool)? {
        switch self {
        case .integral(let a, let z, let p?, let q?): return (a, z, p, q, true)
        case .evaluated(let a, let z, let p?, let q): return (a, z, p, q, false)
        default: return nil
        }
    }

    /// `\int_{0}^{1}\ldots`
    var hasEnds: Bool { span != nil }

    /// `\int_{0}^{t}\ldots` or `[\ldots]_{1}^{y}`
    var hasUpperEnd: Bool { span.map { !$0.to.variables.isEmpty } ?? false }

    /// `100` or `y_{0}`
    fileprivate func isPlace(of y: String) -> Bool { variables.isSubset(of: [y + "_{0}"]) }
}
