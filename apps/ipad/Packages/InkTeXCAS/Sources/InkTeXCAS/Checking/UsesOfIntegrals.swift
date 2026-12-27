import Foundation

/// What an integral is written down for: the mean value `\bar{f} = \frac{1}{2}\int_{0}^{2}f(x)\,dx`, the volume `V = \pi\int_{0}^{2}f(x)^{2}\,dx`, the length `L = \int_{0}^{4}\sqrt{1+f'(x)^{2}}\,dx`.
extension Judge {
    func useOfIntegral(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard let name = chain.left?.expr.latex, chain.relations.allSatisfy(\.claimsEquality), let use = chain.exprs[1].singleIntegral, let (f, curve) = before.onlyFunction, curve.parameters == [use.x], !curve.body.usesCalculus, !curve.body.hasUnknownFunction else { return nil }
        let body = before.scope.resolve(f == "y" ? use.body.replacing("y", with: curve.body) : use.body), own = f == "y" ? .variable(f) : Expr.apply(f, primes: 0, [.variable(use.x)]), slope = tidy(curve.body.differentiated(by: use.x))
        func isSame(_ a: Expr, _ b: Expr) -> Bool { Compare.values(a, b).isEqual }
        func wrong(_ kind: MistakeKind, _ hint: String, _ factor: Expr, _ inside: Expr) -> Finding {
            let integral = Expr.integral(inside, by: use.x, from: use.from, to: use.to)
            return .wrong(Mistake(kind, hint, weight: 7), correction: "\(name)=" + (factor.isOne ? integral : factor * integral).latex)
        }
        let right: Finding? = chain.exprs.count == 2 ? .correct() : nil
        if f != "y", ["\\bar{\(f)}", "\\overline{\(f)}", "\(f)_{avg}", "\(f)_{ave}", "\(f)_{\\text{avg}}", "\(f)_{\\text{ave}}"].contains(name) {
            let width = tidy(use.to - use.from)
            guard width.variables.isEmpty, width.number().isFinite, width.number() > 0, use.factor.variables.isEmpty, isSame(body, curve.body) else { return nil }
            if isSame(use.factor * width, .one) { return right }
            return wrong(.integral, use.factor.isOne ? "This is the whole integral. For the mean value it is divided by the width of the interval, $\(width.latex)$." : "In front of a mean value stands $\\frac{1}{b-a}$, one over the width of the interval. The width is $\(width.latex)$ here.", .one / width, own)
        }
        if name == "V" || name.hasPrefix("V_"), case let area = use.factor * body, isSame(use.factor, .pi) || use.factor.isOne {
            if isSame(area, .pi * curve.body.squared) { return right }
            let parts = curve.body.terms
            // The space between y = 4 and y = x^{2} has the slices 16-x^{4}, although 4-x^{2} may be on the page.
            if parts.count == 2, isSame(area, .pi * (parts[0].squared - parts[1].squared)) { return .silent }
            if parts.count == 2, isSame(area, .pi * (parts[0].squared + parts[1].squared)) { return wrong(.powerOfSum, "The middle term is missing. The radius is squared as a whole: $\\left(\(curve.body.latex)\\right)^{2}$.", .pi, own.squared) }
            return isSame(area, .pi * curve.body) ? wrong(.integral, "Every slice is a circle with the radius $\(own.latex)$ and the area $\\pi\\cdot \(own.latex)^{2}$: square the function.", .pi, own.squared) : nil
        }
        if ["L", "s", "\\ell"].contains(name), use.factor.isOne, case .root(let inside, .two) = body {
            let square = (f == "y" ? .variable("(y^{\\prime})") : Expr.apply(f, primes: 1, [.variable(use.x)])).squared
            if isSame(inside, .one + slope.squared) { return right }
            if isSame(inside, .one + slope) { return wrong(.integral, "The slope is squared under the root of the formula for the length: $1+\(square.latex)$.", .one, .root(.one + square, index: .two)) }
            if isSame(inside, .one + curve.body.squared) { return wrong(.integral, "Under the root stands the slope, not the function itself: $1+\(square.latex)$.", .one, .root(.one + square, index: .two)) }
        }
        return nil
    }

    /// `A = \int_{0}^{2}(x^{2}-2x)\,dx = -\frac{4}{3}`: no area is negative, but `A = \frac{4}{3}` may follow.
    mutating func areaBelowAxis(_ chain: Chain, _ finding: Finding, _ before: Derivation) -> Finding? {
        let area = Expr.variable("A")
        if !before.scope.functions.isEmpty || before.scope.values["y"] != nil, let value = before.scope.values["A"]?.number(), value < 0, let left = chain.left?.expr, left == area || left == .function(.abs, area), chain.exprs.dropFirst().allSatisfy({ abs($0.number() + value) <= 0.006 * abs(value) }) {
            if let old = before.halfway, old.name == "A" { cleared.insert(old.line) }
            return .correct()
        }
        guard chain.left?.expr == area, before.scope.values["A"] == nil, let result = chain.exprs.last, result.variables.isEmpty, !result.usesCalculus, result.number() < 1e-9, let use = chain.exprs[1].singleIntegral, case let (from, to) = (use.from.number(), use.to.number()), from.isFinite, to.isFinite, from < to else { return nil }
        var curves = before.scope.functions.values.filter { $0.parameters == [use.x] }.map(\.body)
        if let y = before.scope.values["y"] { curves.append(y) }
        let body = before.scope.resolve(use.body), isCurve = curves.contains { Compare.values(body, $0).isEqual }
        guard body.variables == [use.x], isCurve || curves.contains(where: { a in curves.contains { b in a != b && Compare.values(body, a - b).isEqual } }) else { return nil }
        let count = 200, step = (to - from) / Double(count), heights = (0..<count).map { use.factor.number() * body.number([use.x: from + (Double($0) + 0.5) * step]) }, sum = heights.reduce(0, +) * step
        guard heights.allSatisfy(\.isFinite), sum < 1e-6 else { return nil }
        guard finding.isAccepted else { return nil }
        if heights.allSatisfy({ $0 < 1e-9 }) {
            state.halfway = .init(name: "A", line: line)
            return .incomplete(Mistake(.integral, "An area is never negative. " + (isCurve ? "The graph is below the $\(use.x)$-axis here, so take the absolute value." : "The other graph is on top here, so turn the difference around or take the absolute value."), weight: 7))
        }
        return .wrong(Mistake(.integral, isCurve ? "Parts below the axis count as negative in an integral. For an area, integrate from zero to zero and add the absolute values." : "The graphs cross between the bounds, so parts of the area cancel. Integrate from one intersection to the next and add the absolute values.", weight: 7))
    }

    /// `p = \frac{2\pi}{3}` for `f(x) = 2\sin(3x)+1`
    func period(_ chain: Chain, _ before: Derivation) -> [KnownValue] {
        guard let name = chain.left?.expr.name, ["p", "P", "T"].contains(name), before.scope.functions[name] == nil, let (_, curve) = before.onlyFunction, let wave = curve.body.wave(by: curve.parameters[0]) else { return [] }
        let isTangent = wave.name == .tan, isDegrees = chain.exprs.dropFirst().contains { $0.contains { if case .degrees = $0 { return true } else { return false } } }
        func turns(_ half: Int) -> Expr { isDegrees ? .degrees(Expr(180 * half)) : half == 1 ? .pi : Expr(half) * .pi }
        let x = curve.parameters[0], turn = turns(isTangent ? 1 : 2), divide = wave.rate.isOne ? "" : " Divide that by the number in front of $\(x)$."
        var slips = [isTangent ? KnownValue.Slip(turns(2) / wave.rate, .trigValue, "The tangent repeats after $\(turn.latex)$ already." + divide) : .init(turns(1) / wave.rate, .trigValue, "This is only half a period: $\\\(wave.name) \(x)$ repeats after $\(turn.latex)$." + divide)]
        if !wave.rate.isOne { slips += [.init(turn * wave.rate, .wrongInverse, "Divide $\(turn.latex)$ by the number in front of $\(x)$, do not multiply."), .init(turn, .coefficient, "This is the period of $\\\(wave.name) \(x)$." + divide)] }
        slips.append(.init((turn / wave.rate).negated, .wrongSign, "A period is a length, so it is never negative."))
        return [KnownValue(right: turn / wave.rate, slips: slips, isGuess: true, isNamed: name != "P")]
    }
}

private extension Derivation {
    /// The function of the page, if there is only one and nothing else that could be meant
    var onlyFunction: (name: String, curve: Scope.Function)? {
        let all = scope.functions.filter { !$0.key.contains("'") }
        if all.isEmpty, let y = scope.values["y"], y.variables.count == 1, let x = y.variables.first, Set(known.filter { $0.left?.expr == .variable("y") }.map { $0.exprs[1] }).count < 2 { return ("y", .init(parameters: [x], body: y)) }
        guard all.count == 1, let (name, curve) = all.first, curve.parameters.count == 1, curve.body.variables == Set(curve.parameters), scope.values["y"] == nil else { return nil }
        return (name, curve)
    }
}

private extension Expr {
    var squared: Expr { .power(self, .two) }

    /// The parts of `\frac{1}{2}\int_{0}^{2}f(x)\,dx`
    var singleIntegral: (factor: Expr, body: Expr, x: String, from: Expr, to: Expr)? {
        var found: [(body: Expr, x: String, from: Expr, to: Expr)] = []
        visit { if case .integral(let body, let x, let from?, let to?) = $0 { found.append((body, x, from, to)) } }
        guard found.count == 1 else { return nil }
        func with(_ e: Expr) -> Expr { map { if case .integral = $0 { return e } else { return $0 } } }
        let factor = with(.one)
        guard !factor.usesCalculus, with(.zero).number() == 0, abs(with(.two).number() - 2 * factor.number()) < 1e-9, abs(with(Expr(-1)).number() + factor.number()) < 1e-9 else { return nil }
        return (factor.neat, found[0].body, found[0].x, found[0].from, found[0].to)
    }

    /// `\sin` and `3` for `2\sin(3x-1)+4`
    func wave(by x: String) -> (name: MathFunction, rate: Expr)? {
        var all: Set<Expr> = []
        visit { if case .function(let name, let u) = $0, [.sin, .cos, .tan].contains(name), u.variables.contains(x) { all.insert($0) } }
        guard all.count == 1, let one = all.first, case .function(let name, let u) = one, case let outside = map({ $0 == one ? .variable("wave") : $0 }), outside.variables == ["wave"], case let slope = outside.differentiated(by: "wave").neat, slope.variables.isEmpty, slope.number() != 0 else { return nil }
        let rate = u.differentiated(by: x).neat
        guard rate.variables.isEmpty, rate.number().isFinite, rate.number() != 0 else { return nil }
        return (name, rate.number() < 0 ? rate.negated.neat : rate)
    }
}
