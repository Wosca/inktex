import Foundation

/// A point of a curve at which its slope is wanted: `f(3) = 9` and `f'(3) = 6`.
struct Touch: Equatable {
    var name: String
    var x: Expr
    /// As they were written. `nil` if they do not stand on the page.
    var value: Expr?
    var slope: Expr?
    var line: Int
}

/// Tangents and normals, by the point and the slope that were worked out before.
extension Judge {
    /// A straight line `y-9 = 6(x-3)` or `y = 6x-9`.
    private struct Straight {
        var slope: Expr
        var start: Expr
        /// The numbers behind y and x if it is written with a point: 9 and 3.
        var point: (y: Expr, x: Expr)?
    }

    /// Notes `f(3) = 9`, `f'(3) = 6` and `m = f'(3) = 6`.
    mutating func noteTouch(_ chain: Chain) {
        for side in chain.sides.dropLast().prefix(3) {
            guard let e = side?.expr, chain.relations.allSatisfy({ $0 == .equal }), let (name, x, isSlope) = place(e) else { continue }
            var touch = state.slopes.touches.first { $0.name == name && $0.x == x } ?? Touch(name: name, x: x, line: line)
            let value = chain.right.flatMap { algebra.form(state.scope.resolve($0.expr)) }.flatMap { $0.atoms.allSatisfy(algebra.isConstant) ? algebra.expr($0) : nil }
            if isSlope { touch.slope = value } else { touch.value = value }
            touch.line = line
            state.slopes.touches = state.slopes.touches.filter { $0.name != name || $0.x != x }.suffix(5) + [touch]
            return
        }
    }

    /// `f(3)`, `f'(3)`, `\left.\frac{dy}{dx}\right|_{x=3}`: which function, where, and whether it is about the slope.
    private func place(_ e: Expr) -> (String, Expr, Bool)? {
        switch e {
        case .apply(let name, let order, let all) where order < 2 && all.count == 1 && all[0].variables.isEmpty:
            guard order == 1 || curve(name) != nil else { return nil }
            return (name, all[0], order == 1)
        case .evaluated(let a, _, nil, let to) where to.variables.isEmpty:
            guard let slope = slope(a), slope.path.count == 1, slope.pace == nil else { return nil }
            return (slope.name, to, true)
        default: return nil
        }
    }

    /// The formula of a function of one letter.
    private func curve(_ name: String) -> (x: String, body: Expr)? {
        if let f = state.scope.functions[name] { return f.parameters.count == 1 ? (f.parameter, state.scope.resolve(f.body)) : nil }
        guard let value = curveValue(name), value.variables == ["x"], !value.hasMatrix else { return nil }
        return ("x", value)
    }

    /// Judges the equation of a line after a point of a curve was looked at. `nil` if it is neither its tangent nor clearly meant as that.
    mutating func tangent(_ chain: Chain, _ step: Step) -> Finding? {
        guard let left = chain.left?.expr, let side = chain.sides[1]?.expr, chain.relations[0] == .equal else { return nil }
        let isNormal = Self.isNormalName(left), isNamed = isNormal || Self.isTangentName(left)
        guard !state.slopes.touches.isEmpty || isPointForm(state.claim?.written.chain) || (isNamed || left.name == "y") && !givenPlaces.isEmpty, isNamed || left.variables == ["y"] && !left.hasOpenPart || left.variables == ["x", "y"] else { return nil }
        let y = isNamed || left.name != nil ? Expr.variable("y") : left
        guard let own = straight(y, state.scope.resolve(side)) else { return nil }
        // A slip in rewriting the line above says more than that the point does not fit.
        var found = isNormal ? normal(own) : tangent(own, isNamed)
        if found?.isAccepted != true { found = rewritten(own) ?? found }
        // y = 6x-9 next to P(3|9) on the graph
        if found == nil, givenPlaces.contains(where: { place in values(at: place).map { y, m in same(at(own, place.x), y) && !m.isZero && (same(own.slope, m) || same(own.slope * m, .minusOne)) } ?? false }) { found = .correct() }
        // y-2 = \frac{1}{9}(x-2) goes on from the slip in m_{n} = \frac{1}{9}.
        if found?.isAccepted == false, ["m_{n}", "m_{N}", "m_{\\perp}"].contains(where: { state.scope.values[$0].map { $0.variables.isEmpty && same($0, own.slope) } ?? false }) {
            found = state.slopes.touches.contains { place in values(at: place).map { y, _ in same(at(own, place.x), y) } ?? false } ? .correct() : .silent
        }
        guard let result = found else { return nil }
        let isBroken = state.claim?.fault != nil
        let first = Chain([chain.sides[0], chain.sides[1]], [.equal])
        if left != .variable("y") || !result.isAccepted { state.claim = Strand(written: .chain(first), line: line) } else { state.claim = Strand(written: .chain(Chain([chain.sides[0], chain.right], [.equal])), line: line) }
        if !result.isAccepted || isBroken { state.claim?.fault = line }
        state.origin = nil
        state.expression = Strand(written: chain.sides.count > 2 && side.hasUnknownFunction ? state.scope.resolve(side) : side, line: line)
        guard chain.sides.count > 2 else { return result }
        return .worse(result, links(chain, from: 1, step))
    }

    /// `t(x) = ...`, `y_{T} = ...`
    private static func isTangentName(_ e: Expr) -> Bool {
        if case .apply(let name, 0, [.variable("x")]) = e { return ["t", "T", "L", "l", "\\ell"].contains(name) }
        return ["y_{t}", "y_{T}", "t_{x}"].contains(e.name)
    }

    /// `n(x) = ...`, `y_{n} = ...`
    private static func isNormalName(_ e: Expr) -> Bool {
        if case .apply(let name, 0, [.variable("x")]) = e { return ["n", "N"].contains(name) }
        return ["y_{n}", "y_{N}"].contains(e.name)
    }

    /// `x_{0} = 3`, which is read as `x = 3`, or a point of the page that lies on the graph
    private var givenPlaces: [Touch] {
        guard state.scope.functions.count == 1, let name = state.scope.functions.keys.first, let (x, body) = curve(name) else { return [] }
        let start = [known(x)].compactMap { $0 }.filter { $0.variables.isEmpty }
        let spots = state.spots.filter { $0.place.count == 2 && same(body.replacing(x, with: $0.place[0]), $0.place[1]) }.map { $0.place[0] }
        return (start + spots).map { Touch(name: name, x: $0, line: line - 1) }
    }

    private func isPointForm(_ chain: Chain?) -> Bool {
        guard let chain, chain.isEquation, chain.variables == ["x", "y"], let own = straight(chain.exprs[0], chain.exprs[1]) else { return false }
        return own.point != nil
    }

    /// `y = 4x-5` where a slope of 4 was worked out, or below `y-3 = 4(x-2)`: a tangent or a normal, not a function with the derivative above.
    func isTangent(_ chain: Chain) -> Bool {
        let open = chain.variables.subtracting(["x", "y"]), constants = Dictionary(uniqueKeysWithValues: open.map { ($0, Expr.zero) })
        guard open.count < 2, chain.exprs.count == 2, let own = straight(chain.exprs[0].replacing(constants), chain.exprs[1].replacing(constants)) else { return false }
        if isPointForm(state.claim?.written.chain) { return true }
        let slopes = state.slopes.touches.compactMap(\.slope) + ["m", "k", "m_{t}", "m_{T}"].compactMap { state.scope.values[$0] }
        return slopes.contains { $0.variables.isEmpty && (same(own.slope, $0) || same(own.slope * $0, .minusOne)) }
    }

    private func straight(_ left: Expr, _ right: Expr) -> Straight? {
        guard left.variables.union(right.variables) == ["x", "y"] || left.name == "y", let f = algebra.form(left - right), Fraction(f.bottom).atoms.allSatisfy(algebra.isConstant) else { return nil }
        let c = f.top.coefficients(in: algebra.atom(.variable("y")))
        guard c.count == 2, Fraction(c[1]).atoms.allSatisfy(algebra.isConstant) else { return nil }
        let b = algebra.expr(Fraction(c[1]))
        let d = c[0].coefficients(in: algebra.atom(.variable("x")))
        guard d.count < 3, Fraction(c[0]).atoms.allSatisfy({ $0 == algebra.atom(.variable("x")) || algebra.isConstant($0) }) else { return nil }
        func over(_ p: Poly) -> Expr { algebra.form(.quotient(algebra.expr(Fraction(p)).negated, b)).map(algebra.expr) ?? .zero }
        return Straight(slope: d.count == 2 ? over(d[1]) : .zero, start: d.isEmpty ? .zero : over(d[0]), point: point(left, right))
    }

    /// The point in `y-9 = 6(x-3)`
    private func point(_ left: Expr, _ right: Expr) -> (y: Expr, x: Expr)? {
        func number(_ e: Expr, _ name: String) -> Expr? {
            guard e.terms.count == 2, e.terms[0] == .variable(name), e.terms[1].variables.isEmpty else { return nil }
            return algebra.form(e.terms[1].negated).map(algebra.expr)
        }
        guard let y = number(left, "y"), let bracket = right.unsigned.1.factors.last(where: { $0.terms.count == 2 }) ?? (right.terms.count == 2 ? right : nil), let x = number(bracket, "x") else { return nil }
        guard right.unsigned.1.factors.filter({ $0 != bracket }).allSatisfy({ $0.variables.isEmpty }) else { return nil }
        return (y, x)
    }

    /// `x-3`, `x+3`, `x`
    private func gap(_ name: String, _ a: Expr) -> Expr {
        let (isNegative, size) = a.unsigned
        return a.isZero ? .variable(name) : .sum([.variable(name), isNegative ? size : .negative(size)])
    }

    private func same(_ a: Expr, _ b: Expr) -> Bool { Compare.values(a, b).isEqual }
    private func at(_ own: Straight, _ x: Expr) -> Expr { own.slope * x + own.start }

    private func tangent(_ own: Straight, _ isNamed: Bool) -> Finding? {
        let touches = isNamed ? givenPlaces + state.slopes.touches.reversed() : state.slopes.touches.reversed()
        var last: (touch: Touch, point: Expr, slope: Expr)?
        for touch in touches {
            guard let (y, m) = values(at: touch) else { continue }
            for (y, m, isOwn) in [(y, m, false), (touch.value ?? y, touch.slope ?? m, true)] {
                guard same(at(own, touch.x), y), same(own.slope, m) || !m.isZero && same(own.slope * m, .minusOne) else { continue }
                return .correct(follows: isOwn && !(same(y, touch.value ?? y) && same(m, touch.slope ?? m)) ? touch.line : nil)
            }
            if last == nil || same(own.slope, touch.slope ?? m) && !same(own.slope, last!.slope) { last = (touch, touch.value ?? y, touch.slope ?? m) }
        }
        guard let last, last.touch.slope != nil || isNamed || !state.slopes.entries.isEmpty && last.touch.line >= line - 2 && same(own.slope, last.slope) && !last.slope.isZero, !state.found.contains(where: { !["x", "y"].contains($0.key) && same($0.value, own.start) }) else { return nil }
        let (a, y, m) = (last.touch.x, last.point, last.slope), name = last.touch.name
        let inside = a.latex + "," + y.latex, words = inside.contains("\\frac") ? "$\\left(\(inside)\\right)$" : "$(\(inside))$"
        let correction = own.point != nil ? "\(gap("y", y).latex)=\(Expr.multiply([m, gap("x", a)]).latex)" : algebra.form(y - m * a).map { "y=" + Expr.sum([.multiply([m, .variable("x")]), algebra.expr($0)]).neat.latex }
        if same(own.slope, m), !m.isZero {
            var hint = "The line has the right slope, but it does not go through the point \(words). Put the point in to find the constant."
            if let point = own.point {
                if same(point.x, y), same(point.y, a) { hint = "The coordinates are swapped: the point is \(words), so \(a.inline) belongs to $x$ and \(y.inline) to $y$." }
                else if !same(point.x, a) { hint = "The tangent touches at $x=\(a.latex)$, so the bracket is $\(gap("x", a).latex)$." }
                else { hint = "The point is \(words), so the left side is $\(gap("y", y).latex)$." }
            }
            return .wrong(Mistake(.substitution, hint, weight: 5), correction: correction)
        }
        // y = 5x-9 for y = 6x-9
        if own.point == nil, !own.start.isZero, !own.slope.isZero, let start = algebra.form(y - m * a).map(algebra.expr), same(own.start, start) {
            return .wrong(Mistake(.substitution, "The slope of the tangent is the derivative at $x=\(a.latex)$: $\(name)^{\\prime}(\(a.latex))=\(m.neat.latex)$.", weight: 5), correction: correction)
        }
        guard let point = own.point, same(point.x, a), same(point.y, y) else { return nil }
        if same(own.slope * m, .one), !same(m, .one) {
            let right = algebra.form(.quotient(.minusOne, m)).map(algebra.expr) ?? .quotient(.minusOne, m)
            return .wrong(Mistake(.substitution, "The slope of the tangent is \(m.neat.inline). The normal is at a right angle to it, so its slope is \(right.inline), with the other sign.", weight: 5), correction: "\(gap("y", y).latex)=\(Expr.multiply([right, gap("x", a)]).latex)")
        }
        let isValue = same(own.slope, y)
        return .wrong(Mistake(.substitution, "The slope of the tangent is the derivative at $x=\(a.latex)$" + (isValue ? ", not the value of the function." : ": $\(name)^{\\prime}(\(a.latex))$."), weight: 5), correction: correction)
    }

    /// `n(x) = -\frac{1}{6}x+\frac{19}{2}`: at a right angle to the graph
    private func normal(_ own: Straight) -> Finding? {
        var near: (a: Expr, y: Expr, m: Expr, isSteep: Bool)?
        for touch in givenPlaces + state.slopes.touches.reversed() {
            guard let (y, m) = values(at: touch), !m.isZero else { continue }
            let isSteep = same(own.slope * m, .minusOne)
            if isSteep, same(at(own, touch.x), y) { return .correct() }
            if near == nil, isSteep || same(own.slope * m, .one) || same(own.slope, m) { near = (touch.x, y, m, isSteep) }
        }
        guard let (a, y, m, isSteep) = near else { return nil }
        let slope = algebra.form(.quotient(.minusOne, m)).map(algebra.expr) ?? .quotient(.minusOne, m), right = algebra.form(y - slope * a).map { "y=" + Expr.sum([.multiply([slope, .variable("x")]), algebra.expr($0)]).neat.latex }
        let hint = isSteep ? "The line has the right slope, but it does not go through the point $\\left(\(a.latex),\(y.latex)\\right)$. Put the point in to find the constant." : "The slope of the tangent is \(m.neat.inline). The normal is at a right angle to it, so its slope is \(slope.inline)."
        return .wrong(Mistake(.substitution, hint, weight: 5), correction: right)
    }

    /// The value and slope as they should be. For a curve without a formula for y they are taken as they stand on the page.
    private func values(at touch: Touch) -> (Expr, Expr)? {
        guard let (x, body) = curve(touch.name) else {
            guard let y = touch.value, let m = touch.slope else { return nil }
            return (y, m)
        }
        guard let y = algebra.form(body.replacing(x, with: touch.x)), let m = algebra.form(body.differentiated(by: x).replacing(x, with: touch.x)) else { return nil }
        return (algebra.expr(y), algebra.expr(m))
    }

    /// `y = 2x+1` after `y-1 = 2(x-1)`: the slope stayed and the constant is wrong.
    private func rewritten(_ own: Straight) -> Finding? {
        guard own.point == nil, let current = state.claim, current.line == line - 1, let chain = current.written.chain, isPointForm(chain), let old = straight(chain.exprs[0], chain.exprs[1]), let point = old.point, same(own.slope, old.slope) else { return nil }
        if same(own.start, old.start) { return .correct(follows: current.fault) }
        guard !old.slope.isZero, !point.x.isZero else { return nil }
        let bracket = gap("x", point.x)
        var hint = "Check the constant: multiply out the bracket first, then bring $\(point.y.unsigned.1.latex)$ to the other side."
        if same(own.start, old.slope * point.x + point.y) { hint = "Multiply out \(Expr.multiply([old.slope, bracket]).inline) with its signs: the second term is $\((old.slope * point.x.negated).neat.latex)$." }
        else if same(own.start, point.y - point.x) { hint = "The \(old.slope.inline) also multiplies the second term of $\(bracket.latex)$." }
        else if same(own.start, (old.slope * point.x).negated - point.y) { hint = "Check the sign of $\(point.y.unsigned.1.latex)$ when you bring it to the other side." }
        return .wrong(Mistake(.signOnMoving, hint, weight: 5), correction: "y=" + Expr.sum([.multiply([old.slope, .variable("x")]), old.start]).neat.latex)
    }
}
