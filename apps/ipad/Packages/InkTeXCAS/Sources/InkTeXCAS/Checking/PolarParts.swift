import Foundation

/// `r = \sqrt{2}` and `\varphi = 135^{\circ}` for `z = -1+i`, before they are put together.
extension Judge {
    func polarParts(_ chain: Chain, _ first: Expr, _ before: Derivation) -> [KnownValue] {
        let left = chain.left?.expr, own = left.flatMap { if case .function(.arg, let u) = $0 { return u.name } else { return nil } }
        guard let name = own.map({ "\\arg \($0)" }) ?? left?.name, own != nil || ["r", "R", "\\rho", "\\varphi", "\\phi"].contains(name) else { return [] }
        let numbers = before.scope.values.filter { $0.value.isComplex && $0.value.variables.isEmpty }
        guard numbers.count == 1, let (z, e) = numbers.first, own == nil || own == z, z.first == "z" || z.first == "w", case let value = e.complex([:]), value.isFinite, value.size > 1e-9, let (a, b) = Self.parts(e) else { return [] }
        if ["r", "R", "\\rho"].contains(name) {
            let square = Expr.power(a, .two) + .power(b, .two), length = Expr.sqrt(square)
            return [KnownValue(right: length, way: length, slips: [
                .init(square, .complexNumber, "The root is missing: $\(name)=\\sqrt{a^{2}+b^{2}}$."), .init(.function(.abs, a) + .function(.abs, b), .complexNumber, "Square both parts first: $\(name)=\\sqrt{a^{2}+b^{2}}$."), .init(a + b, .complexNumber, "Square both parts first: $\(name)=\\sqrt{a^{2}+b^{2}}$."),
                .init(.sqrt(.function(.abs, .power(a, .two) - .power(b, .two))), .complexNumber, "The squares are added: $\(name)=\\sqrt{a^{2}+b^{2}}$, without the $i$.")
            ], isNamed: true)]
        }
        // Angles may be larger by a full turn, and may have no degree sign.
        let isDegrees = first.hasDegrees || !first.contains { $0 == .pi } && abs(first.number()) > 6.3, unit = isDegrees ? 180 / Double.pi : 1, plain = isDegrees && !first.hasDegrees
        func angle(_ value: Double) -> Expr {
            let nice = isDegrees ? value * unit : value / .pi, whole = (nice * 12).rounded() / 12
            let e = isDegrees ? Self.decimal(nice) : abs(nice - whole) < 1e-9 ? Expr(Rational(Int((whole * 12).rounded()), 12)!) * .pi : Self.decimal(value)
            return plain || !isDegrees ? e : .degrees(e)
        }
        // 225^{\circ} for -1-i, which is \arctan 1 and 180^{\circ} more
        let isLeftBelow = value.re < 0 && value.im < 0, turns = [value.angle + (isLeftBelow ? 2 * .pi : 0), value.angle + (isLeftBelow ? 0 : 2 * .pi), value.angle - 2 * .pi], shown = "$\(z)=\(e.latex)$"
        let quadrant = value.im > 0 ? value.re > 0 ? "first" : "second" : value.re > 0 ? "fourth" : "third"
        let quadrants = "\(shown) lies in the \(quadrant) quadrant", simple = atan(value.im / value.re)
        var slips: [KnownValue.Slip] = []
        if abs(value.re) > 1e-9, abs(value.im) > 1e-9 {
            if value.re < 0 {
                slips.append(.init(angle(simple), .complexNumber, "\(quadrants), but $\\arctan$ only gives angles in the first and the fourth. Add $180^{\\circ}$ to it.", isHalfway: true))
                slips.append(.init(angle(abs(simple)), .complexNumber, "\(quadrants), so its angle is between $\(value.im > 0 ? 90 : 180)^{\\circ}$ and $\(value.im > 0 ? 180 : 270)^{\\circ}$.", isHalfway: true))
            }
            let turned = atan(value.re / value.im)
            if abs(abs(turned) - abs(simple)) > 1e-9 { slips += [turned, abs(turned), turned + .pi, .pi - abs(turned)].filter { angle in !turns.contains { abs($0 - angle) < 1e-9 } }.map { .init(angle($0), .complexNumber, own == nil ? "The imaginary part goes on top: $\\tan \(name)=\\frac{b}{a}$ for $a+bi$." : "The tangent of the angle is $\\frac{b}{a}$: the imaginary part goes above.") } }
            if value.re > 0 { slips.append(.init(angle(-value.angle), .wrongSign, "\(quadrants): check the sign of the angle.")) }
        }
        return turns.enumerated().map { KnownValue(right: angle($1), slips: $0 == 0 ? slips : [], isNamed: true) }
    }

    /// `-1` and `1` for `-1+i`
    private static func parts(_ e: Expr) -> (Expr, Expr)? {
        var (a, b): ([Expr], [Expr]) = ([], [])
        for term in e.terms {
            let (isNegative, size) = term.unsigned
            guard size.isComplex else { a.append(term); continue }
            let rest = size.factors.filter { $0 != .i }
            guard rest.count + 1 == size.factors.count, !rest.contains(where: \.isComplex) else { return nil }
            b.append(isNegative ? .negative(.times(rest)) : .times(rest))
        }
        return (.total(a), .total(b))
    }

    private static func decimal(_ value: Double) -> Expr {
        let e = Rational(abs(value), places: 9).map { rational -> Expr in rational.isInteger ? Expr(rational) : .decimal(rational, places: 9) } ?? .zero
        return value < 0 ? .negative(e) : e
    }
}
