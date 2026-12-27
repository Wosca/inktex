import Foundation

/// `d = \frac{|2\cdot 4-1+2\cdot 3-6|}{\sqrt{4+1+4}} = \frac{7}{3}` for `P(4|1|3)` and `2x-y+2z = 6`
extension Judge {
    func distanceToPlane(_ chain: Chain, _ before: Derivation) -> [KnownValue] {
        guard let name = chain.left?.expr.distanceName, name.hasPrefix("d") || name.hasPrefix("D"), case let points = before.spots.filter({ $0.place.count == 3 }), points.count == 1, before.scope.values.values.allSatisfy({ !$0.hasMatrix || points[0].place.count != 3 || $0.entries == points[0].place }) else { return [] }
        var planes: [(entries: [Rational], gap: Rational)] = []
        for one in before.trail.claims.flatMap(\.written.chains) + before.known + (before.claim?.written.chains ?? []) where one.isEquation && one.exprs.count == 2 {
            for names in [["x", "y", "z"], ["x_{1}", "x_{2}", "x_{3}"]] where one.variables.isSubset(of: names) && one.variables.count > 1 {
                let gap = one.exprs[0] - one.exprs[1]
                guard let form = algebra.form(gap), form.isPolynomial, case let normal = names.compactMap({ algebra.form(gap.differentiated(by: $0))?.constant }), normal.count == 3, let value = algebra.form(gap.replacing(Dictionary(uniqueKeysWithValues: zip(names, points[0].place))))?.constant else { continue }
                if !planes.contains(where: { $0.entries == normal && $0.gap == value }) { planes.append((normal, value)) }
            }
        }
        guard planes.count == 1, case let (normal, gap) = planes[0], case let square = normal.reduce(Rational.zero, { $0 + $1 * $1 }), !gap.isZero else { return [] }
        let length = tidy(.sqrt(Expr(square))), size = Expr(gap.magnitude), terms = zip(normal, points[0].place).map { Expr($0) * $1 }
        let whole = algebra.form(.total(terms))?.constant
        var slips: [KnownValue.Slip] = [.init(size / Expr(square), .vectorLength, "Divide by the length of the normal vector. The root is missing below the fraction bar."), .init(size, .vectorLength, "Divide by the length of the normal vector as well, here by $\(length.latex)$.")]
        if let whole, whole.magnitude != gap.magnitude { slips.insert(.init(Expr(whole.magnitude) / length, .missingTerm, "Bring the equation of the plane to the form $\\ldots=0$ first. Its number belongs between the bars as well."), at: 0) }
        if gap.isNegative { slips.append(.init(Expr(gap) / length, .absoluteValue, "A distance is never negative: the bars are missing.")) }
        return [KnownValue(right: size / length, slips: slips, isGuess: true)]
    }
}

private extension Expr {
    /// `d` for `d`, `d_{P}` and `d(P,E)`
    var distanceName: String? { if case .apply(let name, 0, _) = self { return name } else { return name } }
}
