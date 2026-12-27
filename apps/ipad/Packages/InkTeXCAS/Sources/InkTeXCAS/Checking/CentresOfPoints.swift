import Foundation

/// Points that others settle: the centre of a triangle, the other end of a segment with its midpoint, and the angle of a line with a known slope.
extension Judge {
    func centres(_ chain: Chain, _ first: Expr, _ before: Derivation) -> [KnownValue] {
        guard let name = chain.left?.expr.name, name.count == 1, name.first!.isUppercase, case .matrix = first, case let spots = before.spots.filter({ $0.name != nil }), !spots.contains(where: { $0.name == name }), spots.allSatisfy({ $0.place.count == spots[0].place.count }) else { return [] }
        func point(_ entry: (Int) -> Expr) -> Expr { .matrix(spots[0].place.indices.map { [tidy(entry($0))] }) }
        // S(\frac{7}{3}|\frac{8}{3})
        if spots.count == 3, ["S", "G"].contains(name), spots.allSatisfy({ $0.name!.count == 1 }), before.graphs.isEmpty, before.scope.functions.isEmpty {
            func sum(_ i: Int) -> Expr { .sum(spots.map { $0.place[i] }) }
            let third = "Three corners share the sum of the coordinates: divide by $3$."
            return [KnownValue(right: point { sum($0) / Expr(3) }, slips: [.init(point { sum($0) / .two }, .coordinates, third), .init(point(sum), .coordinates, third)], isGuess: true, isNamed: true)]
        }
        // B = 2M-A
        guard spots.count == 2, let middle = spots.first(where: { $0.name == "M" }), let end = spots.first(where: { $0.name != "M" }), name != "S", name != "C" else { return [] }
        let hint = "$M$ lies in the middle of $\(end.name!)$ and $\(name)$: go from $M$ as far again as from $\(end.name!)$ to $M$."
        return [KnownValue(right: point { .two * middle.place[$0] - end.place[$0] }, slips: [.init(point { (middle.place[$0] + end.place[$0]) / .two }, .coordinates, hint)], isGuess: true, isNamed: true)]
    }

    /// `\alpha = 36.87^{\circ}` for `m = \frac{3}{4}`
    func slopeAngle(_ chain: Chain, _ first: Expr, _ before: Derivation) -> [KnownValue] {
        guard let name = chain.left?.expr.name, ["\\alpha", "\\varphi"].contains(name), before.spots.count < 3, before.scope.values.keys.allSatisfy({ !["a", "b", "c", "\\vec{a}", "\\vec{b}"].contains($0) }) else { return [] }
        let bodies = before.scope.functions.values.filter { $0.parameters == ["x"] }.map(\.body) + before.graphs
        let slopes = [before.scope.values["m"] ?? before.found["m"]].compactMap { $0 } + (bodies.count == 1 ? [tidy(bodies[0].differentiated(by: "x"))] : [])
        guard let m = slopes.first(where: { $0.variables.isEmpty && $0.number().isFinite }), m.number() != 0 else { return [] }
        let angle = Expr.function(.arctan, m), rule = "$\\tan\(name)=m$"
        return [KnownValue(right: angle, slips: [.init(.function(.arctan, .one / m), .trigValue, "The slope is upside down here: \(rule).")], isGuess: true)] + (m.number() < 0 ? [KnownValue(right: angle + .pi, isGuess: true)] : [])
    }
}
