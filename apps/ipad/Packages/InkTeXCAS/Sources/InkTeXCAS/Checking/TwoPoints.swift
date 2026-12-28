import Foundation

/// A point on the page, with a name or without one
struct Spot: Equatable {
    var name: String?
    var place: [Expr]
}

/// Slope, distance and midpoint are settled by the points on the page.
extension Judge {
    /// Notes `P(1|2)`, `P = (1, 2)` and `(1, 2)`, and `y = x^{2}` for the points on it.
    mutating func noteSpots(_ claim: Claim) {
        if let chain = claim.chain, chain.isEquation, chain.exprs.count == 2, chain.solvedName == nil, chain.variables == ["x", "y"] { state.conic = chain }
        for chain in claim.chains where chain.solvedName == "y" && state.graphs.count < 4 {
            guard let body = chain.right?.expr, body.variables == ["x"], !body.usesCalculus, !body.hasUnknownFunction, !body.hasPlusMinus, !state.graphs.contains(where: { Compare.values($0, body).isEqual }) else { continue }
            state.graphs.append(body)
        }
        for chain in claim.chains where chain.sides.count < 3 && chain.relations.allSatisfy({ $0 == .equal }) {
            guard case .matrix(let rows)? = chain.right?.expr ?? chain.left?.expr, (2...3).contains(rows.count), rows.allSatisfy({ $0.count == 1 && $0[0].variables.isEmpty && !$0[0].hasPlusMinus }) else { continue }
            let name = chain.sides.count == 2 ? chain.left?.expr.name : nil
            guard chain.sides.count == 1 || name?.first?.isUppercase == true else { continue }
            let spot = Spot(name: name, place: rows.map { $0[0] })
            state.spots = state.spots.filter { $0.name != name || name == nil && $0 != spot }.suffix(5) + [spot]
        }
    }

    /// The points on the page, also those given as `x_{1} = 1, y_{1} = 2`.
    private func spots(_ before: Derivation) -> [Spot] {
        let values = before.scope.values
        let numbered = ["1", "2", "3"].compactMap { i -> Spot? in
            guard let x = values["x_{\(i)}"], let y = values["y_{\(i)}"], x.variables.isEmpty, y.variables.isEmpty else { return nil }
            return Spot(name: nil, place: [x, y] + [values["z_{\(i)}"]].compactMap { $0 })
        }
        return before.spots + numbered.filter { spot in !before.spots.contains { $0.place == spot.place } }
    }

    /// What the line can be for each pair of points: `m = \frac{8-2}{3-1}`, `d = \sqrt{\ldots}`, `M = (\ldots|\ldots)`.
    func betweenPoints(_ chain: Chain, _ first: Expr, _ before: Derivation) -> [KnownValue] {
        // m = f'(1) = 2 is the slope of a tangent.
        guard let left = chain.left?.expr, let build = wanted(left, first), !chain.exprs[1].hasUnknownFunction, !chain.exprs[1].usesCalculus else { return [] }
        let all = spots(before)
        guard all.count > 1 else { return [] }
        // m_{AB}, \overline{AB}
        let ends = left.name.map { ($0.split(separator: "{").last ?? "").filter { $0.isLetter && $0.isUppercase }.map(String.init) } ?? [], named = ends.count == 2 ? all.filter { ends.contains($0.name ?? "") } : []
        let chosen = named.count == 2 ? named : all
        var result: [KnownValue] = []
        for (i, p) in chosen.enumerated() {
            for q in chosen.dropFirst(i + 1) where p.place.count == q.place.count && p != q {
                guard var known = build(p.place, q.place) else { continue }
                if named.count == 2 { known.doubt = Mistake(.coordinates, "Put the coordinates of $\(ends[0])$ and $\(ends[1])$ in again.", weight: 5) }
                // M(5|3) for (1|1) and (4|2). Half the difference may well be some other point.
                if all.count == 2, left.name == "M", chain.sides.count == 2, !(p.place + q.place).contains(where: \.isZero), case .matrix(let rows) = first, rows.allSatisfy({ $0[0].rational != nil }), before.graphs.isEmpty, before.scope.functions.isEmpty {
                    known.slips.removeFirst(2)
                    known.isNamed = true
                }
                result.append(known)
            }
        }
        return result
    }

    /// What the name on the left and the shape of the calculation ask for.
    private func wanted(_ left: Expr, _ first: Expr) -> (([Expr], [Expr]) -> KnownValue?)? {
        if case .quotient(.variable("\\Delta y"), .variable("\\Delta x")) = left { return Self.slope }
        guard let name = left.name else { return nil }
        let (base, index) = Scope.term(name).map { (String($0.base), String($0.index)) } ?? (name, "")
        // m_{n} and m_{\perp} belong to another line.
        guard index.isEmpty || Int(index) != nil || index.count == 2 && index.allSatisfy(\.isUppercase) || index == "s" else { return ["x", "y", "z"].contains(base) && index == "M" ? { Self.half(["x", "y", "z"].firstIndex(of: base)!, $0, $1) } : nil }
        if case .matrix = first { return ["M", "S"].contains(base) ? Self.midpoint : nil }
        if case .root(let inside, .two) = first { return inside.isPlainSum && (name.count == 1 || Int(index) != nil || index.count == 2) ? Self.distance : nil }
        if case .sum(let all) = first, base == "d", all.allSatisfy({ if case .power(_, .two) = $0 { return true } else { return false } }) { return Self.distance }
        guard ["m", "k", "a"].contains(base) else { return base == "d" && first.steps == 0 ? Self.distance : nil }
        // m = f'(1) = 2\cdot 1 is a tangent, m_{2} = -\frac{1}{3} belongs to a right angle.
        guard first.rational == nil else { return Self.slope }
        if case .quotient(let a, let b) = first, a.isPlainSum, b.isPlainSum { return Self.slope } else { return nil }
    }

    private static func slope(_ p: [Expr], _ q: [Expr]) -> KnownValue? {
        guard p.count == 2, p[0].number() != q[0].number() else { return nil }
        let (dx, dy) = (q[0] - p[0], q[1] - p[1]), rule = "$\\frac{y_{2}-y_{1}}{x_{2}-x_{1}}$"
        let turned = "The slope is upside down: the difference of the $y$-values goes on top, \(rule).", mixed = "Subtract $y$ from $y$ on top and $x$ from $x$ below: the slope is \(rule)."
        /// `3-\left(-1\right)` is no `3-1`.
        func added(_ all: [Expr]) -> String {
            guard let e = all.first(where: { $0.number() < 0 }) else { return "The slope compares differences: subtract the coordinates, do not add them." }
            return "Subtracting $\(e.latex)$ means adding $\(e.unsigned.1.latex)$. Write the coordinate in brackets first."
        }
        let above = added([p[1], q[1]]), below = added([p[0], q[0]])
        return KnownValue(right: dy / dx, way: dy / dx, slips: [
            .init(dx / dy, .coordinates, turned),
            .init(.negative(dy / dx), .coordinates, "Take the two points in the same order above and below the fraction bar."),
            .init((p[1] + q[1]) / (p[0] + q[0]), .coordinates, added([p[0], q[0], p[1], q[1]])),
            .init((p[1] + q[1]) / dx, .coordinates, above), .init(.negative((p[1] + q[1]) / dx), .coordinates, above),
            .init(dy / (p[0] + q[0]), .coordinates, below), .init(.negative(dy / (p[0] + q[0])), .coordinates, below),
            .init((q[1] - q[0]) / (p[1] - p[0]), .coordinates, mixed), .init((p[1] - p[0]) / (q[1] - q[0]), .coordinates, mixed),
            .init((q[0] - q[1]) / (p[1] - p[0]), .coordinates, mixed), .init((p[0] - p[1]) / (q[1] - q[0]), .coordinates, mixed)
        ], numbers: p + q + [tidied(dx), tidied(dy)])
    }

    private static func distance(_ p: [Expr], _ q: [Expr]) -> KnownValue? {
        let gaps = zip(p, q).map { $1 - $0 }, squares = gaps.map { Expr.power($0, .two) }, lengths = gaps.map { Expr.function(.abs, $0) }
        let square = "Square each difference before you add them, as in Pythagoras' theorem.", plus = "Pythagoras' theorem adds the squares, also for a distance."
        // \sqrt{(4-2)^{2}+\ldots} for 4 and -2
        let turned = squares.indices.compactMap { i -> KnownValue.Slip? in
            guard let lost = [p[i], q[i]].first(where: { $0.number() < 0 }) else { return nil }
            var all = squares
            all[i] = .power(p[i] + q[i], .two)
            return .init(.sqrt(.total(all)), .coordinates, "Subtracting $\(lost.latex)$ means adding $\(lost.unsigned.1.latex)$. Write the coordinate in brackets first.")
        }
        return KnownValue(right: .sqrt(.total(squares)), way: .sqrt(.total(squares)), slips: turned + [
            .init(.sqrt(.total(zip(p, q).map { .power($0 + $1, .two) })), .coordinates, "The distance is made of the differences of the coordinates: subtract them, do not add them."),
            .init(.sqrt(.total(gaps)), .coordinates, square), .init(.sqrt(.total(lengths)), .coordinates, square),
            .init(.total(squares), .coordinates, "This is the square of the distance: the root is still missing."),
            .init(.sqrt(squares.dropFirst().reduce(squares[0]) { $0 - $1 }), .coordinates, plus), .init(.sqrt(squares.dropFirst().reduce(.negative(squares[0])) { $0 + $1 }), .coordinates, plus)
        ], numbers: p + q + gaps.map(tidied) + squares.map(tidied) + [.two])
    }

    private static let mean = "The midpoint is the mean of the coordinates: add them, then divide by $2$."

    private static func midpoint(_ p: [Expr], _ q: [Expr]) -> KnownValue? {
        func point(_ entry: (Expr, Expr) -> Expr) -> Expr { .matrix(zip(p, q).map { [entry($0, $1)] }) }
        var slips: [KnownValue.Slip] = [.init(point { ($1 - $0) / .two }, .coordinates, mean), .init(point { ($0 - $1) / .two }, .coordinates, mean), .init(point { $0 + $1 }, .coordinates, "Divide each sum by $2$ for the midpoint.")]
        if p.count == 2 { slips.append(.init(.matrix([[(p[0] + p[1]) / .two], [(q[0] + q[1]) / .two]]), .coordinates, "Add the two $x$-values for the first coordinate and the two $y$-values for the second one.")) }
        return KnownValue(right: point { ($0 + $1) / .two }, slips: slips, numbers: p + q + [.two])
    }

    /// `x_{M} = \frac{1+3}{2}`
    private static func half(_ i: Int, _ p: [Expr], _ q: [Expr]) -> KnownValue? {
        guard i < p.count else { return nil }
        let right = (p[i] + q[i]) / .two
        return KnownValue(right: right, way: right, slips: [.init((q[i] - p[i]) / .two, .coordinates, mean), .init((p[i] - q[i]) / .two, .coordinates, mean), .init(p[i] + q[i], .coordinates, "Divide the sum by $2$ for the midpoint.")], numbers: p + q + [.two])
    }

    /// `2` for `3-1`
    private static func tidied(_ e: Expr) -> Expr { e.fractionValue.map { Expr($0) } ?? e }
}

private extension Expr {
    /// `8-2`, `\left(3-1\right)^{2}+6^{2}`
    var isPlainSum: Bool {
        terms.allSatisfy { term in
            switch term.unsigned.1 {
            case .power(let a, let n): return n.rational != nil && a.isPlainSum
            case .sum: return term.unsigned.1.isPlainSum
            case let e: return e.rational != nil
            }
        }
    }
}
