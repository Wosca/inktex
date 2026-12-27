import Foundation

/// A line or a curve of the page as an equation with x and y.
struct DrawnCurve: Equatable {
    let equation: Chain, line: Int, isWrong: Bool
}

/// Points with names that say on which axis they are: `S_{x}(4|0)` and `S_{y}(0|3)` below `3x+4y = 12`, below a circle, or below two lines.
extension Judge {
    private enum Axis { case x, y }

    /// Keeps the lines and curves of the page. `y = (x-2)^{2}-1` below `y = x^{2}-4x+3` is the same one again.
    mutating func noteCurve(_ claim: Claim, _ finding: Finding) {
        guard let chain = claim.chain, chain.isEquation, chain.exprs.count == 2, chain.variables == ["x", "y"], !chain.exprs.contains(where: { $0.usesCalculus || $0.hasUnknownFunction || $0.hasMatrix || $0.hasPlusMinus }) else { return }
        guard !state.drawn.contains(where: { algebra.form(gap($0.equation) / gap(chain))?.constant != nil }) else { return }
        state.drawn = state.drawn.suffix(3) + [DrawnCurve(equation: chain, line: line, isWrong: finding.rank == 3)]
    }

    private func gap(_ chain: Chain) -> Expr { chain.exprs[0] - chain.exprs[1] }

    /// Whether the point lies on the curve, as far as the digits of its numbers tell.
    private func isOn(_ point: [Expr], _ curve: DrawnCurve) -> Bool {
        let ranges = point.map { e -> [Double] in
            guard case .decimal(_, let places) = e.unsigned.1 else { return [number(e)] }
            let value = number(e), half = 0.5 * pow(10, -Double(places))
            return [value - half, value, value + half]
        }
        let f = gap(curve.equation), values = ranges[0].flatMap { x in ranges[1].map { y in f.number(["x": x, "y": y]) } }
        guard values.allSatisfy(\.isFinite), let low = values.min(), let high = values.max() else { return false }
        return low <= 1e-9 && high >= -1e-9
    }

    private func axis(_ name: String) -> Axis? {
        let plain = name.filter { !"{}_ ".contains($0) }.lowercased(), index = plain.drop { $0.isLetter && $0 != "x" && $0 != "y" }
        if name.hasPrefix("S"), index.first == "x" { return .x }
        if name.hasPrefix("S"), index.first == "y" { return .y }
        return name.first == "N" && plain.dropFirst().allSatisfy(\.isNumber) ? .x : nil
    }

    /// `S_{y}(0|3)` below `3x+4y = 12`
    func pointOfCurve(_ claim: Claim) -> Finding? {
        guard !state.drawn.isEmpty, state.scope.functions.isEmpty else { return nil }
        var worst: Finding?
        for chain in claim.chains {
            guard chain.isEquation, chain.sides.count == 2, let name = chain.exprs[0].name, let axis = axis(name), case .matrix(let rows) = chain.exprs[1], rows.count == 2, rows.allSatisfy({ $0.count == 1 && $0[0].variables.isEmpty && !$0[0].hasPlusMinus }),
                  let finding = check(name, rows.map { $0[0] }, axis) else { return nil }
            worst = worst.map { Finding.worse($0, finding) } ?? finding
        }
        return worst
    }

    private func check(_ name: String, _ point: [Expr], _ axis: Axis) -> Finding? {
        let only = state.drawn.count == 1 ? state.drawn[0].equation : nil, isOnAxis = number(point[axis == .x ? 1 : 0]) == 0
        // A graph y = 2x-6 has its own hints.
        if only?.solvedName == "y" { return isOnAxis && isOn(point, state.drawn[0]) ? .correct(follows: state.drawn[0].isWrong ? state.drawn[0].line : nil) : nil }
        guard isOnAxis else {
            // The numbers changed places, or the name means something else.
            guard only != nil, number(point[axis == .x ? 0 : 1]) == 0, isOn(point.reversed(), state.drawn[0]) else { return .silent }
            return .wrong(Mistake(.coordinates, "The values are swapped: $x$ comes first, then $y$.", weight: 6), correction: "\(Expr.variable(name).latex)\\left(\(point[1].latex),\\ \(point[0].latex)\\right)")
        }
        if let curve = state.drawn.first(where: { isOn(point, $0) }) { return .correct(follows: curve.isWrong ? curve.line : nil) }
        guard let only, !state.drawn[0].isWrong else { return .silent }
        let at = ["x": number(point[0]), "y": number(point[1])], (left, right) = (only.exprs[0], only.exprs[1]), other = right.variables.isEmpty ? right.latex : Difference.text(right.number(at))
        return .wrong(Mistake(.coordinates, "With $x=\(point[0].latex)$ and $y=\(point[1].latex)$, \(left.inline) is $\(Difference.text(left.number(at)))$, not $\(other)$.", weight: 6))
    }
}
