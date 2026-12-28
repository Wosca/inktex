import Foundation

/// What is read off a formula of the page: `m = 2` and `b = 3` for `y = 2x+3`, `a`, `b` and `c` for a parabola, the points of a plane on the axes.
extension Judge {
    func partsOfFormula(_ claim: Claim, _ before: Derivation) -> Finding? {
        let chains = claim.chains
        guard !chains.isEmpty, chains.count < 4, chains.allSatisfy({ $0.isEquation && $0.sides.count == 2 && $0.solvedName != nil }) else { return nil }
        let all = chains.map { ($0.solvedName!, $0.right!.expr) }
        return axisPoints(all, before) ?? partsOfGraph(all, before)
    }

    private func partsOfGraph(_ all: [(name: String, value: Expr)], _ before: Derivation) -> Finding? {
        guard before.scope.functions.count + before.graphs.count == 1, all.allSatisfy({ $0.value.variables.isEmpty && !$0.value.hasPlusMinus && $0.value.fractionValue != nil }) else { return nil }
        let f = before.scope.functions.values.first ?? Scope.Function(parameters: ["x"], body: before.graphs[0])
        guard f.parameters == ["x"], let form = algebra.form(f.body), form.isPolynomial else { return nil }
        let c = form.top.coefficients(in: algebra.atom(.variable(f.parameters[0]))).compactMap { $0.constant.flatMap { k in form.bottom.constant.flatMap { k.divided(by: $0) } } }.map { Expr($0) }
        let names = all.map(\.name), values = all.compactMap(\.value.fractionValue).map { Expr($0) }
        if c.count == 3, names == ["a", "b", "c"], f.body.terms.count > 1, f.body.terms.allSatisfy({ !$0.isProductOfSums }), values != [c[2], c[1], c[0]], zip(values, [c[2], c[1], c[0]]).allSatisfy({ $0 == $1 || $0 == tidy($1.negated) }), let k = (0..<3).first(where: { values[$0] != [c[2], c[1], c[0]][$0] }) {
            return .wrong(Mistake(.wrongSign, "The sign belongs to the number. Check $\(names[k])$.", weight: 6), correction: "\(names[k])=\([c[2], c[1], c[0]][k].latex)")
        }
        guard c.count == 2, before.spots.isEmpty, names[0] == "m" || ["b", "n", "t", "c", "q"].contains(names[0]) && all.count == 1 else { return nil }
        let (slope, height) = (c[1], c[0])
        guard all.count < 3, all.count == 1 || ["b", "n", "t", "c", "q"].contains(names[1]) else { return nil }
        // b = 3 alone may be the end of an interval.
        if names[0] != "m", (before.scope.values["m"] ?? before.found["m"])?.fractionValue.map({ Expr($0) }) != slope { return nil }
        if zip(names, values).allSatisfy({ $1 == ($0 == "m" ? slope : height) }) { return .correct() }
        for (name, value) in zip(names, values) {
            let (right, other) = name == "m" ? (slope, height) : (height, slope)
            // m = -\frac{1}{2} may belong to a line at a right angle.
            guard value != right, name != "m" || value.number() * slope.number() != -1 else { continue }
            let hint: String
            if value == tidy(right.negated) { hint = "The sign belongs to the number. Check $\(name)$." } else if value == other { hint = name == "m" ? "The slope is the number in front of $x$, not the one that stands alone." : "$\(name)$ is the number without $x$, not the one in front of it." } else { continue }
            return .wrong(Mistake(value == other ? .coefficient : .wrongSign, hint, weight: 6), correction: "\(name)=\(right.latex)")
        }
        return nil
    }

    /// `S_{x}(3|0|0)` for `2x-y+3z = 6`
    private func axisPoints(_ all: [(name: String, value: Expr)], _ before: Derivation) -> Finding? {
        let axes = [["S_{x}", "S_{y}", "S_{z}"], ["S_{x_{1}}", "S_{x_{2}}", "S_{x_{3}}"], ["S_{1}", "S_{2}", "S_{3}"]]
        guard let titles = axes.first(where: { $0.contains(all[0].name) }), all.allSatisfy({ titles.contains($0.name) }) else { return nil }
        let planes = ((before.claim?.written.chains ?? []) + before.known.reversed()).filter { $0.isEquation && $0.exprs.count == 2 }
        guard let names = [["x", "y", "z"], ["x_{1}", "x_{2}", "x_{3}"]].first(where: { names in planes.contains { $0.variables == Set(names) } }), let plane = planes.first(where: { $0.variables == Set(names) }), case let gap = plane.exprs[0] - plane.exprs[1] else { return nil }
        for (name, value) in all {
            guard case .matrix(let rows) = value, rows.count == 3, let k = titles.firstIndex(of: name), let factor = algebra.form(gap.differentiated(by: names[k]))?.constant, !factor.isZero, let rest = algebra.form(gap.replacing(Dictionary(uniqueKeysWithValues: names.map { ($0, .zero) })))?.constant, let place = (-rest).divided(by: factor) else { return nil }
            let own = rows.compactMap { $0.first?.fractionValue }
            guard own.count == 3 else { return nil }
            if own[k] == place, own.indices.allSatisfy({ $0 == k || own[$0].isZero }) { continue }
            let right = Expr.matrix(own.indices.map { [Expr($0 == k ? place : .zero)] }), others = names.indices.filter { $0 != k }.map { "\(names[$0])=0" }.joined(separator: ",\\ ")
            let isOnAxis = own.indices.allSatisfy { $0 == k || own[$0].isZero }
            // S_{1}(1|2|2) may be any other point.
            if !isOnAxis, titles[0] == "S_{1}" { return nil }
            let hint = isOnAxis ? "Put $\(others)$ into the equation of the plane and solve it for $\(names[k])$." : "On this axis $\(others)$: only the \(["first", "second", "third"][k]) number is not $0$."
            return .wrong(Mistake(.coordinates, hint, weight: 7), correction: name + "=" + right.latex)
        }
        return .correct()
    }
}
