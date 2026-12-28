import Foundation

/// Lines and planes through points of the page: `b` and `y = mx+b`, the slope at a right angle, `x+2y+3z = 7` for a normal vector and a point.
extension Judge {
    /// Two or three coordinates as numbers, only for points with names or without that are no vectors
    private func points(_ before: Derivation, _ size: Int) -> [Spot] { before.spots.filter { $0.place.count == size } }

    /// The slope that the student goes on with
    private func slope(_ before: Derivation) -> Expr? {
        guard let m = before.scope.values["m"] ?? before.found["m"], m.variables.isEmpty, m.number().isFinite else { return nil }
        return m
    }

    /// `b = 2-3\cdot 1` for the line with `m = 3` through `(1|2)`
    func intercept(_ chain: Chain, _ before: Derivation) -> [KnownValue] {
        guard let name = chain.left?.expr.name, ["b", "n", "t", "c", "q"].contains(name), let m = slope(before) else { return [] }
        let all = points(before, 2), values = all.map { $0.place[1] - m * $0.place[0] }
        guard let first = values.first, let p = all.first, case let way = p.place[1] - tidy(m) * p.place[0], all.count < 3, values.allSatisfy({ abs($0.number() - first.number()) < 1e-9 }) else { return [] }
        // 2 for m = \frac{7-3}{4-2} = 2
        let shown = m.hasDecimals ? m : tidy(m)
        let slips = all.flatMap { p -> [KnownValue.Slip] in
            let (x, y) = (p.place[0], p.place[1]), title = p.name ?? "the point"
            return [
                .init(y + m * x, .signOnMoving, "Put \(p.name == nil ? title : "$\(title)$") into $y=mx+\(name)$: $\(y.latex)=\(shown.latex)\\cdot \(bracketed(x))+\(name)$. The product changes its sign when it moves to the other side."),
                .init(m * x - y, .wrongSign, "Put \(p.name == nil ? title : "$\(title)$") into $y=mx+\(name)$: $\(y.latex)=\(shown.latex)\\cdot \(bracketed(x))+\(name)$. Check the signs."),
                .init(x - m * y, .coordinates, "The coordinates changed places: put $x=\(x.latex)$ and $y=\(y.latex)$ into $y=mx+\(name)$.")
            ]
        }
        return [KnownValue(right: first, way: way, slips: slips, isGuess: true, isNamed: true)]
    }

    private func bracketed(_ e: Expr) -> String { e.unsigned.isNegative ? "(\(e.latex))" : e.latex }

    /// `m_{\perp} = -\frac{1}{3}` for `y = 3x-1`
    func slopeAtRightAngle(_ chain: Chain, _ before: Derivation) -> [KnownValue] {
        guard let name = chain.left?.expr.name, let (base, index) = Scope.term(name), base == "m" || base == "k", ["\\perp", "n", "N", "\\bot"].contains(index) else { return [] }
        var all = ["\(base)", "\(base)_{t}", "\(base)_{T}", "\(base)_{1}", "\(base)_{g}", "\(base)_{AB}", "\(base)_{PQ}"].compactMap { before.scope.values[$0] ?? before.found[$0] }.filter { $0.variables.isEmpty }
        if all.isEmpty {
            let bodies = [before.slopes.curves["y"] ?? before.scope.values["y"]].compactMap { $0 } + before.scope.functions.values.filter { $0.parameters == ["x"] }.map(\.body)
            all = bodies.count == 1 && bodies[0].variables == ["x"] ? [tidy(bodies[0].differentiated(by: "x"))].filter { $0.variables.isEmpty } : []
        }
        // f'(1) = 5
        if all.isEmpty { all = before.slopes.touches.compactMap(\.slope) }
        guard all.count == 1, let m = all.first, m.number().isFinite, m.number() != 0 else { return [] }
        let hint = "Slopes at a right angle multiply to $-1$: turn $\(m.latex)$ upside down and change its sign."
        return [KnownValue(right: tidy(.negative(.one / m)), slips: [.init(.one / m, .wrongSign, hint), .init(.negative(m), .invertedWrongFraction, hint), .init(m, .wrongSign, hint)], isGuess: index != "\\perp", isNamed: true)]
    }

    /// `3x-1` for `y = 3x-1` and for `y-2 = 3(x-1)`
    private func line(_ chain: Chain) -> Expr? {
        if chain.exprs[0].name == "y" { return chain.exprs[1].variables.isSubset(of: ["x"]) && !chain.exprs[1].usesCalculus ? chain.exprs[1] : nil }
        guard chain.exprs[0].variables == ["y"], chain.exprs[1].variables == ["x"], !chain.exprs[1].usesCalculus, let k = algebra.form(chain.exprs[0].differentiated(by: "y"))?.constant, !k.isZero else { return nil }
        return tidy((chain.exprs[1] - chain.exprs[0].replacing("y", with: .zero)) / Expr(k))
    }

    /// `y = 3x-1` for the line through `(1|2)` and `(3|8)`, or through one of them with `m = 3`
    func lineThroughPoints(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard chain.isEquation, chain.sides.count == 2, chain.exprs.count == 2, let written = line(chain), before.scope.functions.isEmpty, let k = algebra.form(written.differentiated(by: "x"))?.constant, case let all = points(before, 2), !all.isEmpty else { return nil }
        func isOn(_ p: Spot) -> Bool { abs(written.replacing("x", with: p.place[0]).number() - p.place[1].number()) < 1e-9 * max(1, abs(p.place[1].number())) }
        // With m = \frac{3}{4} from above, which was wrong
        if let old = before.ownValues["m"], abs(old.value.number() - k.double) < 1e-9, all.contains(where: isOn) { return .correct(follows: old.line) }
        // Two of the three corners of a triangle, or one with the slope of the height
        let steepness = before.scope.values.filter { $0.key.hasPrefix("m_") && $0.value.variables.isEmpty }.values
        if all.filter(isOn).count > 1 && all.count > 2 || all.contains(where: isOn) && steepness.contains(where: { abs($0.number() - k.double) < 1e-9 }) { return .correct() }
        guard all.count < 3, before.slopes.curves["y"].map({ $0.variables != ["x"] }) ?? true else { return nil }
        let own = slope(before), ends = ["b", "n", "t", "c", "q"].compactMap { before.ownValues[$0] }
        // With b = 1 from above, which was wrong
        if let m = own, let end = ends.last, abs(m.number() - k.double) < 1e-9, abs(written.replacing("x", with: .zero).number() - end.value.number()) < 1e-9 { return .correct(follows: end.line) }
        guard all.count == 2 || own != nil else { return nil }
        if all.allSatisfy(isOn) { return own.map { abs($0.number() - k.double) < 1e-9 } ?? true ? .correct() : nil }
        // With another slope it may be another line.
        let isSteep = all.count == 1 || abs((all[1].place[1] - all[0].place[1]).number() - k.double * (all[1].place[0] - all[0].place[0]).number()) < 1e-9
        guard isSteep, own.map({ abs($0.number() - k.double) < 1e-9 }) ?? true, !written.hasDecimals, let p = all.first(where: { !isOn($0) }), let m = algebra.form(p.place[0]).flatMap({ _ in own ?? Expr(k) }) else { return nil }
        let (x, y) = (p.place[0], p.place[1]), right = tidy(m * .variable("x") + (y - m * x)), title = p.name.map { "$\($0)$" } ?? "the point"
        let value = tidy(written.replacing("x", with: x))
        return .wrong(Mistake(.coordinates, "Check with \(title): for $x=\(x.latex)$ this line gives $y=\(value.latex)$, not $\(y.latex)$.", weight: 7), correction: "y=" + right.latex)
    }

    // MARK: In space

    /// `x+2y+3z = 7` for `\vec{n} = (1, 2, 3)` and `A(1|0|2)`
    func planeFromNormal(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard chain.isEquation, chain.exprs.count == 2, case let all = points(before, 3), !all.isEmpty, let names = [["x", "y", "z"], ["x_{1}", "x_{2}", "x_{3}"]].first(where: { chain.variables.isSubset(of: $0) && chain.variables.count > 1 }),
              let normal = ["\\vec{n}", "n", "\\overrightarrow{n}", "\\mathbf{n}"].lazyCompactMap({ before.scope.values[$0] }).first, case .matrix(let rows)? = try? algebra.value(normal), rows.count == 3, rows[0].count == 1, case let n = rows.compactMap({ $0[0].constant }), n.count == 3 else { return nil }
        let gap = chain.exprs[0] - chain.exprs[1], own = names.compactMap { algebra.form(gap.differentiated(by: $0))?.constant }
        guard own.count == 3, let i = n.firstIndex(where: { !$0.isZero }), let scale = own[i].divided(by: n[i]), !scale.isZero, zip(own, n).allSatisfy({ $0 == scale * $1 }) else { return nil }
        func value(_ e: Expr, _ p: Spot) -> Expr { tidy(e.replacing(Dictionary(uniqueKeysWithValues: zip(names, p.place)))) }
        if all.contains(where: { value(gap, $0).isZero }) { return .correct() }
        guard chain.exprs[1].variables.isEmpty, case let left = value(chain.exprs[0], all[0]), all.allSatisfy({ value(chain.exprs[0], $0) == left }) else { return nil }
        // With d = 6 from above, which was wrong
        let constant = tidy(chain.exprs[1] - chain.exprs[0].replacing(Dictionary(uniqueKeysWithValues: names.map { ($0, .zero) })))
        if let old = ["d", "c"].lazyCompactMap({ before.ownValues[$0] }).first, abs(old.value.number()) == abs(constant.number()) { return .correct(follows: old.line) }
        let title = all[0].name.map { "$\($0)$" } ?? "the point"
        return .wrong(Mistake(.coordinates, "Put \(title) into the left side: this gives $\(left.latex)$, not $\(tidy(chain.exprs[1]).latex)$.", weight: 7), correction: chain.exprs[0].latex + "=" + left.latex)
    }

    /// `d = 2\cdot 1-2+2\cdot 3 = 6` below `2x-y+2z = d` and `P(1|2|3)`
    func constantOfPlane(_ chain: Chain, _ before: Derivation) -> [KnownValue] {
        guard let name = chain.left?.expr.name, name == "d" || name == "c", case let all = points(before, 3), all.count == 1, let plane = before.claim?.written.chain ?? before.scope.values[name].map({ Chain($0, .equal, .variable(name)) }), plane.isEquation, plane.exprs.count == 2 else { return [] }
        guard let names = [["x", "y", "z"], ["x_{1}", "x_{2}", "x_{3}"]].first(where: { plane.variables == Set($0 + [name]) }), case let gap = (plane.exprs[0] - plane.exprs[1]).replacing(Dictionary(uniqueKeysWithValues: zip(names, all[0].place))), let k = algebra.form(gap.differentiated(by: name))?.constant, let rest = algebra.form(gap.replacing(name, with: .zero))?.constant, let right = (-rest).divided(by: k) else { return [] }
        let hint = "Put \(all[0].name.map { "$\($0)$" } ?? "the point") into the equation of the plane and solve it for $\(name)$: check the signs."
        var slips: [KnownValue.Slip] = right.isZero ? [] : [.init(Expr(-right), .wrongSign, hint)]
        // 2+2+6 for 2x-y+2z
        for (x, a) in zip(names, all[0].place) {
            guard let factor = algebra.form((plane.exprs[0] - plane.exprs[1]).differentiated(by: x)), let term = algebra.form(.quotient(.multiply([Expr(factor.constant ?? .zero), a]), Expr(-k)))?.constant, !term.isZero else { continue }
            slips.append(.init(Expr(right - term - term), .wrongSign, "Put \(all[0].name.map { "$\($0)$" } ?? "the point") into the equation of the plane again. Look at the term with $\(x)$ for $\(x)=\(a.latex)$: check its sign."))
        }
        return [KnownValue(right: Expr(right), slips: slips, isNamed: true)]
    }

    /// `\vec{n} = (4, -3, 5)` below `\vec{AB}` and `\vec{AC}`
    func normalVector(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard chain.sides.count == 2, chain.exprs.count == 2, let name = chain.left?.expr.name, ["\\vec{n}", "\\overrightarrow{n}", "\\mathbf{n}"].contains(name), case .matrix = chain.exprs[1] else { return nil }
        func entries(_ e: Expr) -> [Rational]? {
            guard case .matrix(let rows)? = try? algebra.value(e), rows.count == 3, rows[0].count == 1, case let all = rows.compactMap({ $0[0].constant }), all.count == 3 else { return nil }
            return all
        }
        let ways = before.scope.values.filter { $0.key != name && ($0.key.hasPrefix("\\vec{") || $0.key.hasPrefix("\\overrightarrow{")) }.sorted { $0.key < $1.key }.compactMap { name, e in entries(e).map { (name: name, entries: $0) } }
        guard ways.count == 2, let n = entries(chain.exprs[1]), n.contains(where: { !$0.isZero }) else { return nil }
        let (u, v) = (ways[0].entries, ways[1].entries), cross = [(1, 2), (2, 0), (0, 1)].map { (i: Int, j: Int) -> Rational in u[i] * v[j] - u[j] * v[i] }
        guard cross.contains(where: { !$0.isZero }) else { return nil }
        let products = ways.map { way -> Rational in zip(way.entries, n).map { $0 * $1 }.reduce(.zero, +) }
        if products.allSatisfy(\.isZero) { return .correct() }
        // One entry of the cross product is off.
        for sign in [Rational.one, -.one] {
            let off = (0..<3).filter { n[$0] != sign * cross[$0] }
            guard off.count == 1, let i = products.firstIndex(where: { !$0.isZero }) else { continue }
            let right = Expr.matrix(cross.map { [Expr(sign * $0)] })
            return .wrong(Mistake(.crossProduct, "The normal vector has to be at a right angle to $\(ways[i].name)$, but $\(name)\\cdot \(ways[i].name)=\(products[i])$. Check the \(["first", "second", "third"][off[0]]) entry.", weight: 7), correction: name + "=" + right.latex)
        }
        return nil
    }

    /// `\vec{x} = \vec{a}+r\vec{b}` for the line through A and B: the direction leads from one to the other.
    func lineInSpace(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard chain.isEquation, chain.exprs.count == 2, let name = chain.exprs[0].name, ["\\vec{x}", "x", "\\vec{r}", "\\vec{g}", "\\overrightarrow{x}", "\\vec{OX}"].contains(name), case .sum(let terms) = chain.exprs[1], terms.count == 2 else { return nil }
        func column(_ e: Expr) -> [Rational]? {
            guard case .matrix(let rows)? = try? algebra.value(before.scope.resolve(e)), rows[0].count == 1, case let all = rows.compactMap({ $0[0].constant }), all.count == rows.count else { return nil }
            return all
        }
        guard case .product(let factors) = terms[1], factors.count == 2, let t = factors.first(where: { $0.name != nil && column($0) == nil })?.name, let v = factors.first(where: { $0.name != t }), let direction = column(v), let start = column(terms[0]) else { return nil }
        let all = points(before, start.count), places = all.compactMap { p -> [Rational]? in let all = p.place.compactMap { algebra.form($0)?.constant }; return all.count == p.place.count ? all : nil }
        guard places.count == 2, all.count == 2, direction.count == start.count, places[0] != places[1] else { return nil }
        let way = zip(places[1], places[0]).map { $0 - $1 }
        func isAlong(_ a: [Rational], _ b: [Rational]) -> Bool { a.contains { !$0.isZero } && a.indices.allSatisfy { i in a.indices.allSatisfy { a[i] * b[$0] == a[$0] * b[i] } } }
        let off = zip(start, places[0]).map { $0 - $1 }, isOn = off.allSatisfy(\.isZero) || isAlong(off, way)
        if isOn, isAlong(direction, way) { return .correct() }
        // Only a position vector or a sum in place of the difference is certainly a slip.
        guard let i = places.firstIndex(of: start), case let other = places[1 - i], direction == other || direction == zip(start, other).map({ $0 + $1 }) || direction == start else { return nil }
        let (a, b) = (all[i].name ?? "A", all[1 - i].name ?? "B"), right = Expr.matrix(zip(other, start).map { [Expr($0 - $1)] })
        return .wrong(Mistake(.coordinates, "The line runs from $\(a)$ to $\(b)$: its direction is the difference $\\vec{\(a)\(b)}=\\vec{\(b.lowercased())}-\\vec{\(a.lowercased())}$.", weight: 7), correction: chain.left!.latex + "=" + terms[0].latex + "+" + t + right.latex)
    }
}
