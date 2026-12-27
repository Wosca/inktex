import Foundation

/// The numbers in a formula that a point of the curve settles: `k = 16` in `y = \frac{k}{x}` for `P(2|8)`, `y = a(x-2)^{2}-1` for `S(2|-1)`.
extension Judge {
    /// The formula for `y` or for the only function, with `x` and one more letter
    private func curve(with letter: String, _ before: Derivation) -> (title: String, body: Expr)? {
        var all = [before.slopes.curves["y"] ?? before.scope.values["y"]].compactMap { $0 }.map { ("y", $0) }
        all += before.scope.functions.filter { $0.value.parameters == ["x"] }.map { ("\($0.key)(x)", $0.value.body) }
        let known = before.scope.values.filter { $0.value.variables.isEmpty && $0.key != letter }
        let open = all.map { ($0.0, $0.1.replacing(known)) }.filter { $0.1.variables == ["x", letter] && !$0.1.usesCalculus && !$0.1.hasUnknownFunction }
        return open.count == 1 ? open[0] : nil
    }

    /// `k = 2\cdot 8 = 16`
    func openNumber(_ chain: Chain, _ before: Derivation) -> [KnownValue] {
        let spots = before.spots.filter { $0.place.count == 2 }
        guard spots.count == 1, let name = chain.left?.expr.name, name.count == 1, name != "x", name != "y", let (title, body) = curve(with: name, before) else { return [] }
        let (x, y) = (spots[0].place[0], spots[0].place[1]), put = body.replacing("x", with: x)
        guard let factor = algebra.form(put.differentiated(by: name))?.constant, !factor.isZero, let rest = algebra.form(put.replacing(name, with: .zero))?.constant, let height = algebra.form(y)?.constant, let right = (height - rest).divided(by: factor) else { return [] }
        let hint = "Put $\(spots[0].name ?? "x=\(x.latex)")$ into $\(title)=\(body.latex)$: this gives $\(y.latex)=\(put.latex)$. Solve that for $\(name)$."
        let gap = height - rest, others = [gap * factor, factor.divided(by: gap), gap - factor, (height + rest).divided(by: factor), height.divided(by: factor)].compactMap { $0 }.filter { $0 != right }
        return [KnownValue(right: Expr(right), slips: others.map { .init(Expr($0), .substitution, hint) })]
    }

    /// `x_{S} = -\frac{b}{2a}` and `y_{S}` for the only function of the page, if that is a parabola
    func partsOfVertex(_ chain: Chain, _ before: Derivation) -> [KnownValue] {
        guard let name = chain.left?.expr.name, let (base, index) = Scope.term(name), ["S", "s", "SP", "max", "min", "\\max", "\\min"].contains(index), let (title, f) = before.scope.functions.first ?? before.graphs.first.map({ ("y", Scope.Function(parameters: ["x"], body: $0)) }), before.scope.functions.count + before.graphs.count == 1, f.parameters.count == 1, let form = algebra.form(f.body), form.isPolynomial else { return [] }
        let c = form.top.coefficients(in: algebra.atom(.variable(f.parameters[0]))).map { $0.constant.flatMap { k in form.bottom.constant.flatMap { k.divided(by: $0) } }.map { Expr($0) } }
        guard c.count == 3, let zero = c[0], let b = c[1], let a = c[2] else { return [] }
        let x = tidy(.quotient(b.negated, .two * a)), rule = "$\(name)=-\\frac{b}{2a}$ with $a=\(a.latex)$ and $b=\(b.latex)$"
        func height(_ x: Expr) -> Expr { f.body.replacing(f.parameters[0], with: x) }
        // h_{max} only for a parabola that is open below
        guard index.lowercased().hasPrefix("s") || index.contains("max") == (a.number() < 0) else { return [] }
        guard base == f.parameters[0] || base == "y" || base == title else { return [] }
        if base == f.parameters[0] {
            guard !b.isZero else { return [KnownValue(right: x)] }
            return [KnownValue(right: x, slips: [.init(x.negated, .wrongSign, "Check the sign: \(rule)."), .init(b.negated / a, .coefficient, "The $2$ below is missing: \(rule)."), .init(b.negated / .two, .coefficient, "Divide by $a$ as well: \(rule)."), .init(b.negated / .two * a, .invertedWrongFraction, "The $a$ belongs below: \(rule).")], isNamed: true)]
        }
        let start = f.parameters[0] + name.dropFirst(base.count), own = before.scope.values[start].flatMap { $0.variables.isEmpty && $0.number().isFinite ? $0 : nil }
        if let own, abs(own.number() - x.number()) > 1e-9 { return [KnownValue(right: tidy(height(own)), fault: before.ownValues[start]?.line)] }
        return [KnownValue(right: tidy(height(x)), slips: [.init(zero, .substitution, "This is the height at $\(f.parameters[0])=0$. For the vertex put its own $\(f.parameters[0])$ into $\(title == "y" ? "y=" + f.body.latex : "\(title)(\(f.parameters[0]))")$.")])]
    }

    /// `y = a(x-2)^{2}-1` below the vertex `S(2|-1)`
    func vertexForm(_ chain: Chain, _ before: Derivation) -> Finding? {
        let spots = before.spots.filter { $0.place.count == 2 }, tops = spots.filter { ["S", "V", "SP"].contains($0.name) }
        guard chain.isEquation, chain.exprs.count == 2, chain.sides.count == 2, tops.count == 1, let name = tops[0].name, case let body = chain.exprs[1], body.depends(on: "x"), body.variables.count < 3 else { return nil }
        switch chain.exprs[0] {
        case .variable("y"), .apply(_, 0, [.variable("x")]): break
        default: return nil
        }
        guard case let moving = body.terms.filter({ $0.depends(on: "x") }), moving.count == 1, let square = moving[0].unsigned.1.factors.first(where: { $0.depends(on: "x") }), case .power(let base, .two) = square, moving[0].unsigned.1.factors.filter({ $0.depends(on: "x") }).count == 1,
              let k = algebra.form(base.differentiated(by: "x"))?.constant, let start = algebra.form(base.replacing("x", with: .zero))?.constant, let u = (-start).divided(by: k), let w = algebra.form(.total(body.terms.filter { !$0.depends(on: "x") }))?.constant, let p = algebra.form(tops[0].place[0])?.constant, let q = algebra.form(tops[0].place[1])?.constant else { return nil }
        if u == p, w == q {
            if body.variables != ["x"] { return .correct() }
            // The factor in front is right if another point fits as well.
            let others = spots.filter { $0 != tops[0] && $0.name != nil }
            return !others.isEmpty && others.allSatisfy { Compare.values(body.replacing("x", with: $0.place[0]), $0.place[1]).isEqual } ? .correct() : nil
        }
        // The same brackets as further up, which were wrong
        let title = chain.exprs[0].name ?? { if case .apply(let f, _, _) = chain.exprs[0] { return f } else { return "" } }()
        if let old = before.ownValues[title], old.value.contains(where: { $0 == square }), Compare.values(old.value.replacing("x", with: Expr(u)), Expr(w)).isEqual { return .correct(follows: old.line) }
        let factors = moving[0].unsigned.1.factors.filter { !$0.depends(on: "x") }, turned = Expr.power(.total([.variable("x"), Expr(-p)]), .two)
        let right = Expr.total([moving[0].unsigned.isNegative ? .negative(factors.isEmpty ? turned : .multiply(factors + [turned])) : factors.isEmpty ? turned : .multiply(factors + [turned])] + (q.isZero ? [] : [Expr(q)]))
        let hint: String
        if w == q, u == -p { hint = "$\(square.latex)$ is zero for $x=\(u)$, but $\(name)$ lies at $x=\(p)$. Check the sign in the brackets." }
        else if u == p, w == -q { hint = "For $x=\(p)$ this gives $y=\(w)$, but $\(name)$ has the height $\(q)$. Check the last sign." }
        else if u.magnitude == q.magnitude, w.magnitude == p.magnitude, p.magnitude != q.magnitude { hint = "The coordinates of $\(name)$ changed places: $\(p)$ belongs into the brackets, and $\(q)$ is the height." }
        else { return nil }
        return .wrong(Mistake(.coordinates, hint, weight: 7), correction: chain.left!.latex + "=" + right.latex)
    }
}
