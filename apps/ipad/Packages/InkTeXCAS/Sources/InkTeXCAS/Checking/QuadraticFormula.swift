import Foundation

/// The lines around the quadratic formula: `a = 1, b = -5, c = 6`, `D = 25-24 = 1`, the formula itself, and the sum and product of the two solutions.
extension Judge {
    private struct Quadratic {
        var a: Expr, b: Expr, c: Expr
        var discriminant: Expr { .power(b, 2) - .multiply([4, a, c]) }
        var numbers: [Double] { [a, b, c].map { e in
            var env = Env()
            return e.lanes(&env).v[0]
        } }
    }

    private static let discriminants: Set<String> = ["D", "\\Delta"]
    /// `b^{2}-4ac`
    private static let formula: Expr = .power(.variable("b"), 2) - .multiply([4, .variable("a"), .variable("c")])

    /// The unknown of `kx^{2}-4x+1 = 0`, where the other letter is a parameter. Parameters come first in the alphabet.
    func unknown(_ names: Set<String>) -> String? {
        if names.count == 1 || names.count == 2 && names.contains("x") { return names.count == 1 ? names.first : "x" }
        return names.count == 2 && names.allSatisfy { $0.count == 1 && $0.first!.isLowercase && $0.first!.isASCII } ? names.max() : nil
    }

    /// The quadratic equations on the way to the solutions, or the inequality whose boundary is looked for, the latest first.
    private func quadratics() -> [Quadratic] {
        var result: [Quadratic] = []
        for strand in [state.claim].compactMap({ $0 }) + state.trail.claims.reversed() {
            guard let chain = strand.written.chain, chain.isEquation || chain.exprs.count == 2 && chain.relations[0].isInequality, chain.solvedName == nil, !chain.exprs.contains(where: \.hasPlusMinus) else { continue }
            guard let x = unknown(chain.variables), let f = algebra.form(chain.exprs[0] - chain.exprs[1]) else { continue }
            let c = f.top.coefficients(in: algebra.atom(.variable(x))).map(algebra.expr)
            guard c.count == 3, !c.contains(where: { $0.depends(on: x) }) else { continue }
            result.append(Quadratic(a: c[2], b: c[1], c: c[0]))
        }
        return result
    }

    func isDiscriminant(_ e: Expr) -> Bool {
        if let name = e.name { return Self.discriminants.contains(name) }
        return e.variables == ["a", "b", "c"] && Compare.values(e, Self.formula) == .equal
    }

    /// `b^{2}-4ac = 25-24` in the middle of a line. `nil` if nothing here is about a discriminant.
    mutating func discriminantLink(_ left: Expr, _ right: Expr) -> Finding? {
        guard isDiscriminant(left), !right.variables.contains("b") else { return nil }
        return discriminant(right, left)
    }

    /// `value` is what the student has for the discriminant, and `name` how it is called.
    private mutating func discriminant(_ value: Expr, _ name: Expr) -> Finding? {
        let all = quadratics()
        guard let first = all.first, !value.hasPlusMinus else { return nil }
        let own = value.variables, known = first.discriminant.variables
        // D = b^{2}-4ac, or a quarter of it for the short form of the formula
        if !own.isSubset(of: known) {
            guard own.isSubset(of: ["a", "b", "c", "p", "q"]) else { return nil }
            if own == ["a", "b", "c"], Compare.values(value, Self.formula) == .different, Compare.values(value, .quotient(Self.formula, 4)) == .different {
                return .wrong(Mistake(.quadraticFormula, "The discriminant is $b^{2}-4ac$.", weight: 6), correction: name.name.map { $0 + "=b^{2}-4ac" })
            }
            return .silent
        }
        for one in all {
            let right = one.discriminant, squares = [right, .quotient(right, 4), .quotient(right, .power(one.a, 2)), .quotient(right, .multiply([4, .power(one.a, 2)]))]
            if squares.contains(where: { Compare.values($0, value).isEqual }) {
                state.trail.helpers["D"] = Strand(written: value, line: line)
                return .correct()
            }
        }
        if let (n, fault) = misread(), case let d = n[1] * n[1] - 4 * n[0] * n[2], [d, d / 4].contains(where: { abs($0 - number(value)) < 1e-9 * max(1, abs(d)) }) {
            state.trail.helpers["D"] = Strand(written: value, truth: tidy(first.discriminant), fault: fault, line: line)
            return .correct(follows: fault)
        }
        let right = tidy(first.discriminant)
        state.trail.helpers["D"] = Strand(written: value, truth: right, fault: line, line: line)
        let square = Expr.power(first.b, 2), product = tidy(.negative(.multiply([4, first.a, first.c]))), put = tidy(square) + product
        let hint = FormulaLines(x: "x", a: first.a, b: first.b, c: first.c, algebra: algebra).discriminantSlip(value) ?? "Put $a=\(first.a.latex)$, $b=\(first.b.latex)$ and $c=\(first.c.latex)$ into $b^{2}-4ac$ again."
        return .wrong(Mistake(.quadraticFormula, hint, weight: 6), correction: name.latex + "=" + put.latex + (put.latex == right.latex ? "" : "=" + right.latex))
    }

    /// A discriminant that was put in rightly and worked out with a slip: `D = 25-24 = 49`.
    mutating func misjudge(_ name: Expr, _ value: Expr) {
        guard isDiscriminant(name), state.trail.helpers["D"] != nil else { return }
        state.trail.helpers["D"] = Strand(written: value, truth: state.trail.helpers["D"]?.written, fault: line, line: line)
    }

    mutating func quadraticHelper(_ new: Claim, _ x: String, _ step: Step) -> Finding? {
        if let result = newEquation(new) { return result }
        if case .all(let all) = new {
            if let result = coefficients(all.compactMap(\.chain), all.count, x) { return result }
            let found = all.compactMap(\.chain).filter { $0.isEquation }.compactMap { sumsLink($0.exprs[0], $0.exprs[1], $0.exprs[0]) }
            return found.count == all.count ? found.reduce(.silent, Finding.worse) : nil
        }
        guard let chain = new.chain, chain.exprs.count == chain.sides.count, chain.sides.count > 1, let left = chain.left?.expr, !left.depends(on: x) || left.name == x else { return nil }
        let right = chain.exprs[1]
        if isDiscriminant(left) {
            guard chain.relations[0] == .equal else {
                // D > 0
                guard let known = state.trail.helpers["D"], let holds = holds(.chain(chain), at: [["D": Root(value: number(known.written), expr: known.written), "\\Delta": Root(value: number(known.written), expr: known.written)]]) else { return quadratics().isEmpty ? nil : .silent }
                return holds ? .correct(follows: known.fault) : .silent
            }
            return discriminant(right, left)
        }
        // \sqrt{D} = 7
        if case .root(let inner, .number(2)) = left, isDiscriminant(inner), let first = quadratics().first {
            guard right.variables.isEmpty else { return .silent }
            let known = state.trail.helpers["D"] ?? Strand(written: tidy(first.discriminant), line: line)
            return Compare.values(.sqrt(known.written), right.withSign(1)).isEqual ? .correct(follows: known.fault) : nil
        }
        if left.name == x { return formula(right, x) }
        return coefficients([chain], 1, x) ?? sumsLink(left, right, left)
    }

    /// `D = 16-4k` for `kx^{2}-4x+1 = 0`, and then `D = 0`, which is an equation for `k`
    mutating func parameterHelper(_ new: Claim, _ current: Strand<Claim>, _ step: Step) -> Finding? {
        guard let chain = new.chain, chain.exprs.count == 2 else { return nil }
        if chain.isEquation, let result = sumsLink(chain.exprs[0], chain.exprs[1], chain.exprs[0]) { return result }
        guard current.written.variables.count == 2, let x = unknown(current.written.variables), isDiscriminant(chain.exprs[0]) else { return nil }
        if chain.exprs[1].variables.isEmpty {
            guard let known = state.trail.helpers["D"], !known.written.variables.isEmpty else { return nil }
            let condition = Claim.chain(Chain([Side(known.written), Side(chain.exprs[1])], chain.relations))
            begin(condition)
            if let fault = known.fault, let truth = known.truth { state.claim = Strand(written: condition, truth: .chain(Chain([Side(truth), Side(chain.exprs[1])], chain.relations)), fault: fault, line: line) }
            return .silent
        }
        guard chain.isEquation, chain.exprs[1].variables.isSubset(of: current.written.variables.subtracting([x])) else { return nil }
        return quadraticHelper(new, x, step)
    }

    /// `x = \frac{-b\pm\sqrt{b^{2}-4ac}}{2a}`, or with D for the discriminant, or with p and q
    private func formula(_ value: Expr, _ x: String) -> Finding? {
        let names = value.variables
        guard !names.isEmpty, names.isSubset(of: ["a", "b", "c", "p", "q", "D", "\\Delta"]), !quadratics().isEmpty else { return nil }
        let (a, b, p, q) = (Expr.variable("a"), Expr.variable("b"), Expr.variable("p"), Expr.variable("q"))
        let plain = value.replacing(["D": Self.formula, "\\Delta": Self.formula])
        guard value.hasPlusMinus, plain.variables == ["a", "b", "c"] || names == ["p", "q"] else { return .silent }
        let isLetters = names != ["p", "q"]
        let right: Expr = isLetters ? .quotient(.negative(b) + .product([.plusMinus, .sqrt(Self.formula)]), .multiply([2, a])) : .negative(.quotient(p, 2)) + .product([.plusMinus, .sqrt(.power(.quotient(p, 2), 2) - q)])
        guard Compare.values(right, plain) == .different else { return .silent }
        return .wrong(Mistake(.quadraticFormula, "Look the formula up again: every sign and every factor in it counts.", weight: 6), correction: "\(x)=" + (isLetters ? "\\frac{-b\\pm\\sqrt{b^{2}-4ac}}{2a}" : "-\\frac{p}{2}\\pm\\sqrt{\\left(\\frac{p}{2}\\right)^{2}-q}"))
    }

    /// `x_{1} = \frac{b+\sqrt{D}}{2a}` with `D = b^{2}-4ac` further up, or `x = \frac{p}{2}\pm\sqrt{D}` with `D = (\frac{p}{2})^{2}-q`
    func rootsWithDiscriminant(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard let left = chain.left?.expr.name, let x = left.split(separator: "_").first.map(String.init), ["x", "y", "z", "t"].contains(x), chain.exprs.count > 1, case let value = chain.exprs[1], let d = value.variables.first(where: { isDiscriminant(.variable($0)) }), let formula = before.definitions[d],
              !before.known.contains(where: { $0.variables.contains(x) && !$0.variables.isDisjoint(with: ["b", "p"]) }) else { return nil }
        let (a, b, p, q) = (Expr.variable("a"), Expr.variable("b"), Expr.variable("p"), Expr.variable("q")), isShort = formula.variables == ["p", "q"], names: Set<String> = isShort ? ["p", d] : ["a", "b", d]
        guard value.variables == names, Compare.values(formula, isShort ? .power(.quotient(p, 2), 2) - q : Self.formula).isEqual else { return nil }
        func root(_ sign: Expr) -> Expr { isShort ? .negative(.quotient(p, 2)) + .product([sign, .sqrt(.variable(d))]) : .quotient(.negative(b) + .product([sign, .sqrt(.variable(d))]), .multiply([2, a])) }
        let written = value.hasPlusMinus ? [value.withSign(1), value.withSign(-1)] : [value]
        guard !written.allSatisfy({ one in [Expr.one, .negative(.one)].contains { Compare.values(root($0), one).isEqual } }) else { return nil }
        let first = isShort ? "$-\\frac{p}{2}$" : "$-b$"
        let isTurned = written.allSatisfy { one in [Expr.one, .negative(.one)].contains { sign in Compare.values(root(sign).replacing(isShort ? "p" : "b", with: .negative(isShort ? p : b)), one).isEqual } }
        let hint = isTurned ? "The formula starts with \(first), so this has the wrong sign." : !value.contains(where: { $0 == .sqrt(.variable(d)) }) ? "It takes the square root of $\(d)$ here." : "Look the formula up again: every sign and every factor in it counts."
        return .wrong(Mistake(.quadraticFormula, hint, weight: 7), correction: "\(chain.left!.latex)=" + (isShort ? "-\\frac{p}{2}\(value.hasPlusMinus ? "\\pm" : "+")\\sqrt{\(d)}" : "\\frac{-b\(value.hasPlusMinus ? "\\pm" : "+")\\sqrt{\(d)}}{2a}"))
    }

    /// `a = 1, b = -5, c = 6`
    private mutating func coefficients(_ chains: [Chain], _ count: Int, _ x: String) -> Finding? {
        let letters: Set<String> = ["a", "b", "c", "p", "q"]
        // Below p^{2}+7p+6 = 0 the letters q and p are unknowns.
        guard chains.count == count, !letters.contains(x), chains.allSatisfy({ $0.solvedName.map(letters.contains) == true && $0.exprs[1].variables.isEmpty && !$0.exprs[1].hasPlusMinus }), let one = quadratics().first, one.numbers.allSatisfy(\.isFinite) else { return nil }
        var values = state.trail.helpers.filter { letters.contains($0.key) }.mapValues { number($0.written) }
        for chain in chains { values[chain.solvedName!] = number(chain.exprs[1]) }
        let isShort = values["p"] != nil || values["q"] != nil
        let right = isShort ? ["p": one.numbers[1] / one.numbers[0], "q": one.numbers[2] / one.numbers[0]] : ["a": one.numbers[0], "b": one.numbers[1], "c": one.numbers[2]]
        // The other side may have been chosen for zero, or a common factor divided out.
        let scale = isShort ? 1 : values["a"].map { $0 / one.numbers[0] } ?? 1
        guard scale != 0 else { return nil }
        let off = values.filter { name, value in right[name].map { abs(value - $0 * scale) > 1e-7 * max(1, abs(value)) } ?? true }
        // p = 6, q = 4 for 2x^{2}+6x+4 = 0
        if isShort, values.count == 2, let p = values["p"], let q = values["q"], one.numbers[0] != 1, p != 0, q != 0, abs(p - one.numbers[1]) < 1e-9, abs(q - one.numbers[2]) < 1e-9 {
            for chain in chains { state.trail.helpers[chain.solvedName!] = Strand(written: chain.exprs[1], fault: line, line: line) }
            let right = [("p", one.b), ("q", one.c)].map { "\($0)=\(tidy(.quotient($1, one.a)).latex)" }.joined(separator: ",\\ ")
            return .wrong(Mistake(.quadraticFormula, "The formula with $p$ and $q$ needs $\(x)^{2}$ without a factor. Divide the equation by $\(one.a.latex)$ first.", weight: 6), correction: right)
        }
        // Other letters with the same names, such as the sides of a triangle, have other sizes as well.
        guard off.allSatisfy({ name, value in right[name].map { abs(abs(value) - abs($0 * scale)) <= 1e-7 * max(1, abs(value)) } ?? false }) else { return nil }
        for chain in chains { state.trail.helpers[chain.solvedName!] = Strand(written: chain.exprs[1], line: line) }
        guard let (name, _) = off.min(by: { $0.key < $1.key }), values.count == right.count else { return .silent }
        for name in off.keys { state.trail.helpers[name]?.fault = line }
        let e = isShort ? tidy(.quotient(name == "p" ? one.b : one.c, one.a)) : tidy(.multiply([Expr(Int(clamped: scale.rounded())), name == "a" ? one.a : name == "b" ? one.b : one.c]))
        return .wrong(Mistake(.wrongSign, "The sign belongs to the number, once everything is on one side. Check $\(name)$.", weight: 6), correction: "\(name)=\(e.latex)")
    }

    /// The coefficients with the signs that the student gave them, if one of them is wrong.
    private func misread() -> (numbers: [Double], fault: Int)? {
        let helpers = state.trail.helpers
        for names in [["a", "b", "c"], ["p", "q"]] {
            let all = names.compactMap { helpers[$0] }
            guard all.count == names.count, let fault = all.compactMap(\.fault).min() else { continue }
            return ((names.count == 2 ? [1] : []) + all.map { number($0.written) }, fault)
        }
        return nil
    }

    /// Values that belong to the discriminant, or to the sum and product of the solutions, as the student has them, although that is wrong.
    mutating func estimated(_ new: Claim) -> Finding? {
        let helpers = state.trail.helpers
        let misread = misread()
        guard let one = quadratics().first, let fault = misread?.fault ?? helpers["D"]?.fault ?? helpers["+"]?.fault ?? helpers["\\cdot"]?.fault, let current = state.claim, let x = single(current.written) else { return nil }
        var n = misread?.numbers ?? one.numbers, d = helpers["D"].map { number($0.written) } ?? 0
        if misread != nil, helpers["D"] == nil { d = n[1] * n[1] - 4 * n[0] * n[2] } else if misread == nil, helpers["D"]?.fault == nil {
            n = [1, helpers["+"].map { -number($0.written) } ?? n[1] / n[0], helpers["\\cdot"].map { number($0.written) } ?? n[2] / n[0]]
            d = n[1] * n[1] - 4 * n[2]
        }
        guard d.isFinite, n.allSatisfy(\.isFinite) else { return nil }
        if new == .noSolution { return d < 0 ? .correct(follows: fault) : nil }
        guard case .values(x, let values) = target(new).asValues else { return nil }
        let roots = [1.0, -1].map { sign in (Complex(-n[1]) + Complex(sign) * Complex.power(Complex(d), Complex(0.5))) / Complex(2 * n[0]) }
        let written = values.flatMap { value in (value.hasPlusMinus ? [1.0, -1] : [1]).map { value.complex([:], sign: $0) } }
        guard !written.isEmpty, written.allSatisfy({ z in roots.contains { Solver.isNear($0, z) } }) else { return nil }
        advance(new, Strand(written: current.written, truth: current.truth ?? current.written, fault: fault, line: current.line))
        return .correct(follows: fault)
    }
}
