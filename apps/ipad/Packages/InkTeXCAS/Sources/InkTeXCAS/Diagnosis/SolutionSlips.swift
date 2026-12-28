import Foundation

/// Slips in reading the solutions off an equation in one unknown.
extension EquationDiagnosis {
    func solutions(_ search: Search) {
        guard let x = search.name else { return }
        guard search.left.variables.union(search.right.variables) == [x] else { return formula(x, search) }
        let written = search.values.flatMap { value in (value.hasPlusMinus ? [1, -1] : [1]).map { value.branch($0) } }
        let all = written.map { Value(expr: $0, number: Self.number($0)) }
        guard !all.isEmpty, all.allSatisfy(\.number.isFinite) else { return }
        let wrong = all.filter { Solver.holds(search.left, search.right, x, $0.number, error: $0.error) != true }
        guard let first = wrong.first else { return }
        if let value = wrong.lazyCompactMap({ v in undefined(Root(value: v.number, expr: v.expr), x, search) }).first { search.note(value, 0, nil) }
        fromFactors(x, all, wrong, search)
        for (product, value) in [(search.left, search.right), (search.right, search.left)] { taken(product, value, x, wrong, search) }
        quadratic(x, all, wrong, search)
        inner(x, all, search)
        if all.count > 1 || all.count == 1 && search.values[0].hasPlusMinus { oneCase(x, all, first, search) }
    }

    struct Value {
        let expr: Expr, number: Double
        var error: Double { expr.hasDecimals ? 0.5 * pow(10, -Double(expr.decimalPlaces)) : 0 }
    }

    static func number(_ e: Expr) -> Double {
        var env = Env()
        return e.lanes(&env).v[0]
    }

    private func isRoot(_ e: Expr, _ value: Expr, _ x: String, _ number: Double) -> Bool { Solver.holds(e, value, x, number) == true }

    // MARK: No solution at all

    private func undefined(_ root: Root, _ x: String, _ search: Search) -> Mistake? {
        Self.undefined(root, x, [search.left, search.right]).map { Mistake(.extraneousSolution, $0, weight: 8) }
    }

    /// Why an expression has no value there: `x = 2` in `\frac{1}{x-2}`.
    static func undefined(_ root: Root, _ x: String, _ all: [Expr]) -> String? {
        let at = "$\(x)=\(root.expr.latex)$"
        func value(_ e: Expr) -> Double {
            var env = Env()
            env.push(x, Lanes(root.value))
            return e.lanes(&env).v[0]
        }
        func walk(_ e: Expr) -> String? {
            for child in e.children { if let found = walk(child) { return found } }
            switch e {
            case .quotient(_, let b) where b.depends(on: x) && abs(value(b)) < 1e-9: return "\(at) makes the denominator \(b.inline) zero, so it is not a solution."
            case .root(let a, let n) where a.depends(on: x) && n.int.map({ $0 % 2 == 0 }) == true && value(a) < -1e-9: return "\(at) puts a negative number under the root \(e.inline), so it is not a solution."
            case .function(let name, let a) where (name == .ln || name == .log) && a.depends(on: x) && value(a) < 1e-9: return "\(at) is outside the domain of \(e.inline), so it is not a solution."
            case .function(.tan, let a) where a.depends(on: x) && abs(cos(value(a))) < 1e-9: return "\(at) is outside the domain of \(e.inline), so it is not a solution."
            case .log(_, let a) where a.depends(on: x) && value(a) < 1e-9: return "\(at) is outside the domain of \(e.inline), so it is not a solution."
            default: return nil
            }
        }
        return all.lazyCompactMap(walk).first
    }

    /// `\sqrt{x} = -3`, `x^{2} = -9`, `e^{x} = -1`
    func impossible(_ search: Search) {
        let names = search.left.variables.union(search.right.variables)
        guard names.count == 1, let x = names.first, search.name == nil || search.name == x, let path = Isolation(search.left, search.right, for: x, algebra) else { return }
        for (step, right) in zip(path.steps, path.rights) {
            guard let bound = step.bound else { continue }
            let value = Self.number(right)
            guard value < 0 || step.isPositive && value == 0 else { continue }
            // (x-1)^{2} = -4 \to x-1 = \pm 2
            if let new = search.open, form(new.exprs[0]) != form(step.after) || !new.exprs[1].variables.isEmpty { continue }
            search.note(Mistake(.noSolution, "\(bound), so \(Self.equation([search.left, search.right].contains(step.before) ? step.before : algebra.neat(step.before), algebra.neat(right))) has no real solution.", weight: 9), 3, nil, written: "\\text{no solution}")
            return
        }
    }

    /// `x = 4 \text{ or } x = 9` for `x^{4}-13x^{2}+36 = 0`: these are the values of `x^{2}`.
    private func inner(_ x: String, _ all: [Value], _ search: Search) {
        guard (search.left.terms + search.right.terms).filter({ $0.depends(on: x) }).count > 1 else { return }
        var found: Set<Expr> = []
        for side in [search.left, search.right] {
            side.visit { e in
                switch e {
                case .power(let base, let n) where base.depends(on: x) ? n.int ?? 0 > 1 : n.depends(on: x): found.insert(e)
                case .root(let u, _), .function(_, let u), .log(_, let u): if u.depends(on: x) { found.insert(e) }
                default: break
                }
            }
        }
        let powers = Solver(algebra: algebra).polynomial(Chain(search.left, .equal, search.right), x)
        for u in found.sorted(by: { ($0.size(), $0.latex) < ($1.size(), $1.latex) }).prefix(4) where budget.check() {
            // 4 below x^{2}-5x+6 = 0 is the square of a solution, but nobody solves this for x^{2}.
            if all.count == 1, case .power(_, let n) = u, let n = n.int, let powers, powers.indices.contains(where: { $0 % n > 0 && abs(powers[$0]) > 1e-12 }) { continue }
            let values = all.map { value in Isolation(u, value.expr, for: x, algebra)?.rights.last.map { Self.number($0.branch(1)) } }
            guard values.allSatisfy({ $0.map { $0.isFinite && isRoot(search.left, search.right, x, $0) } ?? false }) else { continue }
            let names = all.map(\.expr.inline)
            return search.note(Mistake(.wrongInverse, (names.count == 1 ? "\(names[0]) is a value" : names.dropLast().joined(separator: ", ") + " and \(names[names.count - 1]) are the values") + " of \(u.inline), not yet of \(Expr.variable(x).inline).", weight: 8), 1, nil)
        }
    }

    // MARK: Products

    /// `(2x-1)(x+3) = 0`: which factor a wrong value was read from.
    private func fromFactors(_ x: String, _ all: [Value], _ wrong: [Value], _ search: Search) {
        guard search.left.isZero != search.right.isZero else { return }
        let product = search.left.isZero ? search.right : search.left
        var factors: [(base: Expr, isPower: Bool)] = []
        for f in product.unsigned.1.factors where f.depends(on: x) {
            if case .power(let base, let n) = f, n.int ?? 0 > 1 { factors.append((base, true)) } else { factors.append((f, false)) }
        }
        guard factors.count > 1 || factors.first?.isPower == true else { return }
        for value in wrong {
            let v = value.number
            for (f, isPower) in factors {
                guard case .sum = f, let c = form(f)?.top.coefficients(in: algebra.atom(.variable(x))).map(\.constant) else { continue }
                // x = 4 or x = \pm 2 from x^{2}-4 or x^{2}+4
                if c.count == 3, c[1]?.isZero == true, let b = c[0]?.double, let a = c[2]?.double, b != 0 {
                    let square = Expr.multiply([algebra.number(c[2]!), .power(.variable(x), .two)])
                    if b * a > 0, abs(v * v - b / a) < 1e-9 { search.note(Mistake(.noSolution, "\(f.inline) is never zero, because a square is never negative.", weight: 8), 0, nil)
                    } else if a == 1, abs(v + b) < 1e-9 { search.note(Mistake(.zeroProduct, "\(Self.equation(f, .zero)) gives $\(square.latex)=\(algebra.number(-c[0]!).latex)$. Now take the root as well.", weight: 8), 0, nil) }
                    continue
                }
                guard c.count == 2, let b = c[0]?.double, let a = c[1]?.double else { continue }
                let zero = Self.equation(f, .zero), start = "$\(x)=\(value.expr.latex)$ does not make \(f.inline) zero."
                let lead = Expr.multiply([algebra.number(c[1]!), .variable(x)]), partner = "$\(lead.latex)=\(algebra.number(-c[0]!).latex)$"
                if abs(v - b / a) < 1e-9 {
                    if isPower, all.contains(where: { isRoot(f, .zero, x, $0.number) }) {
                        search.note(Mistake(.missingPlusMinus, "\(Self.equation(product, .zero)) only if \(zero). That gives one solution, there is no $\\pm$ here.", weight: 8), 0, nil)
                    } else { search.note(Mistake(.zeroProduct, "\(start) Solve \(zero): the sign turns around.", weight: 8), 0, nil) }
                } else if abs(a) != 1, abs(v + b) < 1e-9 { search.note(Mistake(.zeroProduct, "\(zero) gives \(partner). Now divide by \(algebra.number(c[1]!).inline) as well.", weight: 8), 0, nil)
                } else if abs(a) != 1, abs(v - b) < 1e-9 { search.note(Mistake(.zeroProduct, "\(start) Solve \(zero): the sign turns around, and then divide by \(algebra.number(c[1]!).inline).", weight: 8), 0, nil)
                } else if b != 0, abs(v + a / b) < 1e-9 { search.note(Mistake(.wrongInverse, "The fraction is upside down: \(zero) gives \(partner), so divide by \(algebra.number(c[1]!).inline).", weight: 8), 0, nil) }
            }
        }
    }

    /// `(x-2)(x-3) = 6` taken apart as if there were a zero.
    private func taken(_ product: Expr, _ value: Expr, _ x: String, _ wrong: [Value], _ search: Search) {
        let parts = product.factors.filter { $0.depends(on: x) }
        guard parts.count > 1, value.variables.isEmpty, !value.isZero, wrong.allSatisfy({ v in parts.contains { isRoot($0, value, x, v.number) || isRoot($0, .zero, x, v.number) } }) else { return }
        search.note(Self.notZero(value), 0, nil)
    }

    /// `x = \pm 4` or `x = \pm\sqrt{3}` for `x^{2} = 9`: squared again it shows. Nobody needs the formula with the discriminant here.
    private func squared(_ value: Expr, _ x: String, _ search: Search) -> String? {
        let sides = search.right.depends(on: x) ? (search.right, search.left) : (search.left, search.right)
        guard value.hasPlusMinus || search.values.count == 2 && tidy(search.values[0] + search.values[1]).isZero, sides.1.variables.isEmpty, case let size = value.withSign(1).unsigned.1,
              !size.contains(where: { if case .sum = $0 { return true } else if case .quotient(let a, _) = $0 { return a.contains { if case .root = $0 { return true } else { return false } } } else { return false } }) else { return nil }
        let whole = sides.0.replacing(x, with: size), result = tidy(whole)
        // 2.7 for \sqrt{7} is only rounded in a wrong way.
        guard result.rational != nil, whole.latex != result.latex, !size.hasDecimals || solver.solve(search.left, search.right, for: x).roots.first?.expr.rational != nil else { return nil }
        return "Put it in to check: \(whole.inline) is \(result.inline), not \(sides.1.inline)."
    }

    static func notZero(_ value: Expr) -> Mistake { Mistake(.zeroProduct, "Splitting a product into factors only works if the other side is $0$. Here it is \(value.inline).", weight: 9) }

    // MARK: Quadratic equations

    private func quadratic(_ x: String, _ all: [Value], _ wrong: [Value], _ search: Search) {
        let c = solver.solve(search.left, search.right, for: x).coefficients
        guard c.count == 3, let f = form(search.left - search.right), f.isPolynomial else { return }
        let (a, b, k) = (c[2], c[1], c[0]), d = b * b - 4 * a * k
        let p = f.top.coefficients(in: algebra.atom(.variable(x))).map(algebra.expr)
        // Nobody needs the formula for (x+4)^{2} = 25.
        guard p.count == 3, b == 0 || Isolation(search.left, search.right, for: x, algebra) == nil else { return }
        if b == 0, d > 0, let value = search.values.first, let hint = squared(value, x, search) { return search.note(Mistake(.differentSolution, hint, weight: 5), 0, nil) }
        let formula = "$x=\\frac{-b\\pm\\sqrt{b^{2}-4ac}}{2a}$", names = "with $a=\(p[2].latex)$, $b=\(p[1].latex)$, $c=\(p[0].latex)$"
        let isFormula = search.values.contains { value in
            value.contains { if case .root = $0 { return true } else { return false } } || value.hasPlusMinus && value.contains { if case .sum = $0 { return true } else { return false } }
        }
        // Two answers at once come from the formula. One may have been guessed, and some slip always fits it.
        let isWorkedOut = isFormula || search.values.contains { $0.contains { if case .sum = $0 { return true } else { return false } } }
        // Nor for x(x+0.5) = 0.
        let isFactored = zip([search.left, search.right], [search.right, search.left]).contains { product, zero in zero.isZero && product.factors.filter { $0.depends(on: x) }.count > 1 }
        let weight = isFactored && !isFormula ? 0 : all.count > 1 ? isFormula ? 9 : 7 : isWorkedOut ? 6 : 0
        // The formula with the numbers put in rightly. Without real solutions it leads nowhere.
        let lines = FormulaLines(x: x, a: p[2], b: p[1], c: p[0], algebra: algebra), value = search.values.count == 1 ? search.values[0] : nil
        let right = d < 0 ? nil : value.flatMap(lines.long).map { Chain(.variable(x), .equal, $0) }
        if let (mistake, line) = value.flatMap(lines.short) { search.note(mistake, 0, d < 0 ? nil : line.map { Chain(.variable(x), .equal, $0) }) }
        func test(_ centre: Double, _ size: Double, _ kind: MistakeKind, _ hint: String, _ weight: Int = weight) {
            guard weight > 0, centre.isFinite, size.isFinite else { return }
            func isNear(_ a: Double, _ w: Value) -> Bool { abs(a - w.number) <= w.error + 1e-7 * max(1, abs(w.number)) }
            let both = [centre - size, centre + size], isAll = all.allSatisfy { w in both.contains { isNear($0, w) } } && (all.count == 1 || both.allSatisfy { v in all.contains { isNear(v, $0) } })
            if isAll { search.note(Mistake(kind, hint, weight: weight), 0, right) }
        }
        let twice = tidy(.multiply([2, p[2]])).inline, belongs = "The denominator $2a$ belongs under all of $-b\\pm\\sqrt{b^{2}-4ac}$"
        if d >= 0, b != 0 {
            let r = d.squareRoot()
            // Both signs are off: only the start of the formula can do that.
            if all.count > 1 { test(b / (2 * a), r / (2 * a), .quadraticFormula, "The formula \(formula) starts with $-b$. Here $b=\(p[1].latex)$, so $-b=\(tidy(p[1].negated).latex)$.") }
            // x = \frac{-3+7}{2} for b = -3 is one half of the formula with that slip.
            if all.count == 1, case .quotient(let above, _)? = value?.unsigned.1, above.terms.count == 2, Self.number(above.terms[0]) == b, abs(abs(Self.number(above.terms[1])) - r) < 1e-9 {
                test(b / (2 * a), r / (2 * a), .quadraticFormula, "The formula \(formula) starts with $-b$. Here $b=\(p[1].latex)$, so $-b=\(tidy(p[1].negated).latex)$.", 7)
            }
            if a != 1 { test(-b / 2, r / 2, .quadraticFormula, "The denominator of \(formula) is $2a$, here \(twice).") }
            test(-b / a, r / a, .quadraticFormula, "The denominator of \(formula) is $2a$, here \(twice). The $2$ is missing.")
            test(-b, r / (2 * a), .quadraticFormula, belongs + ", not only under the root.")
            test(-b / (2 * a), r, .quadraticFormula, belongs + ", not only under $-b$.")
            test(-b / (2 * a), d / (2 * a), .quadraticFormula, "The square root of $b^{2}-4ac$ is missing.")
        } else {
            let under = "$b^{2}-4ac=\(Difference.text(d))$"
            test(-b / (2 * a), (-d).squareRoot() / (2 * a), .noSolution, "\(under) is negative, and a negative number has no real square root. So there is no real solution.", max(weight, 7))
        }
        let plus = b * b + 4 * a * k
        if plus >= 0, k != 0 { test(-b / (2 * a), plus.squareRoot() / (2 * a), .quadraticFormula, "Check $b^{2}-4ac$ \(names): it is $\(Difference.text(d))$, not $\(Difference.text(plus))$.") }
        // Any other number under the root, or another denominator
        if isFormula, all.count == 2, let first = all.first, let last = all.last {
            let (centre, size) = ((first.number + last.number) / 2, abs(first.number - last.number) / 2), under = pow(2 * a * size, 2)
            func isNear(_ p: Double, _ q: Double) -> Bool { abs(p - q) <= first.error + 1e-7 * max(1, abs(q)) }
            if isNear(centre, -b / (2 * a)), abs(under - under.rounded()) < 1e-6 { search.note(Mistake(.quadraticFormula, "Check $b^{2}-4ac$ \(names): it is $\(Difference.text(d))$, not $\(Difference.text(under.rounded()))$.", weight: 7), 0, right) }
            if d >= 0, centre != 0, b != 0, case let t = -b / (2 * a) / centre, isNear(size * abs(t), d.squareRoot() / abs(2 * a)), search.values.contains(where: { $0.contains { if case .quotient(_, let k) = $0 { return Self.number(k) == 2 * a * t } else { return false } } }) {
                search.note(Mistake(.quadraticFormula, "The denominator of \(formula) is $2a$, here \(twice), not $\(Difference.text(2 * a * t))$.", weight: 8), 0, right)
            }
        }
        if let hint = value.flatMap(lines.underRoot) { search.note(Mistake(.quadraticFormula, hint, weight: 10), 0, right) }
        if let found = value.flatMap({ formulaPart($0, Chain(search.left, .equal, search.right), x) }) { search.note(found.mistake, 0, d < 0 ? nil : found.right) }
        // Halves of a completed square
        if a == 1, d >= 0, all.count > 1 || isWorkedOut { test(-b, d.squareRoot() / 2, .completingSquare, "Completing the square uses half of $b$: $\\left(x+\\frac{b}{2}\\right)^{2}$.", 3) }
        guard !isFormula, a == 1, b == b.rounded(), k == k.rounded(), search.left.isZero || search.right.isZero, all.allSatisfy({ $0.number == $0.number.rounded() }) else { return }
        // x^{2}-5x+6 = 0 \to x = -2, x = -3, but not x = 2, x = -2
        if b != 0, wrong.allSatisfy({ w in isRoot(search.left, search.right, x, -w.number) && !all.contains { $0.number == -w.number } }), all.count > 1 || k >= 0 {
            let a = x == "a" ? "b" : "a"
            search.note(Mistake(.wrongSign, "Check the signs. A factor $\(x)-\(a)$ gives the solution $\(x)=\(a)$, and $\(x)+\(a)$ gives $\(x)=-\(a)$.", weight: 8), 0, nil)
        }
        guard all.count == 2, b != 0 else { return }
        let (sum, product) = (all[0].number + all[1].number, all[0].number * all[1].number)
        let (s, q) = (Difference.text(-b), Difference.text(k))
        if product == k, sum != -b { search.note(Mistake(.factoring, "The two solutions multiply to $\(q)$, but they also have to add up to $\(s)$, the number in front of $\(x)$ with the opposite sign.", weight: 6), 0, nil) }
        if product != k, sum == -b { search.note(Mistake(.factoring, "The two solutions add up to $\(s)$, but they also have to multiply to $\(q)$.", weight: 6), 0, nil) }
    }

    /// The formula with letters: `ax^{2}+bx+c = 0`.
    private func formula(_ x: String, _ search: Search) {
        // (x-a)^{2} = b needs no formula.
        func isSquare(_ e: Expr) -> Bool { if case .power(let base, _) = e { return base.terms.count > 1 && base.depends(on: x) } else { return false } }
        guard !search.left.contains(where: isSquare), !search.right.contains(where: isSquare), search.values.count == 1, let value = search.values.first, value.hasPlusMinus, let f = form(search.left - search.right), f.isPolynomial else { return }
        let p = f.top.coefficients(in: algebra.atom(.variable(x))).map(algebra.expr)
        guard p.count == 3, !p[1].isZero else { return }
        let (a, b, c) = (p[2], p[1], p[0]), square = Expr.power(b, .two), product = Expr.multiply([4, a, c]), below = Expr.multiply([2, a])
        func root(_ d: Expr) -> Expr { .multiply([.plusMinus, .sqrt(d)]) }
        let d = square - product, right = Chain(.variable(x), .equal, .quotient(b.negated + root(d), below)), belongs = "\(below.inline) belongs under all of \((b.negated + root(d)).inline)"
        func here(_ e: Expr, _ general: String) -> String { e.latex == general ? "." : ", here \(e.inline)." }
        guard !covers(right.exprs[1], search.values) else { return }
        if let (mistake, line) = FormulaLines(x: x, a: a, b: b, c: c, algebra: algebra).short(value) { return search.note(mistake, 0, line.map { Chain(.variable(x), .equal, $0) }) }
        let slips: [(Expr, String)] = [
            (.quotient(b + root(d), below), "The formula starts with $-b$, not with $b$" + here(b.negated, "-b")),
            (.quotient(b.negated + root(square + product), below), "Under the root stands $b^{2}-4ac$, with a minus" + here(d, "b^{2}-4ac")),
            (.quotient(b.negated + root(product - square), below), "The order under the root is $b^{2}-4ac$, not the other way round."),
            (b.negated + root(d), "The denominator $2a$ is missing" + here(below, "2a")),
            (b.negated + .quotient(root(d), below), belongs + ", not only under the root."),
            (.quotient(b.negated, below) + root(d), belongs + ", not only under \(b.negated.inline)."),
            (.quotient(b.negated + .multiply([.plusMinus, d]), below), "The square root of \(d.inline) is missing."),
            (.quotient(b.negated + .multiply([.plusMinus, square]) - product, below), "The square root of \(d.inline) is missing."),
        ]
        for (wrong, hint) in slips where covers(wrong, search.values) { return search.note(Mistake(.quadraticFormula, hint, weight: 9), 0, right) }
        if case .quotient(_, let bottom) = value, covers(.quotient(b.negated + root(d), bottom), search.values) { return search.note(Mistake(.quadraticFormula, "The denominator is $2a$" + here(below, "2a"), weight: 9), 0, right) }
        let (plus, minus) = (value.branch(1), value.branch(-1))
        let isCentred = isSame(.quotient(plus + minus, .two), .quotient(b.negated, below)), isSpread = isSame(.power(.quotient(plus - minus, .two), .two), .quotient(d, .power(below, .two)))
        guard isCentred != isSpread else { return }
        search.note(formulaPart(value, FormulaLines(x: x, a: a, b: b, c: c, algebra: algebra), isCentred: isCentred), 0, right)
    }

    // MARK: One of two cases

    /// `(x+3)^{2} = 25` has the cases `x+3 = 5` and `x+3 = -5`. A slip in one of them is explained there.
    private func oneCase(_ x: String, _ all: [Value], _ wrong: Value, _ search: Search) {
        guard all.count == 2, let path = Isolation(search.left, search.right, for: x, algebra), let k = path.rights.firstIndex(where: \.hasPlusMinus), k < path.steps.count else { return }
        let left = path.lefts[k], right = path.rights[k]
        for sign in [1, -1] {
            let value = algebra.neat(right.branch(sign)), other = right.branch(-sign)
            guard budget.check(), all.contains(where: { $0.number != wrong.number && isRoot(left, other, x, $0.number) }), let found = explain(Chain(left, .equal, value), .values(x, [wrong.expr])), found.mistake.weight >= 3 || found.mistake.weight == 2 && [.wrongSign, .arithmetic].contains(found.mistake.kind) else { continue }
            var mistake = found.mistake
            mistake.hint = "One case is \(Self.equation(left, value)). " + mistake.hint
            mistake.weight = 7
            search.note(mistake, 0, nil)
            return
        }
    }
}
