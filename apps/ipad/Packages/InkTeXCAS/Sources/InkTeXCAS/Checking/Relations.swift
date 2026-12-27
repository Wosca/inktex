import Foundation

/// Equations that are used and not solved: `x^{2} = x+1` to write `x^{3}` with lower powers, `x+\frac{1}{x} = 3` or `x+y = 5` and `xy = 6` for the value of `x^{2}+\frac{1}{x^{2}}` or `x^{2}+y^{2}`.
extension Judge {
    mutating func related(_ new: Claim, _ current: Strand<Claim>, _ step: Step) -> Finding? {
        guard let chain = new.chain, chain.isEquation, let result = reduced(chain, current, step) ?? squaredSum(new, chain, current) ?? settled(chain) else { return nil }
        // The equation above is still in use.
        state.claim?.line = line
        return result
    }

    /// `a = b` further on in a line or below it, with what the page says about the letters. `nil` if that does not matter here.
    mutating func knownLink(_ a: Expr, _ b: Expr, _ left: Expr?) -> Finding? {
        guard let finding = reducedLink(a, b, left ?? state.trail.reduced) ?? settledLink(a, b) ?? sumsLink(a, b, left) else { return nil }
        state.expression = Strand(written: b, line: line)
        return finding
    }

    // MARK: Lower powers

    /// The numbers in front of the powers of `x`, the smallest power first.
    private func coefficients(_ e: Expr, _ x: String) -> [Rational]? {
        guard let f = algebra.form(e), f.isPolynomial else { return nil }
        let all = f.top.coefficients(in: algebra.atom(.variable(x))).map(\.constant)
        return all.contains(nil) || all.count > 20 ? nil : all.compactMap { $0 }
    }

    /// What is left of a polynomial when `zero` is 0.
    private func remainder(_ p: [Rational], _ zero: [Rational]) -> [Rational] {
        var rest = p
        while rest.count >= zero.count, let lead = rest.last {
            let factor = lead.divided(by: zero[zero.count - 1]) ?? .zero, shift = rest.count - zero.count
            for i in zero.indices { rest[shift + i] = rest[shift + i] - factor * zero[i] }
            rest.removeLast()
        }
        return rest
    }

    /// The equation above if it says what a power is: `x^{2} = 2x+3`, `\omega^{2}+\omega+1 = 0`.
    private func relation(_ x: String, _ claim: Claim) -> [Rational]? {
        guard single(claim) == x, let chain = claim.chain, chain.isEquation, let zero = coefficients(chain.exprs[0] - chain.exprs[1], x), zero.count > 2 else { return nil }
        return zero
    }

    /// `x^{n}` with a power that the equation above can lower
    private func power(_ e: Expr, _ zero: [Rational]) -> (x: String, n: Int)? {
        guard case .power(let base, let exponent) = e, let x = base.name, let n = exponent.int, n >= zero.count, n < 20 else { return nil }
        return (x, n)
    }

    /// `x^{3} = 2x^{2}+3x` and `x^{3} = 7x+6` from `x^{2} = 2x+3`. The equation above stays the one that is used.
    private mutating func reduced(_ chain: Chain, _ current: Strand<Claim>, _ step: Step) -> Finding? {
        guard let x = single(current.written), chain.variables == [x], let zero = relation(x, current.written) else { return nil }
        if power(chain.exprs[0], zero) == nil, power(chain.exprs[1], zero) != nil { return reduced(Chain(chain.exprs[1], .equal, chain.exprs[0]), current, step) }
        guard let (_, n) = power(chain.exprs[0], zero), let right = coefficients(chain.exprs[1], x), right.count <= n, let whole = coefficients(chain.exprs[0] - chain.exprs[1], x) else { return nil }
        if remainder(whole, zero).allSatisfy(\.isZero) {
            state.trail.reduced = chain.exprs[0]
            return .correct(follows: current.fault)
        }
        guard state.trail.reduced != nil || step.isDerived else { return nil }
        return .wrong(unreduced(x, n, zero, current.written), correction: lowered(x, n, zero).map { Chain(chain.exprs[0], .equal, $0).latex }, follows: current.fault)
    }

    /// `x^{3} = x^{2}+1` right below `x^{2} = x+1` is a try to lower the power as well, and the hint says how that is done.
    func lowering(_ new: Claim, _ current: Strand<Claim>, _ finding: Finding) -> Finding {
        guard case .wrong(_, _, let fault) = finding, let x = single(current.written), let zero = relation(x, current.written), let base = current.written.chain?.exprs[0], case .power(.variable(x), _) = base,
              let left = new.chain?.exprs[0], let (_, n) = power(left, zero) else { return finding }
        return .wrong(unreduced(x, n, zero, current.written), correction: lowered(x, n, zero).map { Chain(left, .equal, $0).latex }, follows: fault)
    }

    private func lowered(_ x: String, _ n: Int, _ zero: [Rational]) -> Expr? {
        let rest = remainder(Array(repeating: .zero, count: n) + [.one], zero)
        return Expr.total(rest.indices.reversed().filter { !rest[$0].isZero }.map { .multiply([Expr(rest[$0]), .power(.variable(x), Expr($0))]) }).neat
    }

    private func unreduced(_ x: String, _ n: Int, _ zero: [Rational], _ relation: Claim) -> Mistake {
        let m = zero.count - 1, base = Expr.power(.variable(x), Expr(m)), rest = n - m == 1 ? Expr.variable(x) : .power(.variable(x), Expr(n - m))
        let value = relation.chain.flatMap { $0.exprs[0] == base ? $0.exprs[1].inline : nil }
        return Mistake(.notEqual, "$\(x)^{\(n)}$ is $\(rest.latex)\\cdot \(base.latex)$. Put \(value.map { "\($0) in" } ?? "in what the first equation says") for \(base.inline), and once more if \(base.inline) comes up again.", weight: 6)
    }

    /// `x^{2}+x = 2x+1` in a line about `x^{3}` or below it, with `x^{2} = x+1` above.
    private mutating func reducedLink(_ a: Expr, _ b: Expr, _ left: Expr?) -> Finding? {
        guard let current = state.claim, let x = single(current.written), a.variables == [x], b.variables.isSubset(of: [x]), let zero = relation(x, current.written), let (_, n) = power(left ?? tidy(a), zero),
              let p = coefficients(a, x), let q = coefficients(b, x), p != q else { return nil }
        let isRight = remainder(coefficients(a - b, x) ?? [.one], zero).allSatisfy(\.isZero)
        // 2(2x+3)+3x = 7x+3 is a slip of its own.
        if !isRight, case .different(let found?) = identity.compare(a, b), found.mistake.weight >= 5 { return nil }
        state.trail.reduced = .power(.variable(x), Expr(n))
        return isRight ? .correct(follows: current.fault) : .wrong(unreduced(x, n, zero, current.written), correction: lowered(x, n, zero).map { Chain(.power(.variable(x), Expr(n)), .equal, $0).latex }, follows: current.fault)
    }

    // MARK: Sums and products

    /// `x^{2}+2+\frac{1}{x^{2}} = 9` from `x+\frac{1}{x} = 3`. Nobody solves such an equation by squaring, so there is nothing to sort out at the end.
    private mutating func squaredSum(_ new: Claim, _ chain: Chain, _ current: Strand<Claim>) -> Finding? {
        guard let x = single(new), single(current.written) == x, let old = current.written.chain, old.isEquation, old.exprs[1].variables.isEmpty, old.exprs[0].terms.count == 2, isReciprocal(old.exprs[0], x) else { return nil }
        for n in 2...4 where Solver.isMultiple(Chain(.power(old.exprs[0], Expr(n)), .equal, .power(old.exprs[1], Expr(n))), chain) {
            let rough = state.rough
            advance(new, current)
            // Nothing was rounded here, though the numbers are new.
            (state.rough, algebra.rough) = (rough, rough)
            return .correct(follows: current.fault)
        }
        // x^{2}+\frac{1}{x^{2}} = 9
        guard Solver.isMultiple(Chain(EquationDiagnosis.termwise(old.exprs[0].terms) { .power($0, 2) }, .equal, .power(old.exprs[1], 2)), chain) || Solver.isMultiple(Chain(.sum(old.exprs[0].terms.map { .power($0, 2) }), .equal, .power(old.exprs[1], 2)), chain) else { return nil }
        let square = Expr.power(old.exprs[0], 2), terms = old.exprs[0].terms.map(\.unsigned), two = terms[0].isNegative == terms[1].isNegative ? "2" : "-2"
        fail(new, current)
        return .wrong(Mistake(.powerOfSum, "Squaring gives a middle term: \(square.inline) also has $\(two)$ times \(terms[0].1.inline) times \(terms[1].1.inline) in it.", weight: 7), follows: current.fault)
    }

    /// `x+\frac{1}{x}`, `2x-\frac{3}{x}`
    private func isReciprocal(_ e: Expr, _ x: String) -> Bool {
        guard let f = algebra.form(e), !f.isPolynomial else { return false }
        let atom = algebra.atom(.variable(x)), below = f.bottom.coefficients(in: atom), above = f.top.coefficients(in: atom)
        return below.count > 1 && below.dropLast().allSatisfy(\.isZero) && above.count == 2 * below.count - 1 && !above[0].isZero
    }

    /// What an expression comes to if it is the same for all solutions of the equations on the page: 13 for `x^{2}+y^{2}` with `x+y = 5` and `xy = 6`.
    private func known(_ e: Expr) -> (value: Double, from: [Chain])? {
        let names = e.variables
        guard !names.isEmpty, names.count < 4, !e.hasPlusMinus, !e.usesCalculus, !e.hasUnknownFunction else { return nil }
        var values: [Double] = [], from: [Chain] = []
        if names.count == 1, let x = names.first {
            guard let chain = problem(x)?.chain, chain.isEquation, isReciprocal(e, x), isReciprocal(chain.exprs[0] - chain.exprs[1], x) else { return nil }
            let found = solver.solve(chain.exprs[0], chain.exprs[1], for: x)
            guard !found.hasMany else { return nil }
            (values, from) = (found.roots.map { region(x).value(e, at: $0.value) }, [chain])
        } else {
            from = state.known.filter { $0.isEquation && !$0.variables.isEmpty && $0.variables.isSubset(of: names) }
            guard from.count >= names.count, from.count < 5, from.contains(where: { $0.variables.count > 1 }), let points = points(from) else { return nil }
            values = points.compactMap { point in Set(point.keys).isSuperset(of: names) ? number(e.replacing(point.mapValues(\.expr))) : nil }
            guard values.count == points.count else { return nil }
        }
        guard let first = values.first, first.isFinite, values.allSatisfy({ abs($0 - first) <= 1e-8 * max(1, abs(first)) }) else { return nil }
        // A system with one solution that stands on the page
        if names.count > 1, values.count == 1, names.isSubset(of: state.found.keys), let point = points(from)?.first { from = names.sorted().compactMap { name in point[name].map { Chain(.variable(name), .equal, $0.expr) } } }
        return (first, from)
    }

    private func isNear(_ a: Double, _ b: Double) -> Bool { abs(a - b) <= 1e-7 * max(1, abs(a)) }

    /// Whether a number is another one than `value`, and no rounded form of it.
    func isOff(_ e: Expr, _ value: Double, _ from: [Chain] = []) -> Bool { !isNear(value, number(e)) && (!e.hasDecimals && !from.contains { $0.exprs.contains(where: \.hasDecimals) } || abs(number(e) - value) > 0.05 * max(abs(value), 0.1)) }

    /// `x^{2}+y^{2} = 13` or `x^{2}+y^{2} = 25-12`. Another number may belong to the next problem, another calculation does not.
    func settled(_ chain: Chain) -> Finding? {
        let (a, b) = (chain.exprs[0], chain.exprs[1])
        guard b.variables.isEmpty, a.terms.count > 1, let (value, from) = known(a) else { return nil }
        if isNear(value, number(b)) { return .correct() }
        guard from.count > 1, b.terms.count > 1, isOff(b, value, from) else { return nil }
        if from.allSatisfy({ $0.solvedName != nil }) { return misput(a, value, from) }
        return .wrong(Mistake(.notEqual, "This does not fit \(listed(from)). First write \(a.inline) with \(from.map(\.exprs[0].inline).joined(separator: " and ")).", weight: 6))
    }

    private func listed(_ all: [Chain]) -> String { all.map { "$\($0.latex)$" }.joined(separator: " and ") }

    /// `(x+y)^{2}-2xy = 25-12` in the middle of a line
    private func settledLink(_ a: Expr, _ b: Expr) -> Finding? {
        guard b.variables.isEmpty, let (value, from) = known(a) else { return nil }
        if isNear(value, number(b)) { return .correct() }
        guard isOff(b, value, from) else { return nil }
        return misput(a, value, from)
    }

    private func misput(_ e: Expr, _ value: Double, _ from: [Chain]) -> Finding {
        let whole = value.rounded()
        return .wrong(Mistake(.notEqual, "Put \(listed(from)) into \(e.inline) again.", weight: 6), correction: abs(value - whole) < 1e-7 && abs(whole) < 1e9 ? Chain(e, .equal, Expr(Int(whole))).latex : nil)
    }
}
