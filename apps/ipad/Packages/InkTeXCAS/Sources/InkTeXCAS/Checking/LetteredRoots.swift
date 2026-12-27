import Foundation

/// Solutions of equations with several letters, such as `x = a, x = b` for `(x-a)(x-b) = 0`.
extension Judge {
    /// A factor such as `ax+b`, and where it is zero: `-\frac{b}{a}`
    private struct Zero {
        var factor: Expr, lead: Expr, rest: Expr, root: Expr
    }

    /// `x = a, x = -b` below `(x-a)(x-b) = 0`: one value solves the equation and the other one does not, or a factor was read with a slip.
    mutating func letteredRoots(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard case .values(let x, let values) = target(new).asValues, !new.variables.subtracting([x]).isEmpty || current.written.variables.count > 1, values.count < 5, !values.contains(where: \.hasPlusMinus) else { return nil }
        if values.count == 1, current.written.chain?.solvedName == x, current.written.chain?.exprs[1].hasPlusMinus == false { return secondRoot(new, current, x) }
        guard current.written.variables.subtracting([x]).isSuperset(of: values.variables) else { return nil }
        if let result = letteredBranches(new, current, x, values) { return result }
        guard let (equation, factors) = product(current.written, x) else { return nil }
        let verdicts = values.map { value in Compare.values(equation.exprs[0].replacing(x, with: value), equation.exprs[1].replacing(x, with: value)) }
        guard !verdicts.contains(where: { $0 == .unknown || $0 == .tooCoarse }), case let wrong = zip(values, verdicts).filter({ $0.1 == .different }).map(\.0), let first = wrong.first else { return nil }
        let right = values.filter { !wrong.contains($0) }, zeros = factors.compactMap { zero($0, x) }
        // What is left to find: the zeros of the other factors, or the second solution of a quadratic equation.
        let open = zeros.filter { zero in !right.contains { Compare.values($0, zero.root).isEqual } }
        let other = factors.count > 1 || right.count != 1 ? nil : partner(of: right[0], equation, x)
        let all = zeros.count > 1 && zeros.count == factors.count ? zeros.map(\.root) : other.map { right + [$0] }
        var mistake = open.compactMap { slip(first, $0, x) }.max { $0.weight < $1.weight }
        if mistake == nil, let other, Compare.values(other.negated, first).isEqual { mistake = Mistake(.wrongSign, "Check the sign of \(first.inline).", weight: 6) }
        if mistake == nil, !right.isEmpty {
            let check = "Put $\(x)=\(first.latex)$ into \(EquationDiagnosis.equation(equation.exprs[0], equation.exprs[1])) to check: the two sides differ."
            mistake = Mistake(.differentSolution, factors.count > 1 ? "A product is zero only if one of its factors is. Set each factor to $0$ on its own." : check, weight: 5)
        }
        guard let mistake else { return nil }
        fail(new, current)
        return .wrong(mistake, correction: all.map { values in values.map { "\(x)=\($0.latex)" }.joined(separator: "\\text{ or }") }, follows: current.fault)
    }

    /// `ax+b = 0` below `x = 0` and `x(ax+b) = 0`: the next case, for which the one before does not hold.
    mutating func letteredCase(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard new.variables.count > 1, let chain = new.chain, chain.isEquation, let x = current.written.chain?.solvedName, new.variables.contains(x), let i = state.trail.claims.lastIndex(where: { $0.written != current.written && isFactor(new, of: $0.written) }) else { return nil }
        let later = state.trail.claims[(i + 1)...].map(\.written)
        state.worked.removeAll { later.contains($0.claim) }
        state.known.removeAll { fact in later.contains(.chain(fact)) }
        return accept(new, state.trail.claims[i])
    }

    /// `x = -b` below `x = a` and `(x-a)(x-b) = 0`: together they are the answer.
    private mutating func secondRoot(_ new: Claim, _ current: Strand<Claim>, _ x: String) -> Finding? {
        guard current.fault == nil, let parent = state.trail.claims.last(where: { $0.written.variables.contains(x) && ($0.written.chain?.solvedName != x || $0.written.chain?.exprs[1].hasPlusMinus == true) }) else { return nil }
        let before = state
        if case .wrong(let mistake, let right, let fault)? = letteredRoots(.any([current.written, new]), parent), mistake.weight >= 8 || parent.written.chain?.solvedName == x { return .wrong(mistake, correction: right, follows: fault) }
        state = before
        return nil
    }

    /// `x_{1} = 2a, x_{2} = -a` below `x = \frac{3a\pm a}{2}`
    private mutating func letteredBranches(_ new: Claim, _ current: Strand<Claim>, _ x: String, _ values: [Expr]) -> Finding? {
        guard let chain = current.written.chain, chain.isEquation, chain.solvedName == x, let whole = chain.right?.expr, whole.hasPlusMinus, values.count == 2 else { return nil }
        var open = [1, -1].map { (sign: $0, value: whole.withSign($0)) }, wrong: [Expr] = []
        for value in values {
            let verdicts = open.map { Compare.values($0.value, value) }
            if let i = verdicts.firstIndex(where: \.isEqual) { open.remove(at: i) } else if verdicts.allSatisfy({ $0 == .different }) { wrong.append(value) } else { return nil }
        }
        guard wrong.count == 1, open.count == 1, let first = wrong.first else { return nil }
        var mistake = Mistake(.arithmetic, "\(open[0].sign > 0 ? "Plus" : "Minus") sign: \(open[0].value.inline) is not \(first.inline).", weight: 3)
        if case .different(let found?) = identity.compare(open[0].value, first), found.mistake.weight >= 3 { mistake = found.mistake }
        fail(new, current)
        return .wrong(mistake, correction: [1, -1].map { "\(x)=\(tidy(whole.withSign($0)).latex)" }.joined(separator: "\\text{ or }"), follows: current.fault)
    }

    /// The factors of an equation such as `x(ax+b) = 0`. `x = 0 \text{ or } ax+b = 0` says the same.
    private func product(_ claim: Claim, _ x: String) -> (equation: Chain, factors: [Expr])? {
        if case .any(let all) = claim {
            let factors = all.compactMap(\.chain).filter { $0.isEquation && $0.exprs.count == 2 }.map { $0.exprs[1].isZero ? $0.exprs[0] : $0.exprs[0] - $0.exprs[1] }
            return factors.count == all.count ? (Chain(.product(factors), .equal, .zero), factors) : nil
        }
        guard let chain = claim.chain, chain.isEquation, chain.exprs.count == 2, chain.solvedName == nil else { return nil }
        return (chain, factors(claim).filter { $0.depends(on: x) })
    }

    private func zero(_ factor: Expr, _ x: String) -> Zero? {
        guard let form = algebra.form(factor), form.isPolynomial, case let c = form.top.coefficients(in: algebra.atom(.variable(x))).map(algebra.expr), c.count == 2 else { return nil }
        return Zero(factor: factor, lead: c[1], rest: c[0], root: tidy(.quotient(c[0].negated, c[1])))
    }

    /// `x = \frac{b}{a}` or `x = -\frac{a}{b}` from `ax+b = 0`
    private func slip(_ value: Expr, _ zero: Zero, _ x: String) -> Mistake? {
        func isSame(_ e: Expr) -> Bool { Compare.values(value, e).isEqual }
        guard !zero.rest.isZero else { return nil }
        let equation = "$\(zero.factor.latex)=0$", next = "$\(tidy(zero.lead * .variable(x)).latex)=\(tidy(zero.rest.negated).latex)$"
        if isSame(zero.root.negated) { return Mistake(.zeroProduct, "$\(x)=\(value.latex)$ does not make \(zero.factor.inline) zero. Solve \(equation): the sign turns around.", weight: 9) }
        if !zero.lead.isOne, !zero.lead.negated.isOne {
            if isSame(zero.rest.negated) { return Mistake(.zeroProduct, "\(equation) gives \(next). Now divide by \(zero.lead.inline) as well.", weight: 9) }
            if isSame(.quotient(.one, zero.root)) { return Mistake(.wrongInverse, "The fraction is upside down: \(equation) gives \(next), so divide by \(zero.lead.inline).", weight: 9) }
        }
        return equations.explain(Chain(zero.factor, .equal, .zero), .relation(Chain(.variable(x), .equal, value))).flatMap { $0.mistake.weight >= 5 ? $0.mistake : nil }
    }

    /// `a` for `x^{2}-(a+1)x+a = 0` and `x = 1`: both solutions together are `-\frac{b}{a}`.
    private func partner(of root: Expr, _ chain: Chain, _ x: String) -> Expr? {
        guard let form = algebra.form(chain.exprs[0] - chain.exprs[1]), form.isPolynomial, case let c = form.top.coefficients(in: algebra.atom(.variable(x))).map(algebra.expr), c.count == 3 else { return nil }
        return tidy(Expr.quotient(c[1].negated, c[2]) - root)
    }
}
