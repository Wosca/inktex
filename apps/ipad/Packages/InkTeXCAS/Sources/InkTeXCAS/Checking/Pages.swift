import Foundation

/// Where one exercise ends and the next one begins.
extension Judge {
    /// `KE`, `SNR`: letters that make up one name.
    func isWord(_ e: Expr) -> Bool {
        guard case .product(let all) = e else { return false }
        return Set(all.compactMap(\.name)).count == all.count
    }

    /// Whether an expression without `=` in front is the next task of a list, not a wrong step: `(x-2)^{2}` below `(x+2)^{2}` and its result.
    func isNextTask(_ new: Expr) -> Bool {
        guard let old = state.expression?.written else { return false }
        // 8-5 below 3+4 = 7, and 9\cdot 9 = below 30:5 =
        // 30:5 is to be worked out, \frac{3}{4} is a result.
        func isResult(_ e: Expr) -> Bool {
            if case .quotient(.number(let p), .number(let q)) = e, p.divided(by: q)?.isInteger == true { return false }
            return Self.isNumber(e)
        }
        if new.variables.isEmpty, old.variables.isEmpty, !isResult(new), isResult(old) ? state.task == nil : new.steps >= old.steps && !isShared(old, new) { return true }
        if isUnrelated(old, new) { return true }
        guard let task = state.task else { return false }
        if task.hasEquals || hasSameShape(task.start, new) && !hasCommonDenominator(new, from: old) { return true }
        if isAnswer(old), new.size(limit: 40) > old.size(limit: 40) || isUnrelated(old, new) { return true }
        // Expanded, factored, and now something expanded again
        func isSum(_ e: Expr) -> Bool { e.terms.count > 1 }
        return task.steps > 0 && isSum(task.start) == isSum(new) && isSum(old) != isSum(new)
    }

    /// Two fractions of which neither part goes into the other: `11:45` below `10:30` and `\frac{15}{20}` below `\frac{12}{18}` are no attempts to simplify or to expand.
    private func isUnrelated(_ a: Expr, _ b: Expr) -> Bool {
        guard case .quotient(.number(let p), .number(let q)) = a, case .quotient(.number(let r), .number(let s)) = b else { return false }
        func areApart(_ x: Rational, _ y: Rational) -> Bool { x.divided(by: y)?.isInteger == false && y.divided(by: x)?.isInteger == false }
        // 36:4 below 45:9, \frac{8}{2} below \frac{12}{4}
        if let old = p.divided(by: q), let new = r.divided(by: s), old.isInteger, new.isInteger, old != new, state.latex.contains(":") || areApart(p, r) { return true }
        return areApart(p, r) && areApart(q, s)
    }

    /// The same with other numbers and signs. Single numbers and letters have no shape.
    func hasSameShape(_ a: Expr, _ b: Expr) -> Bool {
        guard a != b, a.size(limit: 4) > 2, b.size(limit: 4) > 2 else { return false }
        let shape = Self.shape(a)
        return shape.size(limit: 4) > 2 && shape == Self.shape(b)
    }

    /// `A = 5\cdot 6` below `A = 3\cdot 4`: other numbers to work with, not a step. Whoever goes on has less to do and keeps something.
    func isOtherCalculation(_ old: Claim, _ new: Claim) -> Bool {
        guard let a = old.chain, let b = new.chain, let name = a.solvedName, name == b.solvedName, let p = a.right?.expr, let q = b.right?.expr, p.variables.isEmpty, q.variables.isEmpty,
              state.origin.map({ $0.chain?.solvedName == name }) ?? true, !Self.isNumber(q) else { return false }
        if q.steps >= p.steps || hasSameShape(p, q) { return true }
        return Locator(algebra: algebra, budget: budget).part(p, q).new == q && !isShared(p, q)
    }

    /// Whether the new calculation has a number that stands in the old one or comes out of a part of it.
    private func isShared(_ old: Expr, _ new: Expr) -> Bool {
        var known: Set<Rational> = [], isShared = false
        old.visit { if $0 != old, let value = algebra.form($0)?.constant { known.insert(value.magnitude) } }
        new.visit { if let value = $0.rational?.magnitude, known.contains(value) { isShared = true } }
        return isShared
    }

    private static func isNumber(_ e: Expr) -> Bool {
        switch e.unsigned.1 {
        case .quotient(.number, .number): return true
        case let size: return size.children.isEmpty
        }
    }

    private static func shape(_ e: Expr) -> Expr {
        e.map { node in
            switch node {
            case .number, .decimal: return .one
            case .negative(let a): return a
            case .quotient(.number, .number): return .one
            case .sum(let all): return .sum(all.map { $0.unsigned.1 })
            default: return node
            }
        }
    }

    /// Nothing is left to do here: a number, or one term in its simplest form.
    func isAnswer(_ e: Expr) -> Bool {
        guard e.terms.count == 1, !e.usesCalculus, !e.hasMatrix, let f = algebra.form(e) else { return false }
        return f.top.terms.count == 1 && f.bottom.terms.count == 1 && algebra.expr(f).size(limit: 40) >= e.size(limit: 40)
    }

    /// Whether `new` looks like another form of `old`, so that a difference is a slip and not the next formula of a list.
    func isRewriting(_ old: Expr, _ new: Expr) -> Bool {
        guard !hasSameShape(old, new), !isAnswer(old), new.variables.isSubset(of: old.variables), let a = algebra.form(old), let b = algebra.form(new) else { return false }
        // Two finished formulas are two formulas.
        guard !(isExpanded(old, a) && isExpanded(new, b)), a.bottom == b.bottom else { return false }
        // Factored: the first and the last term are easy to get right.
        if new.factors.contains(where: { $0.terms.count > 1 }), old.terms.count > 2, let x = old.variables.first, old.variables.count == 1 {
            let atom = algebra.atom(.variable(x)), p = a.top.coefficients(in: atom), q = b.top.coefficients(in: atom)
            if p.count == q.count, p[p.count - 1] == q[q.count - 1], p[0] == q[0], !p[0].isZero { return true }
        }
        let gap = (a.top - b.top).terms.keys
        return gap.count == 1 && !Set(a.top.terms.keys).union(b.top.terms.keys).subtracting(gap).isEmpty
    }

    private func isExpanded(_ e: Expr, _ f: Fraction) -> Bool { f.bottom.isOne && e.terms.count == f.top.terms.count && e.terms.allSatisfy { term in algebra.form(term)?.top.terms.count == 1 } && !e.terms.contains { $0.factors.contains { $0.terms.count > 1 } } }

    /// Whether `= new` below `old` can only be meant as the same value, although letters are gone: `=5` below `5x-x`.
    func isMeantAsEqual(_ old: Expr, _ new: Expr) -> Bool {
        if isMeantAsLimit(old, new) { return true }
        // \int 3dx = 0
        if state.task != nil, state.claim == nil, case .integral(let inside, _, nil, nil) = old, !inside.isZero, inside.isShort, new.rational != nil { return true }
        if new.steps > 0, old.variables.isDisjoint(with: state.scope.values.keys), CancelledTerms(algebra: algebra).explain(old, new) != nil { return true }
        guard state.task != nil, state.claim == nil, !new.isZero || isConstant(old) || isMissingLetters(old, new), !old.usesCalculus, !old.hasOpenPart, !old.hasMatrix, !new.hasMatrix, !new.hasOpenPart, !old.isComplex,
              old.variables.count <= 5, new.variables.isSubset(of: old.variables), old.variables.isDisjoint(with: state.scope.values.keys) else { return false }
        if !new.variables.isEmpty { return true }
        // A number may be the value at some x that is not on the page.
        guard new.steps == 0 || new.rational != nil else { return false }
        if isConstant(old) || isMeantAsNumber(old, new) || isMissingLetters(old, new) { return true }
        guard case .different(let diagnosis?) = identity.compare(old, new) else { return false }
        return diagnosis.isExplained && diagnosis.mistake.weight >= 3
    }

    /// `7xy-3yx = 4`, `\frac{x^{2}}{x} = 1`, `x+x = 0`: one term is left, and the number is what stays of it without its letters. Nobody poses that as an equation.
    func isMissingLetters(_ old: Expr, _ new: Expr) -> Bool {
        guard !isAnswer(old), let value = new.rational, let f = algebra.form(old), f.top.terms.count == 1, f.bottom.terms.count == 1, f.constant == nil else { return false }
        if value.isZero { return old.terms.count > 1 }
        let short = algebra.expr(f)
        if value == .one { return old.isFractional || short.unsigned.1.factors.allSatisfy { $0.rational == nil } }
        // \frac{6^{n}}{3^{n}} = 2 has the solution 1.
        guard !old.contains(where: { if case .power(_, let n) = $0 { return !n.variables.isEmpty } else { return false } }) else { return false }
        return f.top.content.divided(by: f.bottom.content)?.magnitude == value.magnitude
    }

    /// `(x+1)-(x-1)`, `\sin^{2}x+\cos^{2}x`: the letters do not matter.
    func isConstant(_ e: Expr) -> Bool {
        var env = Env.sample(e.variables, in: .near)
        let v = e.lanes(&env)
        return (0..<8).allSatisfy { v.v[$0].isFinite && abs(v.v[$0] - v.v[0]) <= 4 * (v.e[$0] + v.e[0]) + 1e-12 }
    }

    /// `5x-x = 5-0`: a number that no whole or half `x` gives.
    func isMeantAsNumber(_ old: Expr, _ new: Expr) -> Bool {
        guard isElementary(old), isElementary(new), old.variables.count == 1, let x = old.variables.first, !isAnswer(old), let f = algebra.form(old), algebra.expr(f).size(limit: 60) < old.size(limit: 60) else { return false }
        let roots = solver.solve(old, new, for: x)
        return !roots.hasMany && roots.isComplete && !roots.roots.contains { abs($0.value * 2 - ($0.value * 2).rounded()) < 1e-9 }
    }

    /// Whether `a = b` may be the next equation to solve, for a whole number comes out.
    func hasWholeRoot(_ a: Expr, _ b: Expr) -> Bool {
        let names = a.variables.union(b.variables)
        guard names.count == 1, let x = names.first else { return true }
        let roots = solver.solve(a, b, for: x)
        return roots.hasMany || !roots.isComplete || roots.roots.contains { abs($0.value - $0.value.rounded()) < 1e-9 }
    }

    // MARK: One line: expression = result

    /// Whether `a = b` is meant as a result, although it is wrong, and not as an equation to solve.
    func isResult(_ a: Expr, _ b: Expr, _ diagnosis: Diagnosis) -> Bool {
        let weight = diagnosis.mistake.weight
        if a.hasLongSum || b.hasLongSum, isSeriesClaim(a, b, diagnosis) || diagnosis.mistake.kind == .divisionByZero { return true }
        if isWrongRule(a, b, diagnosis) { return true }
        guard isElementary(a, letters: 5) else { return weight >= 5 && (a.variables.count > 1 || a.isComplex) && Self.slips.contains(diagnosis.mistake.kind) }
        // Everything else on the page is of this kind.
        if state.results > 0, state.results > (state.known.isEmpty ? 0 : 1), weight >= 2, !isAnswer(a) { return true }
        // Nobody poses an equation with like terms or factors that are not collected yet: 3x+4x = 12x, 2x\cdot 5x = 10x. |-2x-6| = -x and \sqrt{4x+12} = x are equations.
        if isAnswer(b), !isAnswer(a), a.terms.allSatisfy({ algebra.form($0)?.top.terms.count == 1 && !hasInside($0) }), let f = algebra.form(a), f.top.terms.count == 1, f.bottom.isOne { return true }
        if case .quotient = b, a.terms.count > 1, a.variables.count > 2, a.terms.allSatisfy({ if case .quotient = $0.unsigned.1 { return true } else { return false } }) { return true }
        guard diagnosis.isExplained, weight >= 3 else { return false }
        guard a.variables.count == 1, let x = a.variables.first else {
            // ug = g^{-1}u is an equation. (a+b)^{2} = a^{2}+b^{2} is not.
            if diagnosis.mistake.kind == .addedFractions || isExpansion(a, b) { return true }
            return weight >= 5 && Self.slips.contains(diagnosis.mistake.kind)
        }
        // (x+2)^{2} = x^{2}+4 only holds for 0, so there is nothing to solve.
        let roots = solver.solve(a, b, for: x)
        guard !roots.hasMany, !roots.isEverything else { return false }
        // 2x+3 = 5x and 4^{x} = 2\cdot 2^{x} hold for 1 and are equations; x^{2}\cdot x^{3} = x^{6} holds for 1 whatever the slip. \sqrt{4x} = 2x is an equation.
        let isOneTerm = a.terms.count == 1 && b.terms.count == 1 && diagnosis.mistake.kind != .rootOfProduct && !(a + b).contains { if case .sum = $0 { return $0 != a + b } else if case .power(_, let n) = $0 { return !n.variables.isEmpty } else { return false } }
        if roots.roots.allSatisfy({ abs($0.value) < 1e-9 || isOneTerm && abs(abs($0.value) - 1) < 1e-9 }), roots.roots.count + (weight >= 5 ? 0 : 1) <= 2 { return !roots.roots.isEmpty || weight >= 5 || isExpansion(a, b) }
        return diagnosis.mistake.kind == .powerOfSum && weight >= 5 && roots.roots.contains { abs($0.value) < 1e-9 }
    }

    /// Whether a sum with letters stands inside of a term, or a letter between bars.
    private func hasInside(_ term: Expr) -> Bool {
        term.contains { (e: Expr) in
            switch e {
            case .sum, .function(.abs, _): return !e.variables.isEmpty
            default: return false
            }
        }
    }

    /// `(a+b)(a-b) = a^{2}+b^{2}`: brackets on the left, and on the right the same terms as in the expansion, but for signs and numbers.
    private func isExpansion(_ a: Expr, _ b: Expr) -> Bool {
        guard a.terms.count == 1, a.factors.filter({ $0.terms.count > 1 }).count > 1 || { if case .power(let base, _) = a { return base.terms.count > 1 } else { return false } }(), b.terms.count > 1,
              let f = algebra.form(a), let g = algebra.form(b), f.bottom.isOne, g.bottom.isOne else { return false }
        return Set(g.top.terms.keys) == Set(f.top.terms.keys)
    }

    /// `y = \ln(ab)` and `y = \ln a\cdot\ln b`. With one letter, `y = \sqrt{x+4}` and `y = \sqrt{x}+2` can be two curves.
    func isWrongRule(from old: Expr, to new: Expr) -> Bool {
        guard old.variables.count > 1, old.variables == new.variables, case .different(let found?) = identity.compare(old, new) else { return false }
        return found.isExplained && found.mistake.weight >= 5 && (Self.slips.contains(found.mistake.kind) || found.mistake.kind == .invertedWrongFraction)
    }

    private static let slips: Set<MistakeKind> = [
        .powerOfSum, .crossTerm, .rootOfSum, .logOfSum, .logOfProduct, .logOfPower, .logQuotient, .functionOfSum, .unlikeTerms, .addedFractions, .partialDistribution, .minusNotDistributed, .imaginarySquare, .complexNumber, .illegalCancel, .powerOfProduct, .multipliedExponents,
        .addedExponents, .trigIdentity, .rootOfProduct, .absoluteValue, .invertedWrongFraction, .logBase, .fractionalExponent,
    ]

    // MARK: Values that are given

    /// The plain values in a claim: `m = 2, v = 3`.
    func plainValues(_ claim: Claim) -> [String: Expr] {
        if case .any = claim { return [:] }
        var values: [String: Expr] = [:]
        for chain in claim.chains {
            guard let name = chain.solvedName, let value = chain.right?.expr, isPlain(value), !isRepeating(value) else { return [:] }
            values[name] = value
        }
        return values
    }

    /// `5`, `-\frac{1}{2}`, `2\frac{1}{2}`, `3\sqrt{2}` or `1.6\cdot 10^{-19}`, but no calculation.
    func isPlain(_ value: Expr) -> Bool {
        if let share = value.unsigned.1.percentage { return share.rational != nil }
        switch value.unsigned.1 {
        case .number, .decimal, .list(.mixed, _): return true
        case .degrees(let angle): return isPlain(angle)
        case .quotient(.number(let a), .number(let b)): return a.isInteger && b.isInteger && !b.isOne && a.divided(by: b)?.bottom == b.top
        default: break
        }
        // 9\pi, 3\sqrt{2}
        func isSurd(_ e: Expr) -> Bool { if case .root(let a, .two) = e { return a.rational?.isInteger == true } else { return e == .pi } }
        if isSurd(value.unsigned.1) { return true }
        guard case .product(let all) = value.unsigned.1, all.count == 2, all[0].rational != nil else { return false }
        if case .power(.number(10), let n) = all[1] { return n.int != nil }
        return isSurd(all[1])
    }

    /// `0.\overline{3}`: the start of a calculation, not a value to put in.
    func isRepeating(_ value: Expr) -> Bool { if case .number(let number) = value { return !number.isInteger } else { return false } }

    /// `x = 0` below `x = 2, x = 3` for `y = x^{2}-5x+6` and `y = 0`: the last point of the curve is complete, and the next one comes. The curve, if that is so.
    func nextPoint(_ values: [String: Expr]) -> Chain? {
        guard values.count == 1, let (name, value) = values.first, let claim = state.claim?.written, isSolved(claim) else { return nil }
        // x_{1} = 2, x_{2} = 3
        let numbered = state.trail.values.filter { $0.key.hasPrefix(name + "_{") }, isNumbered = !numbered.isEmpty && claim.variables.isSubset(of: numbered.keys)
        guard isNumbered || single(claim) == name else { return nil }
        let current = isNumbered ? Claim.any(numbered.values.map { .chain(Chain(.variable(name), .equal, $0)) }) : claim
        return state.known.last { curve in
            guard curve.isEquation, curve.exprs.count == 2, curve.variables.count == 2, curve.variables.contains(name), !curve.exprs.contains(where: { $0.usesCalculus || $0.hasOpenPart || $0.hasMatrix }),
                  let other = curve.variables.first(where: { $0 != name }), let at = state.given[other], at.variables.isEmpty else { return false }
            let last = Claim.chain(curve.replacing([other: at])), fit = fit(last, current)
            // A single x = 2 leaves room for a second solution, but hardly for zero.
            guard fit == .same || value.isZero && { if case .narrower = fit { return true } else { return false } }() else { return false }
            return !includes(last, name, number(value))
        }
    }

    /// Lines that begin the next calculation with the same letters. What was worked out before no longer counts.
    mutating func restarts(_ new: Claim, _ step: Step) -> Bool {
        guard !step.isDerived, let chain = new.chain ?? new.chains.first else { return false }
        let values = plainValues(new), trails = state.trails
        defer { if state.claim?.line == line { state.trails = [:] } else { state.trails = trails } }
        if !values.isEmpty {
            if let curve = nextPoint(values) {
                state.known.removeAll { fact in fact != curve && fact.variables.isSubset(of: curve.variables) }
                state.known += new.facts
                if let name = curve.solvedName, let body = curve.right?.expr { state.scope.values[name] = body }
                (state.found, state.given, state.trail) = (values, values, Trail(new, line: line, values: state.trail.values))
                (state.claim, state.origin, state.pending, state.solved, state.worked) = (Strand(written: new, line: line), nil, [], 0, [])
                return true
            }
            // m = 4 after m = 2
            guard values.contains(where: { name, value in state.given[name].map { !identity.compare($0, value, explains: false).isEqual } ?? false }) else { return false }
            let names = Set(state.given.keys)
            state.known.removeAll { fact in fact.variables.isSubset(of: names) || fact.solvedName.map { name in values[name] != nil || state.given[name] == nil && fact.right?.expr.variables.isEmpty == true } ?? false }
            // 2.\ a = 5, c = 13: the b of the first exercise is gone as well.
            state.found = step.isLabelled ? values : state.given.merging(values) { $1 }
            (state.given, state.worked) = (state.found, [])
            state.known += new.facts
            (state.claim, state.origin, state.pending, state.solved) = (Strand(written: new, line: line), nil, [], 0)
            return true
        }
        if isNextEquation(new) {
            (state.found, state.given) = ([:], [:])
            (state.claim, state.origin, state.pending, state.solved, state.known) = (Strand(written: new, line: line), new, [], 0, [chain])
            return true
        }
        guard new.chain != nil, chain.isEquation, chain.variables.count > 1, !chain.exprs.contains(where: { $0.usesCalculus || $0.hasOpenPart }) else { return false }
        // The formula again
        if let name = chain.solvedName, state.found[name] != nil || state.given[name] != nil, let current = state.claim, current.written != new, state.known.contains(where: { $0.solvedName == name && $0.right?.expr == chain.right?.expr }) {
            (state.found[name], state.given[name], state.scope.values[name]) = (nil, nil, nil)
            state.known.removeAll { $0.solvedName == name }
            state.known.append(chain)
            (state.claim, state.origin, state.pending, state.solved) = (Strand(written: new, line: line), nil, [], 0)
            return true
        }
        // x-y = 3 cannot hold for the x and y from above, so it is about other ones. x-y = 4-1 is a calculation with them.
        guard !state.found.isEmpty, !(chain.exprs[1].variables.isEmpty && chain.exprs[1].terms.count > 1), chain.solvedName.map({ name in state.known.contains { $0.solvedName == name && $0.right?.expr.variables.isEmpty == false } }) ?? true else { return false }
        let known = state.known.filter(\.isEquation) + state.found.map { Chain(.variable($0.key), .equal, $0.value) }
        guard chain.variables.isSubset(of: known.flatMap(\.exprs).variables), !known.contains(where: { fit(.chain($0), new) == .same }), let points = points(known), holds(new, at: points) == false, rowWithValue(new, known) == nil else { return false }
        state.known = state.known.dropFirst(state.solved).filter { fact in fact.solvedName.map { state.found[$0] == nil || fact.exprs[1].variables.isEmpty == false } ?? true } + [chain]
        (state.found, state.given, state.worked) = ([:], [:], [])
        (state.claim, state.origin, state.pending, state.solved) = (Strand(written: new, line: line), nil, [], 0)
        return true
    }

    /// `5x = 10` below `x = 4` and `y = 2x+1 = 9`: the page has moved on from `x`, and this one has another solution.
    /// Below `2x+3y = 6`, `y = 0` and `x = 3`, the line `3y = 6` is about the other axis.
    private func isNextEquation(_ new: Claim) -> Bool {
        guard let chain = new.chain, chain.isEquation, chain.exprs.count == 2, chain.solvedName == nil, chain.exprs[1].variables.isEmpty, chain.variables.count == 1, let x = chain.variables.first, let value = state.given[x] ?? state.found[x], isPlain(value), !value.isZero,
              let claim = state.claim?.written, isSolved(claim), !claim.variables.contains(x), !chain.exprs.contains(where: { $0.usesCalculus || $0.hasOpenPart || $0.steps > 3 }) else { return false }
        if case .different = measure(chain.exprs[0].replacing(x, with: value), chain.exprs[1]) { return hasWholeRoot(chain.exprs[0], chain.exprs[1]) }
        return false
    }

    /// School algebra: few letters without indices, and nothing that hides a relation between them.
    func isElementary(_ e: Expr, letters: Int = 3) -> Bool {
        let names = e.variables
        return names.count <= letters && names.allSatisfy { $0.utf8.count == 1 } && !e.usesCalculus && !e.hasOpenPart && !e.hasMatrix && !e.isComplex && e.size(limit: 60) < 60 && names.isDisjoint(with: state.scope.values.keys)
    }

    /// `2x+h = 2x`: what is left once `h` is zero.
    func isLimitStep(_ old: Expr, _ new: Expr) -> Bool {
        let lost = old.variables.subtracting(new.variables)
        guard lost.count == 1, let h = lost.first, let f = algebra.form(old) else { return false }
        return identity.compare(algebra.expr(f).replacing(h, with: .zero), new, explains: false).isEqual
    }

    /// Whether a line says something on the side: `x \neq 2`, `2+3 = 5` or a formula that always holds.
    func isAside(_ chain: Chain) -> Bool {
        if chain.relations.allSatisfy({ $0 == .unequal || $0.isInequality }) { return true }
        if chain.variables.isEmpty { return true }
        return chain.isEquation && algebra.form(chain.exprs[0] - chain.exprs[1])?.isZero == true
    }

    /// With the values that were given put in, if nothing else is left.
    func atGivenValues(_ e: Expr) -> Expr? {
        guard !state.given.isEmpty, !e.variables.isEmpty, e.variables.isSubset(of: state.given.keys), !e.usesCalculus, !e.hasOpenPart else { return nil }
        return e.replacing(state.given)
    }
}
