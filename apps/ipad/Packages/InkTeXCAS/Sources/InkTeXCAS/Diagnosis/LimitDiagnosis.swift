import Foundation

/// Explains a wrong limit: by the form that comes up when the value is put in, and by what the student did about it.
struct LimitDiagnosis {
    let algebra: Algebra
    let budget: Budget
    let body: Expr
    let x: String
    let to: Expr
    let side: Int

    /// - Parameter old: A limit, alone or with a number in front.
    init?(_ old: Expr, _ algebra: Algebra, _ budget: Budget) {
        guard let (body, x, to, side) = old.asLimit else { return nil }
        (self.algebra, self.budget, self.body, self.x, self.to, self.side) = (algebra, budget, body, x, to, side)
    }

    private func value(_ e: Expr, side other: Int? = nil) -> Expr? { e.exactLimit(by: x, to: to, side: other ?? side, algebra) }
    private var variable: String { Expr.variable(x).inline }
    private var form: LimitForm? { LimitForm(of: body, by: x, to: to, side: side, algebra) }
    private var isAtInfinity: Bool { to.isInfinite }
    /// `x\to 2` in dollars
    private var place: String { "$\(x)\\to \(to.latex)$" }

    func explain(_ new: Expr) -> Diagnosis {
        let right = value(body)
        if let (other, y, target, _) = new.asLimit, y == x, target == to { return step(to: other, right) }
        let mistake = self.mistake(new, right)
        return Diagnosis(mistake: mistake, correction: right.map { $0.isInfinite ? $0 : algebra.neat($0) }?.latex ?? (approachesNothing ? "\\text{does not exist}" : nil), right: right)
    }

    private var approachesNothing: Bool {
        switch body.approach(by: x, to: to, side: side, algebra) {
        case .split, .swings: return true
        default: return false
        }
    }

    // MARK: A wrong value

    private func mistake(_ new: Expr, _ right: Expr?) -> Mistake {
        guard let right else { return withoutValue() }
        return barsOpened(new) ?? directValue(new) ?? highestPowers(new) ?? sameInside(new) ?? geometric(right) ?? sign(new, right) ?? byForm(new) ?? general(new, right)
    }

    /// Why there is no limit at all.
    func withoutValue() -> Mistake {
        switch body.approach(by: x, to: to, side: side, algebra) {
        case .split(let below, let above):
            return Mistake(.limit, "Look at both sides of \(to.inline): from the left, \(body.inline) goes to \(below.inline), and from the right to \(above.inline).", weight: 6)
        case .swings(let part): return Mistake(.limit, "\(part.inline) keeps going up and down, so it does not settle on one value.", weight: 6)
        default: return byForm(nil) ?? Mistake(.limit, "Check this limit again.", weight: 2)
        }
    }

    /// `\frac{|x-2|}{x-2}` from the left, with the bars left out
    private func barsOpened(_ new: Expr) -> Mistake? {
        guard side != 0, body.contains(where: \.isAbsolute) else { return nil }
        let other = body.withoutBars(by: x, to: to, side: -side, algebra)
        guard other != body, let wrong = value(other), algebra.isSameValue(wrong, new) else { return nil }
        var inside: Expr?
        body.visit { if case .function(.abs, let u) = $0, u.depends(on: x) { inside = u } }
        guard let u = inside else { return nil }
        let isNegative = Expr.function(.abs, u).withoutBars(by: x, to: to, side: side, algebra) == u.negated
        return Mistake(.absoluteValue, "\(side < 0 ? "Just below" : "Just above") \(to.inline), \(u.inline) is \(isNegative ? "negative" : "positive"), so \(Expr.function(.abs, u).inline) is \((isNegative ? u.negated : u).inline).", weight: 6)
    }

    /// Nothing stops you from putting the value in.
    private func directValue(_ new: Expr) -> Mistake? {
        guard !isAtInfinity, form == nil, !new.isInfinite, algebra.form(body.replacing(x, with: to)) != nil else { return nil }
        if let half = halfPut(new) { return half }
        return DerivativeDiagnosis(algebra: algebra, budget: budget).explain(value: new, of: body, at: [x: to]).mistake
    }

    /// Only one of the letters was replaced, so that the value of one term is missing.
    private func halfPut(_ new: Expr) -> Mistake? {
        let terms = body.terms
        guard terms.count > 1 else { return nil }
        for (k, term) in terms.enumerated() where term.depends(on: x) {
            let rest = Expr.add(terms.enumerated().filter { $0.offset != k }.map(\.element)).replacing(x, with: to)
            guard !term.replacing(x, with: to).isZero, Compare.values(rest, new).isEqual else { continue }
            return Mistake(.substitution, "Put $\(x)=\(to.latex)$ into every term, also into \(term.unsigned.1.inline).", weight: 5)
        }
        return nil
    }

    /// A fraction of polynomials for large x
    private func highestPowers(_ new: Expr) -> Mistake? {
        guard isAtInfinity, case .quotient(let p, let q) = body.unsigned.1, let above = leading(p), let below = leading(q), above.power > 0, below.power > 0 else { return nil }
        func power(_ n: Int) -> String { Expr.raise(.variable(x), Expr(n)).inline }
        let start = "For large \(variable) only the highest powers count: \(power(above.power)) above and \(power(below.power)) below. "
        if above.power < below.power { return Mistake(.limitAtInfinity, start + "The denominator grows faster.", weight: 6) }
        if above.power > below.power {
            if new.isInfinite { return Mistake(.limitAtInfinity, "Check the sign of the terms with the highest power for \(place).", weight: 6) }
            return Mistake(.limitAtInfinity, start + "The numerator grows faster.", weight: 6)
        }
        return Mistake(.limitAtInfinity, "For large \(variable) only the terms with the highest power \(power(above.power)) count. Compare their coefficients.", weight: 6)
    }

    private func leading(_ e: Expr) -> (power: Int, value: Expr)? {
        guard let f = algebra.form(e), f.isPolynomial, f.atoms.allSatisfy({ $0 == algebra.atom(.variable(x)) || !algebra.atoms[$0].depends(on: x) }) else { return nil }
        let all = f.top.coefficients(in: algebra.atom(.variable(x)))
        return all.last.map { (all.count - 1, algebra.expr(Fraction($0))) }
    }

    /// `\left(\frac{3}{2}\right)^{n}`
    private func geometric(_ right: Expr) -> Mistake? {
        guard to == .infinity, case .power(let base, .variable(x)) = body, let value = algebra.form(base)?.constant, value.magnitude != .one else { return nil }
        if right.isInfinite { return Mistake(.limitAtInfinity, "The base \(base.inline) is greater than $1$, so \(body.inline) keeps growing.", weight: 6) }
        return Mistake(.limitAtInfinity, "The base \(base.inline) is between $\(value.isNegative ? "-1" : "0")$ and $1$, so \(body.inline) gets closer and closer to $0$.", weight: 6)
    }

    /// `\frac{\sin 5x}{3x} = \frac{1}{3}`: the limit of `\frac{\sin u}{u}` with different u above and below.
    private func sameInside(_ new: Expr) -> Mistake? {
        guard to.isZero, new.variables.isEmpty else { return nil }
        var found: Mistake?
        body.visit { node in
            guard found == nil, let (u, rule, plain) = waveOrPower(node), u != .variable(x), let k = algebra.form(.quotient(u, .variable(x)))?.constant, !k.isOne else { return }
            guard let wrong = value(body.map { $0 == node ? plain : $0 }), algebra.isSameValue(wrong, new) else { return }
            found = Mistake(.limitIndeterminate, "$\(rule)$ only goes to $1$ with the same $u$ above and below. Here $u=\(u.latex)$.", weight: 6)
        }
        return found
    }

    private func waveOrPower(_ e: Expr) -> (Expr, String, Expr)? {
        switch e {
        case .function(let name, let u) where [.sin, .tan, .arcsin, .arctan, .sinh].contains(name): return (u, "\\frac{\(Expr.function(name, .variable("u")).latex)}{u}", .function(name, .variable(x)))
        case .power(.constant(.e), let u): return (u, "\\frac{e^{u}-1}{u}", .power(.e, .variable(x)))
        case .function(.exp, let u): return (u, "\\frac{e^{u}-1}{u}", .function(.exp, .variable(x)))
        default: return nil
        }
    }

    /// The right size with the wrong sign, or the value on the other side.
    private func sign(_ new: Expr, _ right: Expr) -> Mistake? {
        let isTurned = algebra.isSameValue(right.negated, new) || right.isInfinite && new.isInfinite
        if isTurned, !isAtInfinity, side != 0, case .quotient(_, let q) = body.unsigned.1, value(q)?.isZero == true {
            let isNegative = Expr.function(.abs, q).withoutBars(by: x, to: to, side: side, algebra) == q.negated
            return Mistake(.wrongSign, "Check the sign: \(side < 0 ? "just below" : "just above") \(to.inline), \(q.inline) is \(isNegative ? "negative" : "positive").", weight: 6)
        }
        if isAtInfinity, !["n", "k", "m", "N"].contains(x), form != .infinityMinusInfinity, let other = body.exactLimit(by: x, to: to.negated, side: 0, algebra), other != right, algebra.isSameValue(other, new) {
            return Mistake(.limitAtInfinity, "This is the limit for the other direction. Here \(variable) goes to \(to.inline).", weight: 6)
        }
        if side != 0, let other = value(body, side: -side), !algebra.isSameValue(other, right), algebra.isSameValue(other, new) {
            return Mistake(.limit, "This is the limit from the \(side < 0 ? "right" : "left"). Here \(variable) comes from the \(side < 0 ? "left" : "right").", weight: 6)
        }
        guard isTurned else { return nil }
        return right.isInfinite ? Mistake(.limitAtInfinity, "Check the sign: which way does \(body.inline) go for \(place)?", weight: 4) : Mistake(.wrongSign, "Check the sign of this limit.", weight: 4)
    }

    /// What to do about the form that comes up.
    private func byForm(_ new: Expr?) -> Mistake? {
        guard let form else { return nil }
        let start = "Putting the value in gives $\(form.latex)$, which says nothing yet. "
        switch form {
        case .zeroOverZero:
            if !isAtInfinity, case .quotient(let p, let q) = body.unsigned.1, leading(p) != nil, leading(q) != nil {
                let gap = algebra.form(.variable(x) - to).map(algebra.expr) ?? .variable(x) - to
                return Mistake(.limitIndeterminate, start + "Cancel the common factor \(gap.inline) first.", weight: 5)
            }
            return Mistake(.limitIndeterminate, start + "Cancel a common factor or use l'Hôpital's rule.", weight: 5)
        case .infinityOverInfinity: return Mistake(.limitAtInfinity, start + "Compare how fast the two parts grow, or use l'Hôpital's rule.", weight: 5)
        case .zeroTimesInfinity: return Mistake(.limitIndeterminate, start + "Write the product as a fraction and use l'Hôpital's rule.", weight: 5)
        case .infinityMinusInfinity:
            let hasRoot = body.contains { if case .root = $0 { return true } else { return false } }
            return Mistake(.limitAtInfinity, start + (hasRoot ? "Multiply and divide by the sum of the two parts." : body.contains { if case .quotient = $0 { return true } else { return false } } ? "Put the two parts over one denominator." : "The part that grows faster decides."), weight: 5)
        case .oneToInfinity, .zeroToZero, .infinityToZero:
            guard case .power(let a, let n) = body.unsigned.1 else { return nil }
            return Mistake(.limitIndeterminate, start + "Take the logarithm: find the limit of \(Expr.product([n, .function(.ln, a)]).inline) first. It is the exponent of $e$.", weight: 5)
        case .pole:
            guard case .quotient(let p, let q) = body.unsigned.1, let above = value(p), new?.isInfinite != true else { return nil }
            return Mistake(.limit, "\(q.inline) goes to $0$ here while \(p.variables.isEmpty ? "the numerator is" : "\(p.inline) goes to") \(above.inline), so the quotient grows without bound.", weight: 5)
        }
    }

    private func general(_ new: Expr, _ right: Expr) -> Mistake {
        let kind: MistakeKind = isAtInfinity ? .limitAtInfinity : .limit
        if right.isInfinite { return Mistake(kind, "\(body.inline) grows without bound here, so the limit is not a number.", weight: 4) }
        if let clue { return Mistake(kind, clue, weight: 5) }
        return Mistake(kind, (new.isInfinite ? "This limit is a number. " : "") + "What does each part of \(body.inline) do for \(place)?", weight: 4)
    }

    /// What one part does: `e^{-0.2t}` in `100(1-e^{-0.2t})`, or the denominator of `\frac{5}{x^{2}}`
    private var clue: String? {
        /// The exponent of `e^{-x}` and `2^{x}`
        func exponent(_ e: Expr) -> Expr? {
            switch e {
            case .function(.exp, let n): return n
            case .power(let a, let n) where !a.depends(on: x) && n.depends(on: x): return n
            default: return nil
            }
        }
        if let n = exponent(body) { return n == .variable(x) ? nil : value(n).map { "For \(place), the exponent \(n.inline) goes to \($0.inline)." } }
        func isSmall(_ e: Expr) -> Bool {
            if case .quotient(let p, let q) = e, e != body.unsigned.1, !p.depends(on: x), q.depends(on: x) { return value(e)?.isZero == true }
            return exponent(e) != nil && value(e)?.isZero == true
        }
        var small: Expr?
        body.visit { if small == nil, isSmall($0) { small = $0 } }
        if let small { return "For \(place), \(small.inline) goes to $0$. Look at what is left." }
        guard case .quotient(let p, let q) = body.unsigned.1, !p.depends(on: x), value(q)?.isInfinite == true else { return nil }
        return "For \(place), the denominator \(q.inline) grows without bound, while the numerator stays \(p.inline)."
    }

    // MARK: From one limit to the next

    private func limit(_ e: Expr) -> Expr { .limit(e, by: x, to: to, side: side) }

    private func step(to other: Expr, _ right: Expr?) -> Diagnosis {
        if let result = cancelled(other) ?? hospital(other) ?? divided(other) { return result }
        var plain = algebra.form(body.withSharedFactorials(algebra)).map(algebra.expr) ?? body
        // With the denominator of the student, if there is nothing to cancel
        if case .quotient(_, let s) = other, s.depends(on: x), Compare.values(plain, body).isEqual, plain.size(limit: 60) >= body.size(limit: 60), let top = algebra.form(.multiply([body, s])).map(algebra.expr), top.size(limit: 20) < 20 {
            if case .quotient = top {} else { plain = .quotient(top, s) }
        }
        // Not the line above once more
        let correction = plain == body ? nil : limit(plain).latex
        if let k = algebra.form(.quotient(other, body))?.constant, !k.isNegative, !k.isZero {
            return Diagnosis(mistake: Mistake(.coefficient, "The numbers do not fit: this is \(Expr(k).inline) times the limit above.", weight: 5), correction: correction, right: right)
        }
        let explains = ExpressionDiagnosis(algebra: algebra, budget: budget)
        // Only the numerator is new, or only the denominator.
        if case .quotient(let p, let q) = body, case .quotient(let r, let s) = other {
            let isAbove = algebra.form(q) == algebra.form(s), isBelow = algebra.form(p) == algebra.form(r)
            if isAbove || isBelow, let slip = isAbove ? explains.explain(p, r) : explains.explain(q, s), slip.isExplained, slip.mistake.weight >= 3 {
                let part = slip.right ?? (isAbove ? p : q)
                return Diagnosis(mistake: slip.mistake, correction: slip.right == nil ? correction : limit(isAbove ? .quotient(part, s) : .quotient(r, part)).latex, right: right)
            }
            if algebra.form(.multiply([body, other]))?.constant?.isOne == true { return Diagnosis(mistake: Mistake(.limit, "This fraction is upside down.", weight: 6), correction: correction, right: right) }
            // (x-3)(x-2) for x^{2}-x-6
            for (old, new, isAlone) in [(p, r, isAbove), (q, s, isBelow)] where isAlone && new.factors.filter({ $0.terms.count > 1 }).count > 1 {
                guard let was = algebra.form(old), let now = algebra.form(new), was != now, now.isPolynomial, was.isPolynomial else { continue }
                return Diagnosis(mistake: Mistake(.factoring, "Multiply out to check: \(new.inline) is \(algebra.expr(now).inline).", weight: 5), correction: correction, right: right)
            }
        }
        if let slip = explains.explain(body, other), slip.isExplained, slip.mistake.weight >= 3 { return Diagnosis(mistake: slip.mistake, correction: slip.correction ?? correction, right: right) }
        if let found = Difference(algebra: algebra).describe(body, other), found.weight > 1 { return Diagnosis(mistake: found, correction: correction, right: right) }
        return Diagnosis(mistake: Mistake(.limit, "This is another limit than the one above. Check the step from \(body.inline).", weight: 3), correction: right?.latex, right: right)
    }

    /// Slips in making a fraction shorter: the wrong factor stays, or the bracket with the root keeps its sign.
    private func cancelled(_ other: Expr) -> Diagnosis? {
        guard case .quotient(let p, let q) = body else { return nil }
        func same(_ a: Expr, _ b: Expr) -> Bool { Compare.values(a, b).isEqual }
        func found(_ hint: String, _ right: Expr) -> Diagnosis { Diagnosis(mistake: Mistake(.illegalCancel, hint, weight: 6), correction: limit(right).latex, right: value(body)) }
        let factors = p.unsigned.1.factors.filter { $0.depends(on: x) }
        if factors.count == 2, let k = factors.firstIndex(where: { same($0, q) }), same(factors[k], other) {
            let rest = Expr.multiply(p.factors.enumerated().filter { !same($0.element, q) }.map(\.element))
            return found("Cancelling $\(q.latex)$ leaves the other factor $\(factors[1 - k].latex)$.", rest)
        }
        // \frac{x-1}{x^{2}-1} = \frac{1}{x-1}
        let below = (algebra.form(q).flatMap(algebra.factored) ?? q).unsigned.1.factors.filter { $0.depends(on: x) }
        if below.count == 2, let k = below.firstIndex(where: { same($0, p) }), !same(below[1 - k], p), same(.quotient(.one, below[k]), other) || same(.quotient(.minusOne, below[k]), other) {
            return found("Cancelling $\(p.latex)$ leaves the other factor $\(below[1 - k].latex)$ in the denominator.", algebra.form(.quotient(p, q)).map(algebra.expr) ?? .quotient(.one, below[1 - k]))
        }
        for part in [p, q] {
            guard case .sum(let all) = part, all.count == 2, all.contains(where: { if case .root = $0.unsigned.1 { return true } else { return false } }) else { continue }
            let partner = Expr.sum([all[0], all[1].negated]), whole = algebra.form(.product([part, partner])).map(algebra.expr)
            guard let whole, let ratio = algebra.form(.quotient(part == p ? whole : p, part == p ? q : whole)).map(algebra.expr), same(.product([other, part]), .product([body, partner])) else { continue }
            return found("The bracket that stays has the other sign, for $\\left(\(part.latex)\\right)\\left(\(partner.latex)\\right)=\(whole.latex)$.", part == p ? .divide(ratio, partner) : .multiply([ratio, partner]))
        }
        return nil
    }

    /// The slip in a step that is none of the usual ones, although both limits happen to be the same: `\frac{1/x}{1/x^{2}}` for `\frac{\ln x}{1/x}`, or `x^{2}+1` for `\frac{x^{2}+x}{x}`
    func byChance(_ new: Expr) -> Diagnosis? {
        guard let (other, y, target, _) = new.asLimit, y == x, target == to else { return nil }
        if let slip = offTerm(other) { return slip }
        let isFraction = { if case .quotient = other.unsigned.1 { return true } else { return false } }()
        // With the common factor gone, one term is off.
        let least = algebra.form(body)?.isPolynomial == true ? 3 : 5
        if !isFraction, let slip = ExpressionDiagnosis(algebra: algebra, budget: budget).explain(body, other), slip.isExplained, slip.mistake.weight >= least {
            return Diagnosis(mistake: slip.mistake, correction: limit(slip.right ?? algebra.form(body).map(algebra.expr) ?? body).latex, right: value(body))
        }
        return cancelled(other) ?? hospital(other) ?? divided(other)
    }

    /// `2+\frac{1}{n}` for `\frac{2n^{2}+1}{n^{2}}`
    private func offTerm(_ other: Expr) -> Diagnosis? {
        guard case .quotient(let p, let q) = body, q.terms.count == 1, p.terms.count > 1, p.terms.count == other.terms.count, q.depends(on: x) else { return nil }
        let right = p.terms.map { term in algebra.form(.quotient(term, q)).map(algebra.expr) ?? .quotient(term, q) }
        let off = right.indices.filter { !Compare.values(right[$0], other.terms[$0]).isEqual }
        guard off.count == 1, case let k = off[0], !Compare.values(p.terms[k], other.terms[k]).isEqual else { return nil }
        return Diagnosis(mistake: Mistake(.illegalCancel, "\(p.terms[k].inline) divided by \(q.inline) is not \(other.terms[k].inline).", weight: 6), correction: limit(.add(right)).latex, right: value(body))
    }

    /// `\frac{3+2}{1-\frac{4}{x}}` for `\frac{3x+2}{x-4}`: every term is divided by the power of `x`.
    private func divided(_ other: Expr) -> Diagnosis? {
        guard isAtInfinity, case .quotient(let p, let q) = body, case .quotient(let r, let s) = other, let degree = leading(q)?.power, degree > 0, leading(p) != nil else { return nil }
        for k in 1...min(degree, 4) {
            let factor = Expr.raise(.variable(x), Expr(k))
            func over(_ e: Expr) -> Expr { .add(e.terms.map { algebra.form(.quotient($0, factor)).map(algebra.expr) ?? .quotient($0, factor) }) }
            let (above, below) = (over(p), over(q)), isAbove = Compare.values(above, r).isEqual
            guard isAbove != Compare.values(below, s).isEqual else { continue }
            let part = isAbove ? q : p
            guard part.terms.count > 1 else { return nil }
            return Diagnosis(mistake: Mistake(.limitAtInfinity, "The \(isAbove ? "numerator" : "denominator") was divided by \(factor.inline). Divide every term of the \(isAbove ? "denominator" : "numerator") \(part.inline) by \(factor.inline) as well.", weight: 6), correction: limit(.quotient(above, below)).latex, right: value(body))
        }
        return nil
    }

    /// Slips in l'Hôpital's rule, where the derivatives of numerator and denominator can be told apart.
    private func hospital(_ other: Expr) -> Diagnosis? {
        guard case .quotient(let p, let q) = body, p.depends(on: x), q.depends(on: x), !body.hasUnknownFunction else { return nil }
        let explains = DerivativeDiagnosis(algebra: algebra, budget: budget), (above, below) = (explains.result(p, by: [x]), explains.result(q, by: [x]))
        guard !above.isUndefined, !below.isUndefined else { return nil }
        let (r, s): (Expr, Expr) = { if case .quotient(let r, let s) = other { return (r, s) } else { return (other, .one) } }()
        func same(_ a: Expr, _ b: Expr) -> Bool { Compare.values(a, b).isEqual }
        func found(_ kind: MistakeKind, _ hint: String, _ correction: Expr? = nil) -> Diagnosis { Diagnosis(mistake: Mistake(kind, hint, weight: 6), correction: (correction ?? limit(.divide(above, below))).latex, right: value(body)) }
        let rule = "L'Hôpital's rule differentiates numerator and denominator separately"
        // \frac{(2+h)^{2}-4}{h} happens to have the derivative 1.
        if !same(q, s), s.depends(on: x), same(body.differentiated(by: x), other) { return found(.limitIndeterminate, rule + ". The quotient rule does not belong here.") }
        let (isAbove, isBelow) = (same(above, r), same(below, s))
        if isAbove, isBelow {
            guard form != .zeroOverZero, form != .infinityOverInfinity else { return nil }
            let (top, bottom) = (value(p), value(q))
            let values = top.flatMap { top in bottom.map { " Here the numerator goes to \(top.inline) and the denominator to \($0.inline)." } } ?? ""
            return found(.limitIndeterminate, "L'Hôpital's rule only works for $\\frac{0}{0}$ and $\\frac{\\infty}{\\infty}$.\(values)", value(body) ?? limit(body))
        }
        if isAbove, same(q, s) { return found(.limitIndeterminate, rule + ": the denominator \(q.inline) as well.") }
        if isBelow, same(p, r) { return found(.limitIndeterminate, rule + ": the numerator \(p.inline) as well.") }
        // One derivative is right, or at least a known slip away: then it was this rule.
        let up = isAbove ? nil : explains.slip(p, x, r), down = isBelow ? nil : explains.slip(q, x, s)
        // \frac{2h}{h} for \frac{(x+h)^{2}-x^{2}}{h} comes from multiplying out.
        let isDifferenceQuotient = q == .variable(x) && (x == "h" || x.hasPrefix("\\Delta"))
        guard isAbove || up != nil, isBelow || down != nil || same(q, s) && !isDifferenceQuotient else {
            guard isAbove != isBelow, case .quotient = other, isAbove ? !same(p, r) : !below.variables.isEmpty else { return nil }
            let part = isAbove ? q : p
            return found(.derivative, "Check the derivative of the \(isAbove ? "denominator" : "numerator") \(part.inline).")
        }
        guard let slip = up ?? down else { return nil }
        return Diagnosis(mistake: Mistake(slip.kind, "Check the derivative of the \(up != nil ? "numerator" : "denominator"). " + slip.hint, weight: 6), correction: limit(.divide(above, below)).latex, right: value(body))
    }
}

extension Expr {
    /// The parts of a limit, with a number in front taken inside: `3\lim_{x\to 0}\frac{\sin x}{x}`.
    var asLimit: (body: Expr, x: String, to: Expr, side: Int)? {
        switch self {
        case .limit(let a, let x, let to, let side): return (a, x, to, side)
        case .negative(let a): return a.asLimit.map { ($0.body.negated, $0.x, $0.to, $0.side) }
        case .product(let all):
            guard let k = all.firstIndex(where: \.hasLimit), let inner = all[k].asLimit else { return nil }
            let rest = all.enumerated().filter { $0.offset != k }.map(\.element)
            guard rest.allSatisfy({ $0.variables.isEmpty && !$0.usesCalculus }) else { return nil }
            return (.multiply(rest + [inner.body]), inner.x, inner.to, inner.side)
        case .quotient(let a, let b):
            guard b.variables.isEmpty, !b.usesCalculus, let inner = a.asLimit else { return nil }
            return (.quotient(inner.body, b), inner.x, inner.to, inner.side)
        // \ln\lim u^{v} = \lim v\ln u
        case .function(.ln, let a):
            guard let inner = a.asLimit else { return nil }
            if case .power(let u, let n) = inner.body { return (.product([n, .function(.ln, u)]), inner.x, inner.to, inner.side) }
            return (.function(.ln, inner.body), inner.x, inner.to, inner.side)
        case .power(.constant(.e), let n): return n.asLimit.map { (.power(.e, $0.body), $0.x, $0.to, $0.side) }
        default: return nil
        }
    }
}
