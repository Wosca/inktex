import Foundation

/// Indefinite integrals: two of them are equal if their derivatives are, and what has no integral left needs a constant.
extension Identity {
    func integrals(_ old: Expr, _ new: Expr, _ explains: Bool) -> Verdict {
        guard let x = old.integrationVariable ?? new.integrationVariable else { return .unknown }
        // \int f\,du after a substitution is another variable altogether.
        if let y = new.integrationVariable, let z = old.integrationVariable, y != z { return .unknown }
        // \int\frac{x}{r^{3}}\,dx = -\frac{1}{r}: something here depends on x without saying so.
        if !new.depends(on: x), !new.variables.isEmpty, new.variables.isSubset(of: old.variables) { return .unknown }
        if old.hasInnerIntegral || new.hasInnerIntegral { return exponents(old, new, x, explains) }
        let a = old.differentiated(by: x), b = new.differentiated(by: x)
        guard !a.isUndefined, !b.isUndefined else { return .unknown }
        let verdict = a == b ? .equal : Compare.values(a, b)
        switch verdict {
        case .equal, .equalInPart:
            // Whatever is not in the integrand counts as the constant.
            if new.hasIndefiniteIntegral || !old.hasIndefiniteIntegral { return .equal }
            return hasConstant(new, for: old, x) ? .equal : .missingConstant
        case .different:
            // \int y\,dx: y may be a function of x.
            if !old.hasKnownIntegrands { return .unknown }
            guard explains else { return .different(nil) }
            return .different(explainIntegral(old, new, x, a, b))
        default: return .unknown
        }
    }

    /// `\int x\cos x\,dx = x\int\cos x\,dx`: only constants may stand in front.
    func movedOut(_ old: Expr, _ new: Expr) -> Diagnosis? {
        guard let a = old.aroundIntegral, let b = new.aroundIntegral, a.x == b.x, a.from == b.from, a.to == b.to, b.outside.depends(on: a.x), !a.outside.depends(on: a.x), let f = algebra.form(a.outside * a.body), f == algebra.form(b.outside * b.body) else { return nil }
        let (numbers, rest) = (b.outside.factors.filter { !$0.depends(on: a.x) }, b.outside.factors.filter { $0.depends(on: a.x) })
        let right = numbers.isEmpty ? nil : Expr.times(numbers + [.integral(.multiply(rest + b.body.factors), by: a.x, from: a.from, to: a.to)])
        return Diagnosis(mistake: Mistake(.integral, "Only a constant may be moved in front of the integral, and \(Expr.times(rest).inline) is not one.", weight: 7), correction: right?.latex, right: right, isOpen: right == nil)
    }

    private func hasConstant(_ new: Expr, for old: Expr, _ x: String) -> Bool {
        // \int(x^{2}+1)\,dx+C has it already.
        old.terms.contains(where: { Expr.isConstantOfIntegration($0.name ?? "") && new.terms.contains($0) }) || new.terms.contains { term in !term.depends(on: x) && !term.variables.isEmpty && !term.variables.isSubset(of: old.variables) } || new.variables.subtracting(old.variables).contains(where: Expr.isConstantOfIntegration)
    }

    /// `e^{\int 2\,dx} = e^{2x}`: here the integral stands for one antiderivative.
    private func exponents(_ old: Expr, _ new: Expr, _ x: String, _ explains: Bool) -> Verdict {
        var isKnown = true
        func worked(_ e: Expr) -> Expr {
            e.map { node in
                guard case .integral(let a, let y, nil, nil) = node else { return node }
                guard let f = a.antiderivative(by: y, algebra) else { isKnown = false; return node }
                return written(f, y)
            }
        }
        let (p, q) = (worked(old), worked(new))
        guard isKnown else { return .unknown }
        switch Compare.values(p, q) {
        case .equal, .equalInPart: return .equal
        case .different:
            // A constant factor in front is free.
            if Compare.values(Expr.quotient(p, q).differentiated(by: x), .zero).isEqual { return .unknown }
            guard explains else { return .different(nil) }
            var found = explain(p, q)
            old.visit { node in
                guard case .integral(let a, let y, nil, nil) = node else { return }
                for (wrong, mistake) in ExpressionDiagnosis(algebra: algebra, budget: budget).misintegrated(a, y) where mistake.weight > found?.mistake.weight ?? 1 && budget.check() {
                    if Compare.values(old.replacing(part: node, with: wrong), new).isEqual { found = Diagnosis(mistake: mistake, right: p) }
                }
            }
            return .different(found)
        default: return .unknown
        }
    }

    // MARK: Why it is wrong

    private func written(_ antiderivative: Expr, _ x: String) -> Expr {
        let short = algebra.written(antiderivative, by: x)
        return Compare.values(short.differentiated(by: x), antiderivative.differentiated(by: x)).isEqual ? short : antiderivative
    }

    private func explainIntegral(_ old: Expr, _ new: Expr, _ x: String, _ slope: Expr, _ found: Expr) -> Diagnosis {
        let letter = new.variables.sorted().first { Expr.isConstantOfIntegration($0) && !old.variables.contains($0) } ?? (old.variables.contains("C") ? "D" : "C")
        if new.hasIndefiniteIntegral { return explainRewriting(old, new, x, slope, found) }
        let body = Expr.add(new.terms.filter { $0.depends(on: x) })
        /// With every integral worked out.
        let right = old.map { node -> Expr in if case .integral(let a, let y, nil, nil) = node, let f = a.antiderivative(by: y, algebra) { return written(f, y) } else { return node } }
        func diagnosis(_ mistake: Mistake) -> Diagnosis {
            guard !right.hasIndefiniteIntegral else { return Diagnosis(mistake: mistake) }
            let terms = written(right, x).terms, whole = Expr.add((new.terms[0].unsigned.isNegative ? terms : terms.positiveFirst) + [.variable(letter)])
            return Diagnosis(mistake: mistake, correction: whole.latex, right: whole)
        }
        // -e^{x}\cos x+e^{x}\sin x-\int e^{x}\sin x\,dx without the integral
        let kept = old.terms.filter { !$0.hasIndefiniteIntegral && $0.depends(on: x) }
        if !kept.isEmpty, let gone = old.terms.first(where: \.hasIndefiniteIntegral)?.unsigned.1, Compare.values(body, .add(kept)).isEqual {
            let returns = gone.contains { if case .power(.constant(.e), _) = $0 { return true } else { return false } } && gone.hasTrigonometry
            return diagnosis(Mistake(.missingTerm, "The integral \(gone.inline) is left out here." + (returns ? " If it is the one from the start, add it on both sides first." : ""), weight: 6))
        }
        if let mistake = slip(old, body, x) { return diagnosis(mistake) }
        if let found = lastIntegral(old, new, x) { return found }
        if old.terms.count > 1, let known = ExpressionDiagnosis(algebra: algebra, budget: budget).explain(right, body), known.mistake.weight > 1 { return diagnosis(known.mistake) }
        return diagnosis(difference(old, slope, found))
    }

    /// `x\arctan x-\ln(1+x^{2})+C` below `x\arctan x-\int\frac{x}{1+x^{2}}\,dx`: what stays the same is no part of the slip.
    private func lastIntegral(_ old: Expr, _ new: Expr, _ x: String) -> Diagnosis? {
        var rest = new.terms, kept: [Expr] = [], integrals: [Expr] = []
        for term in old.terms {
            if let i = rest.firstIndex(of: term) { kept.append(rest.remove(at: i)) } else { integrals.append(term) }
        }
        guard !kept.isEmpty, integrals.count == 1, case (let isNegative, let integral) = integrals[0].unsigned, case .integral = integral, !rest.isEmpty,
              case .different(let found?) = self.integrals(integral, isNegative ? .total(rest.map { $0.depends(on: x) ? $0.negated : $0 }) : .total(rest), true) else { return nil }
        guard found.mistake.weight >= 2, let right = found.right else { return nil }
        let whole = Expr.total(kept + right.terms.map { isNegative && $0.depends(on: x) ? $0.negated : $0 })
        return Diagnosis(mistake: found.mistake, correction: whole.latex, right: whole)
    }

    private func difference(_ old: Expr, _ slope: Expr, _ found: Expr) -> Mistake {
        /// `3x^{2}+2kx` next to a sum, `2x(x+1)^{3}` next to a product
        func short(_ e: Expr, isSum: Bool = false) -> Expr {
            guard let f = algebra.form(e) else { return e }
            return [e.neat, algebra.expr(f), isSum ? nil : algebra.factored(f)].compactMap { $0 }.min { $0.size(limit: 80) < $1.size(limit: 80) } ?? e
        }
        var wanted = short(slope)
        if case .integral(let a, _, nil, nil) = old { wanted = a }
        let shown = short(found, isSum: wanted.terms.count > 1)
        guard shown.size(limit: 40) < 40, !shown.hasIndefiniteIntegral, wanted.size(limit: 40) < 40 else { return Mistake(.integral, "Differentiate this to check: it does not give back what stood under the integral.", weight: 2) }
        let hint = "Differentiating this gives \(shown.inline), not \(wanted.inline)."
        guard let ratio = algebra.form(.quotient(found, slope))?.constant, !ratio.isZero, !ratio.isNegative else { return Mistake(.integral, hint, weight: 2) }
        return Mistake(.integral, hint + (ratio.isInteger ? " So divide by $\(Expr(ratio).latex)$." : " So multiply by $\(Expr(ratio.inverse!).latex)$."), weight: 3)
    }

    /// A slip in integrating one of the integrals in `old`, whose other parts were done right.
    private func slip(_ old: Expr, _ body: Expr, _ x: String) -> Mistake? {
        let target = body.differentiated(by: x), diagnosis = ExpressionDiagnosis(algebra: algebra, budget: budget)
        var best: Mistake?
        func walk(_ e: Expr, _ rebuild: @escaping (Expr) -> Expr) {
            if case .integral(let a, _, nil, nil) = e {
                for (wrong, mistake) in diagnosis.misintegrated(a, x) where mistake.weight > best?.weight ?? Int.min && budget.check() {
                    // The slip itself has no constant, so compare slopes.
                    let whole = rebuild(wrong)
                    if Compare.values(whole.differentiated(by: x), target) == .equal || !whole.hasIndefiniteIntegral && Compare.values(whole, body) == .equal { best = mistake }
                }
                return
            }
            let children = e.children
            for i in children.indices where children[i].hasIndefiniteIntegral {
                walk(children[i]) { new in
                    var all = children
                    all[i] = new
                    return rebuild(e.with(all))
                }
            }
        }
        walk(old) { $0 }
        return best
    }

    /// The new line still has an integral in it: nothing was integrated yet, or only a part of it.
    private func explainRewriting(_ old: Expr, _ new: Expr, _ x: String, _ slope: Expr, _ found: Expr) -> Diagnosis {
        let done = new.terms.filter { !$0.hasIndefiniteIntegral && $0.depends(on: x) }
        if done.isEmpty, !old.terms.contains(where: { !$0.hasIndefiniteIntegral }) { return integrands(slope, found, x) }
        if let found = explainRest(old, new, x, slope, found) { return found }
        if Compare.values(found, slope.negated).isEqual {
            let right = Expr.total(new.terms.map(\.negated))
            return Diagnosis(mistake: Mistake(.wrongSign, "Every sign is the wrong way round here.", weight: 5), correction: right.latex, right: right)
        }
        // f = (uv)' - u'v
        let part = Expr.add(done), rest = Expr.add(new.terms.filter(\.hasIndefiniteIntegral)).differentiated(by: x), change = part.differentiated(by: x)
        let rule = "Integration by parts: $\\int uv^{\\prime}\\,dx=uv-\\int u^{\\prime}v\\,dx$."
        func remaining(_ part: Expr) -> Expr? { algebra.form(slope - part.differentiated(by: x)).map(algebra.expr) }
        /// `uv-\int u'v\,dx`
        func continued(_ part: Expr) -> (latex: String, right: Expr)? {
            guard let left = remaining(part), left.size(limit: 40) < 40 else { return nil }
            let plain = algebra.form(part).map(algebra.expr) ?? part, first = plain.size(limit: 60) <= part.size(limit: 60) ? plain : part
            let right = left.isZero ? first : first + left.integrated(by: x)
            return (right.latex, right)
        }
        func diagnosis(_ mistake: Mistake, _ part: Expr) -> Diagnosis {
            let right = continued(part)
            return Diagnosis(mistake: mistake, correction: right?.latex, right: right?.right)
        }
        if !done.isEmpty, Compare.values(change - rest, slope).isEqual {
            let isSubtracted = new.terms.first(where: \.hasIndefiniteIntegral)?.unsigned.isNegative == true
            return diagnosis(Mistake(.byParts, rule + (isSubtracted ? " Here $v$ has a minus of its own, so the two make a plus." : " The second part is subtracted."), weight: 5), part)
        }
        guard !done.isEmpty, case .integral(let a, _, nil, nil) = old else { return Diagnosis(mistake: difference(old, slope, found)) }
        let ways = halves(of: a, x).compactMap { u, dv in dv.antiderivative(by: x, algebra).map { (u: u, dv: dv, v: written($0, x), product: Expr.multiply(u.factors + [written($0, x)])) } }
        if let (u, _, v, product) = ways.first(where: { Compare.values($0.product, part).isEqual }) {
            let left = Expr.multiply([algebra.form(u.differentiated(by: x)).map(algebra.expr) ?? u.differentiated(by: x), v])
            return diagnosis(Mistake(.byParts, rule + " With $u=\(u.latex)$ and $v=\(v.latex)$, look at $u^{\\prime}v$ again.", weight: 4), Compare.values(left, rest).isEqual ? part : product)
        }
        for (u, dv, _, product) in ways {
            // v is the slip.
            for (wrong, mistake) in ExpressionDiagnosis(algebra: algebra, budget: budget).misintegrated(dv, x) where budget.check() {
                if Compare.values(.multiply([u, wrong.differentiated(by: x)]), found).isEqual { return diagnosis(mistake, product) }
            }
            if Compare.values(.multiply([u, dv.differentiated(by: x)]), part).isEqual { return diagnosis(Mistake(.byParts, rule + " Here $v$ is the integral of \(dv.inline), not its derivative.", weight: 4), product) }
        }
        return Diagnosis(mistake: difference(old, slope, found))
    }

    /// Integration by parts for the second time: `e^{x}\cos x+\int e^{x}\sin x\,dx`, where the first term stays.
    private func explainRest(_ old: Expr, _ new: Expr, _ x: String, _ slope: Expr, _ found: Expr) -> Diagnosis? {
        let kept = old.terms.filter { !$0.hasIndefiniteIntegral }
        guard !kept.isEmpty, kept.count < old.terms.count else { return nil }
        var rest = new.terms
        for term in kept {
            guard let i = rest.firstIndex(where: { Compare.values($0, term).isEqual }) else { return nil }
            rest.remove(at: i)
        }
        guard !rest.isEmpty, case let change = Expr.add(kept).differentiated(by: x), let left = algebra.form(slope - change).map(algebra.expr), let own = algebra.form(found - change).map(algebra.expr) else { return nil }
        var diagnosis = explainRewriting(.integral(left, by: x, from: nil, to: nil), .add(rest), x, left, own)
        diagnosis.right = diagnosis.right.map { Expr.add(kept + $0.terms) }
        diagnosis.correction = diagnosis.right?.latex
        return diagnosis
    }

    /// The ways to take an integrand apart for integration by parts.
    private func halves(of a: Expr, _ x: String) -> [(Expr, Expr)] {
        let all = a.factors.filter { $0.depends(on: x) }, constant = Expr.times(a.factors.filter { !$0.depends(on: x) })
        if all.count == 1 { return [(a, .one)] }
        return all.indices.map { i in (all[i], .multiply([constant] + all.indices.filter { $0 != i }.map { all[$0] })) }
    }

    /// `\frac{5x+1}{(x-1)(x+2)} = \frac{3}{x-1}+\frac{2}{x+2}`
    func takenApart(_ old: Expr, _ new: Expr, _ x: String) -> (Mistake, Expr)? {
        guard new.terms.count > 1, new.terms.contains(where: { if case .quotient(_, let b) = $0.unsigned.1 { return b.depends(on: x) } else { return false } }), let right = algebra.partialFractions(old, by: x), let whole = algebra.form(new) else { return nil }
        return (Mistake(.addedFractions, "Put the fractions back together to check: they give \((algebra.factored(whole) ?? algebra.expr(whole)).inline), not \(old.inline).", weight: 4), right)
    }

    /// Two integrals that should be the same: the slip is in what stands under them.
    private func integrands(_ old: Expr, _ new: Expr, _ x: String) -> Diagnosis {
        func integral(_ e: Expr?) -> Expr? { e.map { .integral($0, by: x, from: nil, to: nil) } }
        func short(_ e: Expr) -> Expr { algebra.form(e).map(algebra.expr) ?? e }
        if let (mistake, right) = takenApart(old, new, x) { return Diagnosis(mistake: mistake, correction: integral(right)?.latex, right: integral(right)) }
        if let ratio = algebra.form(.quotient(old, new))?.constant, !ratio.isNegative {
            let hint = ratio.isInteger || Rational(1).divided(by: ratio)?.isInteger != true ? "Under the integral, the factor $\(Expr(ratio).latex)$ is missing." : "Compare what stands under the integral: here it is $\(Expr(ratio.inverse!).latex)$ times as much."
            return Diagnosis(mistake: Mistake(.integralFactor, hint, weight: 3), correction: integral(short(old))?.latex, right: integral(old))
        }
        var found = ExpressionDiagnosis(algebra: algebra, budget: budget).explain(old, new) ?? Diagnosis(mistake: Mistake(.integral, "The integrand has changed: \(new.inline) is not equal to \(old.inline).", weight: 2))
        if found.mistake.weight < 1 { found.mistake = Mistake(.integral, "The integrand has changed: \(new.inline) is not equal to \(old.inline).", weight: 2) }
        let shape = Shape(algebra: algebra, budget: budget)
        /// The student's own line put right, but not the line above once more
        func repaired() -> Expr? { [shape.repaired(old, new), shape.of(old, like: new, after: old)].compactMap { $0 }.first { $0.isExact && $0.expr.latex != old.latex }?.expr.neat }
        found.correction = integral(found.right ?? repaired())?.latex
        found.isOpen = found.correction == nil
        found.right = integral(found.right ?? short(old))
        return found
    }
}

extension Expr {
    static func isConstantOfIntegration(_ name: String) -> Bool { ["C", "c", "K", "k"].contains(name) || name.hasPrefix("C_") || name.hasPrefix("c_") || name.hasPrefix("K_") }

    /// The `x` of the first `\int ...\,dx` without bounds.
    var integrationVariable: String? {
        if case .integral(_, let x, nil, nil) = self { return x }
        for child in children { if let x = child.integrationVariable { return x } }
        return nil
    }

    /// `\int 3x^{2}\,dx`: no value over all of space could be meant.
    var isSimpleAntiderivative: Bool {
        guard case .integral(let a, let x, nil, nil) = self else { return false }
        return a.variables.isSubset(of: [x]) && !a.contains {
            switch $0 {
            case .function, .quotient, .apply, .integral, .matrix: return true
            case .power(_, let n): return n.int == nil
            default: return false
            }
        }
    }

    /// An indefinite integral that is not simply a term with a factor, as in `e^{\int 2\,dx}`.
    var hasInnerIntegral: Bool {
        switch self {
        case .integral(let a, _, nil, nil): return a.hasIndefiniteIntegral
        case .sum(let all): return all.contains(where: \.hasInnerIntegral)
        case .negative(let a): return a.hasInnerIntegral
        case .quotient(let a, let b): return a.hasInnerIntegral || b.hasIndefiniteIntegral
        case .product(let all): return all.contains(where: \.hasInnerIntegral) || all.filter(\.hasIndefiniteIntegral).count > 1
        default: return hasIndefiniteIntegral
        }
    }

    /// Whether every integrand says how it depends on its variable, or is a plain number or a letter that is always constant.
    fileprivate var hasKnownIntegrands: Bool {
        !contains { node in
            guard case .integral(let a, let x, nil, nil) = node, !a.depends(on: x) else { return false }
            return !a.variables.isSubset(of: ["a", "b", "k", "m", "n", "g"])
        }
    }
}

extension Expr {
    /// `-2\int xe^{x}\,dx` for `-2xe^{x}`: the number stays in front.
    fileprivate func integrated(by x: String) -> Expr {
        let (isNegative, size) = unsigned
        var number = Rational.one, rest: [Expr] = []
        var top = size.factors
        if case .quotient(let p, let q) = size, let below = q.rational, let inverse = below.inverse { (top, number) = (p.factors, inverse) }
        for factor in top { if let value = factor.rational { number = number * value } else { rest.append(factor) } }
        let whole = Expr.times((number.isOne ? [] : [Expr(number)]) + [.integral(.times(rest), by: x, from: nil, to: nil)])
        return isNegative ? .negative(whole) : whole
    }
}

extension Expr {
    /// The parts of `3x\int\cos x\,dx`, if there is one integral with factors around it.
    fileprivate var aroundIntegral: (outside: Expr, body: Expr, x: String, from: Expr?, to: Expr?)? {
        let (isNegative, size) = unsigned
        var above = size, below: Expr?
        if case .quotient(let a, let b) = size { (above, below) = (a, b) }
        let integrals = above.factors.filter(\.hasIntegral)
        guard integrals.count == 1, case .integral(let body, let x, let from, let to) = integrals[0], !body.hasIntegral, below?.hasIntegral != true else { return nil }
        let top = Expr.multiply(above.factors.filter { !$0.hasIntegral }), outside = below.map { .quotient(top, $0) } ?? top
        return (isNegative ? outside.negated : outside, body, x, from, to)
    }
}
