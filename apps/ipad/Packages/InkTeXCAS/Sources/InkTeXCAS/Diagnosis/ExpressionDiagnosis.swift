import Foundation

/// What is wrong with a line, and how it goes on right.
struct Diagnosis: Equatable {
    var mistake: Mistake
    /// The line as it should be.
    var correction: String?
    /// The right expression, or the right claim, to carry on with.
    var right: Expr?
    /// Whether a known slip explains the line exactly, rather than only a difference in value.
    var isExplained = true
    /// Nothing right can take the place of the line.
    var isOpen = false
}

/// Explains why one expression is not equal to another.
struct ExpressionDiagnosis {
    let algebra: Algebra
    let budget: Budget
    var isApproximate = false

    /// Values of an expression at fixed points, to reject candidates quickly.
    struct Fingerprint {
        let env: Env
        let values: Lanes

        init?(_ e: Expr, names: Set<String>, integers: Set<String>) {
            let focused = Env.focused(on: [e], names, integers).map { [$0] } ?? []
            for region in [nil, Env.Region.near, .small, .far, .negative, .tiny] {
                guard let env = region.map({ Env.sample(names, integers: integers, in: $0) }) ?? focused.first else { continue }
                var copy = env
                let values = e.lanes(&copy)
                var count = 0
                for i in 0..<8 where values.v[i].isFinite { count += 1 }
                if count >= 4 {
                    (self.env, self.values) = (env, values)
                    return
                }
            }
            return nil
        }

        func matches(_ e: Expr) -> Bool {
            var copy = env
            let (same, differs) = Compare.lanes(e.lanes(&copy), values)
            return any(same) && !any(differs)
        }
    }

    /// The likeliest slip that leads from `old` to `new`.
    func explain(_ old: Expr, _ new: Expr) -> Diagnosis? {
        let found = explainInLetters(old, new)
        // 5-2(x+1) = 3(x+1) is no matter of like terms.
        guard found?.mistake.kind == .unlikeTerms, let own = explainAsWritten(old, new), own.mistake.kind == .orderOfOperations else { return found ?? explainAsWritten(old, new) }
        return own
    }

    /// With a sum in brackets as one letter.
    private func explainInLetters(_ old: Expr, _ new: Expr) -> Diagnosis? {
        guard let bracket = Bracket(old, new), var found = explain(bracket.short(old), bracket.short(new)), found.mistake.weight >= 3 || [.coefficient, .missingTerm].contains(found.mistake.kind) && found.mistake.weight > 1, found.mistake.kind != .notEqual else { return nil }
        found.mistake.hint = bracket.long(found.mistake.hint)
        (found.correction, found.right) = (found.correction.map(bracket.long), found.right.map(bracket.long))
        return found
    }

    private func explainAsWritten(_ old: Expr, _ new: Expr) -> Diagnosis? {
        let calculation = Calculation(algebra: algebra, budget: budget)
        if let mistake = calculation.percentage(old, new) ?? calculation.withoutBar(old, new) { return Diagnosis(mistake: mistake) }
        if let result = calculation.barAsFraction(old, new) ?? calculation.misplacedBar(old, new) { return result }
        // With an equals sign, 20 after 25 is another number and not a rounded one.
        if isApproximate || old.int == nil || new.int == nil, let found = calculation.rounding(old, new) { return found }
        if let found = remainder(old, new) ?? addedPercent(old, new) ?? CancelledTerms(algebra: algebra).explain(old, new) { return found }
        let isFactoring = new.isProductOfSums && !new.variables.isEmpty && old.terms.count > 1 && !new.isComplex && !old.isComplex && !old.terms.contains { $0.contains { $0.terms.count > 1 } }
        if let (mistake, right) = Difference(algebra: algebra).squares(old, new) { return Diagnosis(mistake: mistake, right: right) }
        if let found = lostOne(old, new) ?? (isFactoring && new.isPolynomialLike ? takenOut(old, new) : nil) { return found }
        let found = isFactoring ? nil : slip(old, new)
        if found.map({ [.arithmetic, .coefficient, .notEqual].contains($0.mistake.kind) }) ?? true, let result = calculation.roundedTerm(old, new) { return result }
        if found.map({ [.arithmetic, .coefficient, .notEqual, .addedFractions, .fractionScaling].contains($0.mistake.kind) }) ?? true, let mistake = EqualAngles(algebra: algebra).explain(old, new) { return Diagnosis(mistake: mistake) }
        // 1-e^{-5} \approx 0
        if isApproximate, found?.mistake.kind == .unlikeTerms, new.rational != nil, let mistake = calculation.explain(old, new) { return Diagnosis(mistake: mistake) }
        if let mistake = Difference(algebra: algebra).completedSquare(old, new) { return Diagnosis(mistake: mistake) }
        if found.map({ $0.mistake.weight < 2 || $0.mistake.kind == .absoluteValue }) ?? true, let result = raisedBack(old, new) { return result }
        if let found, found.mistake.weight >= 3 || old.isComplex || new.isComplex { return found }
        // \frac{(x+h)^{2}-x^{2}}{h} = 2x+h^{2}
        if case .quotient(let a, let b) = old.unsigned.1, a.terms.count > 1, b.terms.count == 1, !b.variables.isEmpty, let top = algebra.form(a).map(algebra.expr), top != a, budget.check(), let found = slip(old.unsigned.isNegative ? .negative(.quotient(top, b)) : .quotient(top, b), new), found.mistake.kind == .illegalCancel, found.mistake.weight >= 3 { return found }
        if let found = IdentitySlips(algebra: algebra, budget: budget).explain(old, new) { return found }
        // A plain difference is better than a far-fetched slip.
        let part = Locator(algebra: algebra, budget: budget).part(old, new), difference = Difference(algebra: algebra)
        // "This line" is the whole line.
        let inside = difference.describe(part.old, part.new).flatMap { part.new == new || $0.kind != .notEqual && !$0.hint.contains(" line") ? $0 : nil }
        var mistake = inside ?? difference.describe(old, new)
        if mistake.map({ $0.kind == .notEqual && $0.weight < 2 }) ?? true, let pairs = ProductDiagnosis(algebra: algebra).pairs(part.old, part.new) { mistake = pairs }
        if mistake?.weight ?? 0 < 3, let turned = (part.new == new ? nil : turned(part.old, part.new)) ?? turned(old, new) ?? opposite(old, new) ?? (found.map { $0.mistake.kind == .invertedWrongFraction } ?? true ? reciprocal(old, new) : nil) { return Diagnosis(mistake: turned) }
        // (x+4)^{2} = x^{2}: that 4 is no term of the result.
        if inside != nil, part.new != new, mistake?.kind == .missingTerm, case .sum(let all) = part.old, let lost = all.first(where: { lost in algebra.form(.sum(all.filter { $0 != lost })) == algebra.form(part.new) }), old.contains(where: { $0.hasInBrackets(part.old) }) {
            mistake?.hint = "\(lost.unsigned.1.inline) stands in the brackets above, and here it is gone."
        }
        guard let mistake, mistake.weight > found?.mistake.weight ?? Int.min else { return found }
        return Diagnosis(mistake: mistake, isExplained: mistake.weight > 1)
    }

    /// `\sqrt{x^{2}+4x+4} = x+4`: squaring shows that it is not the root.
    private func raisedBack(_ old: Expr, _ new: Expr) -> Diagnosis? {
        guard case .root(let u, let index) = old, let n = index.int, n == 2 || n == 3, new.terms.count > 1, !new.variables.isEmpty, new.size(limit: 20) < 15, algebra.form(u)?.isPolynomial == true, let back = algebra.form(.power(new, index)), back.isPolynomial else { return nil }
        let value = algebra.expr(back)
        guard value != .power(new, index) else { return nil }
        return Diagnosis(mistake: Mistake(.rootOfSquare, "\(n == 2 ? "Square it" : "Cube it") to check: \(Expr.power(new, index).inline) is \(value.inline), not \(u.inline).", weight: 2), isExplained: false)
    }

    private func slip(_ old: Expr, _ new: Expr) -> Diagnosis? {
        if old.isComplex || new.isComplex { return complex(old, new) }
        if let mistake = constant(old) ?? signOfRoot(old, new) { return Diagnosis(mistake: mistake, right: nil) }
        if let found = angleSum(old, new) { return found }
        // m = \frac{7-3}{4-2} = \frac{1}{2}
        if case .quotient(let a, let b) = old.unsigned.1, old.variables.isEmpty, a.terms.count > 1, b.terms.count > 1, !algebra.divisions.contains(old.unsigned.1), let f = algebra.form(old), let g = algebra.form(new), f != g, f.constant?.inverse == g.constant, g.constant != nil {
            return Diagnosis(mistake: Mistake(.invertedWrongFraction, "This is upside down: \(a.inline) belongs above and \(b.inline) below.", weight: 6))
        }
        let part = Locator(algebra: algebra, budget: budget).part(old, new)
        var best: Diagnosis?
        if part.old != old || part.new != new {
            best = search(part.old, part.new).map { found in Diagnosis(mistake: found.mistake, correction: found.correction, right: found.right.map(part.rebuild), isExplained: found.isExplained) }
            if let best, best.mistake.weight >= 4, !best.mistake.isGuess { return best }
            if let mistake = signBetween(part, old) { return Diagnosis(mistake: mistake) }
            // e^{x}(x^{2}+2x-3) = e^{x}(x-3)(x+1): the slip is in the factors, e^{x} was not multiplied in.
            if part.old.terms.count > 1, part.new.terms.count == 1, part.new.unsigned.1.isProductOfSums { return best }
        }
        if let whole = search(old, new), whole.mistake.weight > best?.mistake.weight ?? 0 && !(whole.mistake.isGuess && best?.mistake.weight ?? 0 > 2) || best?.mistake.isGuess == true && whole.mistake.weight >= 5 && !whole.mistake.isGuess { return whole }
        return best
    }

    /// `f(x) = e^{5}`: nothing here changes with x.
    private func constant(_ old: Expr) -> Mistake? {
        guard case .derivative(let a, let x, _) = old, !a.depends(on: x), a.variables.isEmpty, a.rational == nil else { return nil }
        return Mistake(.constantRule, "\(a.inline) is a constant: there is no \(Expr.variable(x).inline) in it, so its derivative is $0$.", weight: 6)
    }

    /// `\sin 75^{\circ} = \sin 45^{\circ}\cos 30^{\circ}-\cos 45^{\circ}\sin 30^{\circ}`
    private func angleSum(_ old: Expr, _ new: Expr) -> Diagnosis? {
        func isProduct(_ e: Expr) -> Bool { e.unsigned.1.factors.count == 2 && e.unsigned.1.factors.allSatisfy { if case .function(let name, _) = $0 { return name == .sin || name == .cos } else { return false } } }
        guard case .function(let name, let u) = old, name == .sin || name == .cos, case .sum(let all) = new, all.count == 2 else { return nil }
        // \sin(x+\pi) = \sin x+\sin\pi
        if u.terms.count == 2, case let (p, q) = (u.terms[0], u.terms[1].unsigned), all == [.function(name, p), q.isNegative ? .negative(.function(name, q.1)) : .function(name, q.1)] || all == [.function(name, p), .function(name, u.terms[1])], let right = turnedAngle(old) {
            return Diagnosis(mistake: Mistake(.functionOfSum, "$\\\(name.rawValue)$ is a function, not a factor, so it does not spread over a sum. $\(name == .sin ? "\\sin(a\\pm b)=\\sin a\\cos b\\pm\\cos a\\sin b" : "\\cos(a\\pm b)=\\cos a\\cos b\\mp\\sin a\\sin b")$.", weight: 8), correction: right.latex)
        }
        guard all.allSatisfy(isProduct) else { return nil }
        let right = Expr.sum([all[0], all[1].negated])
        guard Compare.values(old, right) == .equal else { return nil }
        let rule = name == .sin ? "\\sin(a\\pm b)=\\sin a\\cos b\\pm\\cos a\\sin b" : "\\cos(a\\pm b)=\\cos a\\cos b\\mp\\sin a\\sin b"
        return Diagnosis(mistake: Mistake(.trigIdentity, "Check the sign: $\(rule)$.", weight: 8), right: right)
    }

    /// What to do with the integral of a product: `x(1-x)` is multiplied out, `x\cdot\frac{1}{x}` is 1.
    private func advice(_ factors: [Expr], _ x: String) -> String {
        let usual = "Try a substitution or integration by parts."
        guard let whole = algebra.form(.times(factors)), whole.isPolynomial, whole.atoms.allSatisfy({ $0 == algebra.atom(.variable(x)) || !algebra.expr(Poly(Monomial(atom: $0), .one)).depends(on: x) }) else { return usual }
        let short = algebra.expr(whole)
        if short.terms.count == 1 { return "Multiply first: $\(Expr.product(factors).latex)$ is \(short.inline)." }
        return short.terms.count < 5 ? "Multiply out first, then integrate term by term." : usual
    }

    /// `-\sin x` for `\sin(x+\pi)`
    private func turnedAngle(_ e: Expr) -> Expr? {
        guard case .function(_, let u) = e, let x = u.terms.first(where: { !$0.variables.isEmpty })?.unsigned.1 else { return nil }
        return [MathFunction.sin, .cos].flatMap { [Expr.function($0, x), .negative(.function($0, x))] }.first { Compare.values(e, $0).isEqual }
    }

    /// `2x` and `x` in `\sin 2x+\cos x`
    private func angles(in e: Expr) -> [Fraction] {
        var result: [Fraction] = []
        _ = e.contains { node in
            if case .function(let name, let u) = node, name.isTrigonometric, !u.variables.isEmpty, let f = algebra.form(u) { result.append(f) }
            return false
        }
        return result
    }

    /// `\sqrt{16} = \pm 4`
    private func signOfRoot(_ old: Expr, _ new: Expr) -> Mistake? {
        guard new.hasPlusMinus, !old.hasPlusMinus, old.contains(where: { if case .root(_, let n) = $0 { return n.int.map { $0 % 2 == 0 } == true } else { return false } }), [1, -1].contains(where: { Compare.values(old, new.withSign($0)).isEqual }) else { return nil }
        return Mistake(.missingPlusMinus, "The root sign stands for the positive root only. The sign $\\pm$ belongs to solving an equation such as $x^{2}=a$.", weight: 6)
    }

    /// `7xy-3yx = 4`, `\frac{x^{2}}{x} = 1`, `x+x = 0`
    private func lostLetters(_ old: Expr, _ new: Expr) -> Mistake? {
        guard let value = new.rational, let f = algebra.form(old), f.constant == nil, f.top.terms.count == 1, f.bottom.terms.count == 1, let count = f.top.content.divided(by: f.bottom.content) else { return nil }
        if value.isZero, old.terms.count == 2 { return Mistake(.unlikeTerms, "These terms do not cancel: they have the same sign, so they add up.", weight: 5) }
        let letters = algebra.expr(f).unsigned.1.factors.filter { $0.rational == nil }
        if old.terms.count > 1, count.magnitude == value.magnitude, f.bottom.isOne { return Mistake(.unlikeTerms, "$\(Expr(value.magnitude).latex)$ counts how many \(Expr.times(letters).inline) there are, so the \(Expr.times(letters).inline) stays.", weight: 5) }
        if old.isFractional, value == .one || value == count { return Mistake(.illegalCancel, "Not everything cancels here: count how many factors there are above and below.", weight: 4) }
        return nil
    }

    private func search(_ old: Expr, _ new: Expr) -> Diagnosis? {
        // Nothing was worked out in a plain number.
        if old.unsigned.1.children.isEmpty { return Calculation(algebra: algebra, budget: budget).explain(old, new).map { Diagnosis(mistake: $0) } }
        if let mistake = otherUnit(old, new) { return Diagnosis(mistake: mistake) }
        // -\log 10^{-3} = -3
        if old.hasLogarithm, case .negative(let size) = old, old.variables.isEmpty, Compare.values(size, new) == .equal { return Diagnosis(mistake: Mistake(.wrongSign, size == new ? "The minus in front of \(size.inline) got lost." : "Check the sign: \(size.inline) is \(new.inline), and a minus stands in front of it.", weight: 6)) }
        if old.hasLogarithm, let mistake = LogarithmDiagnosis(algebra: algebra).explain(old, new), mistake.weight > 5 { return Diagnosis(mistake: mistake) }
        // \frac{x+1}{x-1} = \frac{x-1}{x+1}
        if case .quotient(let a, let b) = old.unsigned.1, case .quotient(b, a) = new.unsigned.1, !old.variables.isEmpty, !algebra.divisions.contains(old.unsigned.1) { return Diagnosis(mistake: Mistake(.invertedWrongFraction, "\(old.unsigned.1.inline) got turned upside down: \(a.inline) belongs above and \(b.inline) below.", weight: 2)) }
        let names = old.variables.union(new.variables)
        let integers = Compare.integerNames([old, new])
        // 2^{5000} by its prime factors
        let huge = names.isEmpty && new.isBeyondNumbers ? PrimePowers(new) : nil
        guard let target = Fingerprint(huge == nil ? new : .one, names: names, integers: integers) else { return nil }
        // Decimals in the result match a slip after rounding, unless there are too few to tell one from another.
        let isRounded = new.hasDecimals && (!old.hasDecimals || WrittenNumber(new).map { $0.digits > 2 } ?? false)
        func matches(_ e: Expr) -> Bool { huge != nil ? PrimePowers(e) == huge : isRounded ? Compare.values(e, new).isEqual : target.matches(e) && Compare.values(e, new) == .equal }

        var best: Diagnosis?, score = Int.min
        let likeness = Likeness(new, algebra)
        // A guess does not replace a slip, however well it fits.
        func rank(_ mistake: Mistake, _ bonus: Int, isRule: Bool = true) -> Int { mistake.weight + bonus + (isRule && mistake.weight >= 3 && !mistake.isGuess ? 100 : 0) }
        func note(_ mistake: Mistake, _ right: Expr?, _ bonus: Int = 0, isRule: Bool = true) {
            guard rank(mistake, bonus, isRule: isRule) > score else { return }
            (best, score) = (Diagnosis(mistake: mistake, correction: nil, right: right), rank(mistake, bonus, isRule: isRule))
        }
        let slips = Slips(algebra: algebra, budget: budget), angles = new.hasTrigonometry ? angles(in: old) + angles(in: new) : []
        // A slip before differentiating is less likely than one in the rule.
        let penalty = old.usesCalculus ? 4 : 0
        // \frac{2-5}{4} = \frac{3}{4}: nobody divided by the 4 yet.
        let keepsBottom: Bool = { if case .quotient(_, let p) = old.unsigned.1, case .quotient(let c, let q) = new.unsigned.1 { return names.isEmpty && c.rational != nil && algebra.form(p) == algebra.form(q) } else { return false } }()
        let losesBottom: Bool = { if case .quotient(_, let p) = old.unsigned.1 { return !p.variables.isEmpty && new.variables.isEmpty } else { return false } }()
        // 3\cdot\frac{2^{5}-1}{2-1} = 3\cdot\frac{2^{4}-1}{2-1}: nobody divided by 2-1 either.
        let hasOpenBottom = names.isEmpty && old.contains { if case .quotient(_, let p) = $0 { return p.terms.count > 1 && new.contains { if case .quotient(_, p) = $0 { return true } else { return false } } } else { return false } }
        // \int_{0}^{2\pi}\sin^{2}x\,dx = 2\pi: a plain number does not show such a slip.
        let isValue = penalty > 0 && new.variables.isEmpty && old.contains(where: \.hasBounds)
        var vague: Set<MistakeKind> = !isValue ? [] : new.isZero ? [.trigIdentity, .unlikeTerms, .integralPowerRule, .byParts, .differentiatedInstead] : old.hasTrigonometry ? [.trigIdentity, .unlikeTerms, .differentiatedInstead] : [.trigIdentity, .unlikeTerms]
        if isValue, old.hasTrigonometry, Compare.values(new.negated, old) == .equal { vague.insert(.byParts) }
        let starts = (forms(of: old) + [split(old, like: new)].compactMap({ $0 })).map { ($0, $0 == old ? "" : afterCancelling($0, old)) }
        for (i, (start, cancelled)) in starts.enumerated() {
            slips.visit(start) { wrong, right, mistake in
                if vague.contains(mistake.kind) || isValue && mistake.isGuess { return }
                if mistake.isLiteral, start != old && cancelled.isEmpty || !wrong.looksLike(new, algebra) || wrong.isPowerOfOne && !new.isPowerOfOne { return }
                // "The factor 11 is missing" is no help if nobody wrote an 11, nor is a root that is not there.
                if mistake.isGuess, start != old, mistake.kind == .coefficient && (old.terms.count > 1 || start.unsigned.1.inOneFraction.top.terms.count > 1) || mistake.kind == .rootOfProduct { return }
                // Nobody wrote the 2 of \log 4 = 2\log 2.
                if mistake.kind == .logOfPower, start != old, !old.contains(where: { if case .product(let all) = $0 { return all.contains(where: \.hasLogarithm) } else if case .function(let f, .power) = $0 { return f == .ln || f == .log } else { return false } }) { return }
                if mistake.isGuess, mistake.kind == .coefficient, !likeness.isCollected, likeness.bonus(wrong) == 0 { return }
                if mistake.kind == .powerOfSum, likeness.isFuller(than: wrong) { return }
                // (2n+9)(n+1) has no exponent yet.
                if mistake.kind == .powerOfProduct, start != old, !old.contains(where: { if case .power = $0 { return true } else { return false } }) { return }
                // \sin 30^{\circ}+\sin 60^{\circ} = \sin 90^{\circ}: no value was looked up.
                if mistake.kind == .trigValue, old.terms.count > 1, new.terms.count == 1, new.hasTrigonometry { return }
                // 3-3\sin^{2}x = 3\sin^{2}x: nobody wrote 2x.
                if mistake.kind == .trigIdentity, !angles.isEmpty, !self.angles(in: wrong).allSatisfy({ x in angles.contains { $0 == x } }) { return }
                // \frac{x(x+3)}{x^{2}} = 3: the letters went with the denominator, not into a product.
                if mistake.kind == .partialDistribution, losesBottom { return }
                if keepsBottom, mistake.kind == .illegalCancel || mistake.kind == .orderOfOperations { return }
                if hasOpenBottom, mistake.kind == .illegalCancel { return }
                // \frac{2}{3}+2\cdot\frac{1}{6} = \frac{8}{3}\cdot\frac{1}{6} is no single fraction.
                if mistake.kind == .addedFractions, new.variables.isEmpty, new.unsigned.1.factors.count > 1 { return }
                // \frac{2}{\pi}(1-(-1)) is no sum of fractions.
                if mistake.kind == .addedFractions, start != old, old.terms.count == 1, start.terms.count > 1 { return }
                // Nothing was put together.
                if mistake.kind == .unlikeTerms, start != old, new.terms.count >= start.terms.count { return }
                if rank(mistake, 5 - penalty) > score, budget.check(), wrong.isUndefined == false, matches(wrong), !slips.isAnotherSum(wrong, than: new) {
                    var mistake = mistake
                    mistake.hint = cancelled + mistake.hint
                    note(mistake, right, min(likeness.bonus(wrong), mistake.weight < 3 ? 2 : 5) - penalty)
                }
            }
            // What is said about the fraction after cancelling may fit better than a rare slip before it.
            if let weight = best?.mistake.weight, weight >= 5 || weight >= 3 && !starts[(i + 1)...].contains(where: { !$0.1.isEmpty }) { break }
        }
        calculus(old) { wrong, mistake in
            if mistake.weight + 104 > score, !vague.contains(mistake.kind), budget.check(), matches(wrong) {
                var mistake = mistake
                mistake.weight += 4
                note(mistake, nil)
            }
        }
        // -\frac{2+2}{5} = \frac{4}{5}: the sign of the whole says enough.
        if names.isEmpty, Compare.values(new.negated, old) != .equal {
            // The numbers put in are more likely wrong than a rule for the derivative.
            let bonus = old.usesCalculus ? 3 : 0
            lostSigns(old) { wrong, mistake in if rank(mistake, bonus) > score, budget.check(), matches(wrong) { note(mistake, nil, bonus) } }
        }
        if !names.isEmpty, best.map({ $0.mistake.weight >= 5 }) != true, let slip = lostLetters(old, new) { note(slip, nil) }
        if let slip = FractionDiagnosis(algebra: algebra).explain(old, new) { note(slip, nil, slip.weight > 4 || slip.kind == .arithmetic && slip.weight > 3 ? 3 : 0) }
        if let slip = PowerDiagnosis(algebra: algebra).explain(old, new) { note(slip.mistake, slip.right, 3) }
        if let slip = RootDiagnosis(algebra: algebra).explain(old, new) { note(slip.mistake, slip.right) }
        if let slip = ProductDiagnosis(algebra: algebra).letters(old, new) { note(slip, nil) }
        if let slip = FactorialDiagnosis(algebra: algebra).explain(old) { note(slip.mistake, slip.right, 3) }
        if best.map({ $0.mistake.weight >= 3 }) != true, old.hasLogarithm {
            if let slip = LogarithmDiagnosis(algebra: algebra).explain(old, new) { note(slip, nil) }
            // \log_{2}8x = 4+\log_{2}x
            let spread = old.withLogarithmsSpread
            if new.terms.count > 1, spread != old, spread.terms.count > 1, let inner = slip(spread, new), inner.mistake.weight >= 3 { note(inner.mistake, nil) }
        }
        // A missing factor is a guess: a wrong sum says more.
        let isGuess = best.map { $0.mistake.weight < 3 || $0.mistake.isGuess } ?? true
        if isGuess, let slip = Calculation(algebra: algebra, budget: budget).explain(old, new) {
            if best?.mistake.isGuess == true, slip.weight >= 3 || slip.kind == .wrongSign && old.terms.count > 1 && new.rational != nil { best = nil }
            if best == nil { score = Int.min }
            note(slip, nil, isRule: false)
        }
        if best == nil, let own = PrimePowers(old), let other = huge ?? (old.isBeyondNumbers ? PrimePowers(new) : nil) {
            // 10^{-200}\cdot 10^{-200} = 10^{400}
            if case .power(let base, let n) = new, let base = PrimePowers(base), let k = own.exponent(of: base), k != n.rational { return Diagnosis(mistake: Mistake(.addedExponents, "Check the exponent: it is $\(Expr(k).latex)$, not \(n.inline).", weight: 4), right: .power(new.children[0], Expr(k))) }
            return Diagnosis(mistake: Mistake(.notEqual, "Not equal: the value before is about $\(own.approximation)$, and here it is about $\(other.approximation)$.", weight: 3), isOpen: true)
        }
        return best
    }

    /// `135^{\circ} = 135\cdot\frac{180}{\pi}`: degrees and radians.
    private func otherUnit(_ old: Expr, _ new: Expr) -> Mistake? {
        func isIn(_ e: Expr, _ part: Expr) -> Bool { e.contains { $0 == part } }
        guard old.terms.count == 1, old.variables.isEmpty, new.variables.isEmpty, old.functions.isEmpty, new.functions.isEmpty else { return nil }
        let isFromDegrees = old.hasDegrees && !isIn(old, .pi), hasDegrees = new.hasDegrees
        if isFromDegrees, !hasDegrees, isIn(new, .pi) || isIn(new, 180) || isIn(new, 360) { return Mistake(.arithmetic, "$180^{\\circ}$ is $\\pi$, so multiply the degrees by $\\frac{\\pi}{180}$.", weight: 6) }
        if !old.hasDegrees, isIn(old, .pi), !isIn(old, 180), hasDegrees || isIn(new, 180) { return Mistake(.arithmetic, "$\\pi$ is $180^{\\circ}$, so multiply the radians by $\\frac{180^{\\circ}}{\\pi}$.", weight: 6) }
        return nil
    }

    /// `\sin^{2}x-\cos^{2}x = \cos 2x`: everything is right but the sign.
    private func opposite(_ old: Expr, _ new: Expr) -> Mistake? {
        guard !old.variables.isEmpty, budget.check(), Compare.values(new.negated, old) == .equal else { return nil }
        // \frac{(2-x)(2+x)}{x-2} = 2+x
        if case .quotient(let a, let b) = old.unsigned.1 {
            func factors(_ e: Expr) -> [Expr] { (e.isProductOfSums ? e : algebra.form(e).flatMap(algebra.factored) ?? e).unsigned.1.factors }
            for q in factors(b) where q.terms.count > 1 && !new.contains(where: { $0 == q }) {
                // \frac{4-x^{2}}{x-2} = x+2
                if a.terms.count > 1, let whole = algebra.form(a).flatMap(algebra.factored), whole.unsigned.isNegative, whole.unsigned.1.factors.contains(q) { return Mistake(.wrongSign, "\(a.inline) is \(whole.inline), so a minus is left after cancelling.", weight: 6) }
                if let turned = algebra.form(q.negated), let p = factors(a).first(where: { algebra.form($0) == turned }) { return Mistake(.wrongSign, "\(q.inline) is \(Expr.negative(p).inline), so a minus is left after cancelling.", weight: 6) }
            }
        }
        return Mistake(.wrongSign, new.terms.count > 1 ? "Every sign is turned around here. Check the minus signs." : "Only the sign is wrong here. Check the minus signs.", weight: 3)
    }

    /// `6x^{2}+3x = 3x(2x)`: what is taken out of itself leaves a 1.
    private func lostOne(_ old: Expr, _ new: Expr) -> Diagnosis? {
        guard old.terms.count > 1, !old.terms.contains(new), case .product(let factors) = new.unsigned.1, let gap = algebra.form(old - new), gap.isPolynomial, !gap.isZero else { return nil }
        for n in 1..<factors.count {
            let front = Expr.times(Array(factors.prefix(n))), size = new.unsigned.isNegative ? front.negated : front
            guard let f = algebra.form(size), f == gap || algebra.form(size.negated) == gap, let term = old.terms.first(where: { algebra.form($0) == gap }) else { continue }
            let rest = Expr.times(Array(factors.dropFirst(n))), inside = Expr.total(rest.terms.filter { !$0.isZero } + [f == gap ? .one : .minusOne])
            let hint = "The term \(term.inline) is missing: when \(size.inline) is taken out of it, \(f == gap ? "$1$" : "$-1$") is left in the brackets."
            let right = Expr.product(front.factors + [inside])
            return Diagnosis(mistake: Mistake(.factoring, hint, weight: 6), correction: (new.unsigned.isNegative ? .negative(right) : right).latex, isExplained: !isLinear(old))
        }
        return nil
    }

    /// `x^{2}+5x = x(x+5x)`. But `6x+9 = 3(2x+9)` and `x^{2}+6x = x(x+4)` may be equations.
    private func takenOut(_ old: Expr, _ new: Expr) -> Diagnosis? {
        let equations = EquationDiagnosis(algebra: algebra, solver: Solver(algebra: algebra), budget: budget)
        guard let slip = equations.takenOut(old, new) else { return equations.wrongFront(old, new).map { Diagnosis(mistake: $0.mistake, right: $0.right, isExplained: false) } }
        return Diagnosis(mistake: slip.mistake, right: slip.right, isExplained: slip.mistake.weight > 6 && !isLinear(old))
    }

    private func isLinear(_ e: Expr) -> Bool {
        guard e.variables.count == 1, let x = e.variables.first, let f = algebra.form(e) else { return false }
        return f.top.degree(in: algebra.atom(.variable(x))) == 1
    }

    /// `\tan x\cdot\cos x = \frac{1}{\sin x}`
    private func reciprocal(_ old: Expr, _ new: Expr) -> Mistake? {
        if case .quotient(let a, let b) = old.unsigned.1, old.functions == new.functions, !a.isFractional, !b.isFractional, new.terms.count == 1 { return nil }
        guard !old.variables.isEmpty, !old.usesCalculus, !new.usesCalculus, budget.check(), Compare.values(.quotient(.one, new), old) == .equal else { return nil }
        // FAR = \frac{1}{AFR}: names with several letters
        if old.factors.count > 2, old.factors.allSatisfy({ $0.name?.first?.isUppercase == true }) { return nil }
        return Mistake(.invertedWrongFraction, "This is upside down: it is one over the right result.", weight: old.variables.count > 1 ? 5 : 2)
    }

    /// The other way round: what was written comes from a rule that is wrong, as in `x^{2}+4 = (x+2)^{2}`.
    private func turned(_ old: Expr, _ new: Expr) -> Mistake? {
        guard !new.children.isEmpty, let source = Fingerprint(old, names: old.variables.union(new.variables), integers: Compare.integerNames([old, new])) else { return nil }
        var best: Mistake?
        Slips(algebra: algebra, budget: budget).visit(new) { wrong, _, mistake in
            guard Self.twoWay.contains(mistake.kind), mistake.weight > best?.weight ?? 3, budget.check(), source.matches(wrong), Compare.values(wrong, old) == .equal else { return }
            var mistake = mistake
            if mistake.kind == .powerOfSum || mistake.kind == .crossTerm, let f = algebra.form(new) { mistake.hint = "Multiply out to check: \(new.inline) is \(algebra.expr(f).inline)." }
            best = mistake
        }
        return best
    }

    /// Rules whose words fit in both directions.
    private static let twoWay: Set<MistakeKind> = [.powerOfSum, .crossTerm, .rootOfSum, .functionOfSum, .logOfSum, .addedExponents, .addedFractions]

    /// Several slips often end in the same value. The one that also has the terms that were written is meant.
    struct Likeness {
        private let algebra: Algebra
        private let sides: [Expr]
        private let pieces: [Fraction]
        /// Whether like terms are put together: `4a^{2}-3`, but not `4a^{2}+1-4`.
        let isCollected: Bool

        init(_ e: Expr, _ algebra: Algebra) { self.init([e], algebra) }

        init(_ sides: [Expr], _ algebra: Algebra) {
            (self.algebra, self.sides) = (algebra, sides)
            pieces = Self.pieces(of: sides, algebra)
            isCollected = Set(pieces.map(\.top.terms.keys.first)).count == pieces.count
        }

        private static func pieces(of sides: [Expr], _ algebra: Algebra) -> [Fraction] {
            sides.flatMap(\.terms).flatMap { term -> [Fraction] in
                guard let f = algebra.form(term) else { return [] }
                return f.isPolynomial ? f.top.terms.map { Fraction(Poly($0.key, $0.value)) } : [f]
            }
        }

        func bonus(_ wrong: Expr) -> Int { bonus([wrong]) }

        /// `x^{2}+6x+9-x^{2}-6x+9` and `x^{2}+9-x^{2}+9` have the same value, but the first one has its middle terms.
        func isFuller(than wrong: Expr) -> Bool {
            guard pieces.count > 3, !Set(pieces.map(\.top.terms.keys.first)).isSubset(of: Self.pieces(of: [wrong], algebra).map(\.top.terms.keys.first)) else { return false }
            return pieces.allSatisfy { $0.isPolynomial && $0.top.terms.count == 1 }
        }

        func bonus(_ wrong: [Expr]) -> Int {
            var rest = Self.pieces(of: wrong, algebra)
            guard rest.count == pieces.count else { return 0 }
            for piece in pieces {
                guard let i = rest.firstIndex(of: piece) else { return 0 }
                rest.remove(at: i)
            }
            // 4a^{2}-4a+1-a^{2}-1 and 4a^{2}-4a-1-a^{2}+1 have the same terms, but not in the same places.
            return pieces.count > 2 && inOrder(wrong) == inOrder(sides) ? 5 : 2
        }

        private func inOrder(_ sides: [Expr]) -> [Fraction?] {
            sides.flatMap(\.terms).flatMap { term -> [Fraction?] in
                guard let f = algebra.form(term) else { return [nil] }
                let all = algebra.expr(f).terms.map(algebra.form)
                // -a^{2}+1 rather than 1-a^{2}
                return all.count == 2 && (all[0]?.top.leading.key.degree ?? 0) < (all[1]?.top.leading.key.degree ?? 0) ? all.reversed() : all
            }
        }
    }

    /// `\frac{x^{2}-9}{x^{2}-3x} = \frac{3}{x}`: the slip comes after \frac{x+3}{x}, which the student did not write down.
    private func afterCancelling(_ start: Expr, _ old: Expr) -> String {
        guard case .quotient(_, let b) = start.unsigned.1, case .quotient(_, let a) = old.unsigned.1, algebra.form(a)?.top.divided(by: algebra.form(b)?.top ?? .zero)?.constant == nil else { return "" }
        return "After cancelling, this is \(start.inline). "
    }

    /// The expression, and the same with brackets multiplied out one level, because several steps are often done at once.
    private func forms(of e: Expr) -> [Expr] {
        var result = [e]
        let opened = e.map { node -> Expr in
            switch node {
            case .list(.mixed, let all): return .sum(all)
            case .list(.ratio, _): return node.divided
            case .product(let all):
                guard let k = all.firstIndex(where: { $0.terms.count > 1 }), all.filter({ $0.terms.count > 1 }).count == 1 else { return node }
                var rest = all
                rest.remove(at: k)
                return .sum(all[k].terms.map { .multiply(rest + [$0]) })
            case .negative(.sum(let terms)): return .sum(terms.map(\.negated))
            case .sum(let all): return .sum(all.flatMap(\.terms))
            default: return node
            }
        }
        if opened != e { result.append(opened) }
        // |x-3|^{2} is (x-3)^{2}.
        let bare = e.map { node -> Expr in if case .power(.function(.abs, let u), let n) = node, !u.isComplex, let n = n.int, n % 2 == 0 { return .power(u, Expr(n)) } else { return node } }
        if bare != e { result.append(bare) }
        // a^{2}-(x-3)^{2} = a^{2}-x^{2}-6x+9
        let squared = e.map { node -> Expr in
            guard case .power(.sum(let all), 2) = node, all.count == 2, !all.allSatisfy({ $0.rational.map { $0.magnitude <= 10 } ?? false }) else { return node }
            let middle = Expr.multiply([2, all[0], all[1].unsigned.1])
            return .sum([algebra.form(.power(all[0], 2)).map(algebra.expr) ?? .power(all[0], 2), all[1].unsigned.isNegative ? .negative(middle) : middle, algebra.form(.power(all[1], 2)).map(algebra.expr) ?? .power(all[1], 2)])
        }
        if squared != e, squared.unsigned.1.terms.count < 7, !squared.usesCalculus, { if case .power = e { return false } else { return true } }() { result.append(squared) }
        // f'(2) with the derivative worked out
        if case .evaluated(let a, let x, let from, let to) = e, a.usesCalculus, from == nil, let f = algebra.form(a) { result.append(algebra.expr(f).replacing(x, with: to)) }
        if let f = algebra.form(opened) {
            let short = algebra.expr(f)
            // Nothing goes wrong in a finished number.
            if !result.contains(short), short.size(limit: 60) < 60, short.rational == nil { result.append(short) }
        }
        return result
    }

    /// `\cos(45^{\circ}+30^{\circ})` for `\cos 75^{\circ}`, if the student goes on with 45 and 30 degrees.
    private func split(_ old: Expr, like new: Expr) -> Expr? {
        guard case .function(let name, let u) = old, name.isTrigonometric, new.size(limit: 30) < 25 else { return nil }
        var found: [Expr] = []
        _ = new.contains { node in
            if case .function(let other, let v) = node, other.isTrigonometric, !found.contains(v) { found.append(v) }
            return false
        }
        guard found.count == 2, let whole = algebra.form(u) else { return nil }
        for (p, q) in [(found[0], found[1]), (found[0], found[1].negated), (found[1], found[0].negated)] where algebra.form(p + q) == whole { return .function(name, .sum([p, q])) }
        return nil
    }

    private func complex(_ old: Expr, _ new: Expr) -> Diagnosis? {
        var best: Diagnosis?
        for start in forms(of: old) {
            Slips(algebra: algebra, budget: budget).visit(start) { wrong, right, mistake in
                guard mistake.weight > best?.mistake.weight ?? Int.min, budget.check(), Compare.complex(wrong, new) == .equal else { return }
                best = Diagnosis(mistake: mistake, right: right)
            }
            if best.map({ $0.mistake.weight >= 3 }) == true { break }
        }
        // A rule about complex numbers says more than a general one.
        if let own = ComplexDiagnosis(algebra: algebra, budget: budget).explain(old, new), own.mistake.weight >= best?.mistake.weight ?? 0 { best = own }
        // i^{2} taken as 1 after multiplying out
        let wrong = new
        if best.map({ $0.mistake.weight < 3 }) ?? true {
            let marker = Expr.variable("\\iota"), open = old.replacing(part: .i, with: marker)
            if let f = algebra.form(open), f.isPolynomial {
                let c = f.top.coefficients(in: algebra.atom(marker))
                let folded = c.enumerated().reduce(Poly.zero) { $0 + $1.element.multiplied(by: $1.offset % 2 == 1 ? Monomial(atom: algebra.atom(.i)) : .one) }
                if c.count > 2, Compare.complex(algebra.expr(folded), wrong) == .equal {
                    best = Diagnosis(mistake: Mistake(.imaginarySquare, "$i^{2}$ is $-1$, not $1$.", weight: 5))
                }
            }
        }
        return best
    }

    /// `1-\frac{1}{2}` for `1-\frac{1^{2}-2}{2}`: a part with a negative value lost its minus.
    private func lostSigns(_ e: Expr, _ report: (Expr, Mistake) -> Void) {
        func walk(_ e: Expr, _ rebuild: @escaping (Expr) -> Expr, _ depth: Int) {
            guard depth < 8, budget.check() else { return }
            if case .sum(let all) = e, depth > 0, all.count > 1, e.variables.isEmpty, !e.usesCalculus, let value = algebra.form(e)?.constant, value.isNegative {
                report(rebuild(Expr(-value)), Mistake(.wrongSign, "Check the sign of \(e.inline): it is \(Expr(value).inline).", weight: 5))
            }
            let children = e.children
            for i in children.indices where !children[i].children.isEmpty {
                walk(children[i], { new in
                    var all = children
                    all[i] = new
                    return rebuild(e.with(all))
                }, depth + 1)
            }
        }
        walk(e, { $0 }, 0)
    }

    /// `2+\frac{1}{4}` for `2-\frac{2^{2}-3}{4}`: all is right but the sign between two terms.
    private func signBetween(_ part: Part, _ old: Expr) -> Mistake? {
        guard old.terms.count > 1, part.old != old, old.variables.isEmpty, part.new.variables.isEmpty, part.old.terms.count == 1, part.new.terms.count == 1, part.old.unsigned.isNegative != part.new.unsigned.isNegative, part.old.unsigned.1.steps > 1, Compare.values(part.old, part.new.negated) == .equal else { return nil }
        return Mistake(.wrongSign, "\(part.new.unsigned.1.inline) is \(part.old.unsigned.isNegative ? "subtracted" : "added") here. Check the sign in front of it.", weight: 5)
    }

    // MARK: Calculus

    /// Slips in the derivatives, integrals and limits inside an expression.
    private func calculus(_ e: Expr, _ report: (Expr, Mistake) -> Void) {
        func walk(_ e: Expr, _ rebuild: @escaping (Expr) -> Expr, _ depth: Int) {
            guard depth < 6, budget.check() else { return }
            switch e {
            case .derivative(.integral(let a, let t, let from?, let to?), let x, let order) where order == 1: area(a, t, from, to, by: x) { report(rebuild($0), $1) }
            case .derivative(let a, let x, let order) where order == 1:
                report(rebuild(a), Mistake(.derivative, "\(a.inline) still has to be differentiated.", weight: 2))
                for (wrong, mistake) in a.misdifferentiated(by: x) { report(rebuild(wrong), mistake.about(x, in: a)) }
            case .derivative(let a, let x, let order) where order > 1:
                let inner = Expr.derivative(a, by: x, order: order - 1)
                report(rebuild(inner), Mistake(.derivative, "This is the derivative of order \(order - 1). Differentiate \(order == 2 ? "twice" : "\(order) times").", weight: 3))
                for (wrong, mistake) in (algebra.form(inner).map(algebra.expr) ?? inner).misdifferentiated(by: x) { report(rebuild(wrong), mistake.about(x, in: a)) }
            case .integral(let a, let x, let from, let to): integral(a, x, from, to) { report(rebuild($0), $1) }
            case .limit(let a, let x, let to, let side): limit(a, x, to, side) { report(rebuild($0), $1) }
            case .evaluated(let a, let x, let from?, let to):
                report(rebuild(a.replacing(x, with: from) - a.replacing(x, with: to)), Mistake(.boundsSwapped, "The upper bound comes first: $F(b)-F(a)$.", weight: 4))
                report(rebuild(a.replacing(x, with: from) + a.replacing(x, with: to)), Mistake(.wrongSign, "Subtract the value at the lower bound: $F(b)-F(a)$.", weight: 4))
                report(rebuild(a.replacing(x, with: to)), Mistake(.integral, "The value at the lower bound \(from.inline) has to be subtracted. It is not $0$ here.", weight: 4))
            case .series(let a, let k, let from, let to, false):
                report(rebuild(.series(a, by: k, from: from + .one, to: to, isProduct: false)), Mistake(.series, "The sum starts at $\(k)=\(from.latex)$: the first term is missing.", weight: 3))
                report(rebuild(.series(a, by: k, from: from, to: to - .one, isProduct: false)), Mistake(.series, "The last term, for $\(k)=\(to.latex)$, is missing.", weight: 3))
                report(rebuild(a.replacing(k, with: to)), Mistake(.series, "This is only the last term. Add up all terms from $\(k)=\(from.latex)$ to $\(to.latex)$.", weight: 3))
            default: break
            }
            let children = e.children
            for i in children.indices where !children[i].children.isEmpty {
                walk(children[i], { new in
                    var all = children
                    all[i] = new
                    return rebuild(e.with(all))
                }, depth + 1)
            }
        }
        if e.usesCalculus || e.contains(where: { if case .series = $0 { return true } else { return false } }) { walk(e, { $0 }, 0) }
    }

    private func integral(_ a: Expr, _ x: String, _ from: Expr?, _ to: Expr?, _ report: (Expr, Mistake) -> Void) {
        func whole(_ f: Expr) -> Expr { from.flatMap { from in to.map { f.replacing(x, with: $0) - f.replacing(x, with: from) } } ?? f }
        // Between bounds a constant leaves 0, whatever the slip was.
        for (wrong, mistake) in misintegrated(a, x) where from == nil || wrong.depends(on: x) { report(whole(wrong), mistake) }
        if let from, let to, !to.isZero, algebra.form(from + to)?.isZero == true {
            // \int_{-2}^{2}x^{3}\,dx = 2\int_{0}^{2}x^{3}\,dx, \int_{-2}^{2}x^{2}\,dx = 0
            report(.multiply([.two, .integral(a, by: x, from: .zero, to: to)]), Mistake(.integral, "Doubling one half only works if \(a.inline) has the same values for $-\(x)$ and $\(x)$.", weight: 6))
            report(.zero, Mistake(.integral, "The two halves only cancel if \(a.inline) changes its sign when \(Expr.variable(x).inline) does.", weight: 6))
        }
        if let from, let to, let f = a.antiderivative(by: x, algebra) {
            let (p, q) = (f.replacing(x, with: from), f.replacing(x, with: to))
            // = -8 for [x^{3}]_{0}^{2} is rather a lost sign.
            if algebra.form(p)?.isZero != true { report(p - q, Mistake(.boundsSwapped, "The upper bound comes first: $F(b)-F(a)$.", weight: 3)) }
            report(q, Mistake(.integral, "The value at the lower bound \(from.inline) has to be subtracted. It is not $0$ here.", weight: 3))
            report(q + p, Mistake(.wrongSign, "Subtract the value at the lower bound: $F(b)-F(a)$.", weight: 3))
            if a.depends(on: x), case let change = a.replacing(x, with: to) - a.replacing(x, with: from), algebra.form(change)?.isZero != true { report(change, Mistake(.integral, "Put the bounds into an antiderivative, not into \(a.inline) itself.", weight: 3)) }
        }
    }

    /// `\frac{d}{dx}\int_{0}^{x^{2}}\cos t\,dt = \cos x^{2}`
    private func area(_ a: Expr, _ t: String, _ from: Expr, _ to: Expr, by x: String, _ report: (Expr, Mistake) -> Void) {
        let (p, q) = (a.replacing(t, with: from), a.replacing(t, with: to)), slope = algebra.form(to.differentiated(by: x)).map(algebra.expr) ?? .one
        if to.depends(on: x), !slope.isOne { report(q, Mistake(.chainRule, "The upper bound is \(to.inline), so its derivative \(slope.inline) comes in as a factor.", weight: 6)) }
        if to.depends(on: x), let f = a.antiderivative(by: t, algebra), case let (start, end) = (f.replacing(t, with: from), f.replacing(t, with: to)) {
            for wrong in [end, end - start] { report(wrong, Mistake(.derivative, "Nothing is integrated here: the derivative undoes the integral. Put \(to.inline) into \(a.inline).", weight: 6)) }
        }
        if !from.depends(on: x) { report(q - p, Mistake(.derivative, "The lower bound \(from.inline) is fixed, so it adds nothing to the derivative.", weight: 6)) }
        if !to.depends(on: x), from.depends(on: x) { report(p, Mistake(.wrongSign, "\(Expr.variable(x).inline) is the lower bound here, so there is a minus in front.", weight: 6)) }
        if to == .variable(x) { report(a.differentiated(by: t).replacing(t, with: to), Mistake(.derivative, "The derivative takes the integral away. What is left is \(a.inline) at $\(t)=\(x)$, and it is not differentiated again.", weight: 6)) }
    }

    /// Antiderivatives with one slip, without bounds and constant.
    func misintegrated(_ a: Expr, _ x: String) -> [(Expr, Mistake)] {
        guard budget.check() else { return [] }
        let v = Expr.variable(x)
        var result: [(Expr, Mistake)] = [(a.differentiated(by: x), Mistake(.differentiatedInstead, "This is the derivative of \(a.inline). Go the other way: which function has \(a.inline) as its derivative?", weight: 2))]
        func integrate(_ e: Expr) -> Expr? { e.antiderivative(by: x, algebra) }
        // \int|x-1|\,dx
        var bars: Expr?
        let plain = a.map { node -> Expr in
            guard case .function(.abs, let u) = node, u.depends(on: x) else { return node }
            bars = bars ?? u
            return u
        }
        if let bars, let f = integrate(plain) { result.append((f, Mistake(.absoluteValue, "The bars cannot be left out where \(bars.inline) is negative. Split the integral where $\(bars.latex)=0$.", weight: 6))) }
        if !a.depends(on: x) { return [(a, Mistake(.integral, "The integral of a constant is the constant times \(v.inline).", weight: 2)), (.zero, Mistake(.differentiatedInstead, "This is the derivative of \(a.inline), not its integral.", weight: 2))] }
        switch a {
        case .sum(let all):
            // 4x^{3}-6x: no term was divided, or every term was multiplied.
            let rule = "$\\int x^{n}\\,dx=\\frac{x^{n+1}}{n+1}+C$. ", raised = Expr.multiply([v, a])
            result.append((raised, Mistake(.integralPowerRule, rule + "Divide every term by its new exponent.", weight: 4)))
            result.append((.multiply([v, raised.differentiated(by: x)]), Mistake(.integralPowerRule, rule + "Divide by the new exponent, do not multiply.", weight: 3)))
            let right = all.map(integrate)
            for i in all.indices {
                for (wrong, mistake) in misintegrated(all[i], x) {
                    var parts = right
                    parts[i] = wrong
                    guard parts.allSatisfy({ $0 != nil }) else { continue }
                    result.append((.add(parts.map { $0! }), mistake))
                }
            }
        case .negative(let b): result += misintegrated(b, x).map { (.negative($0.0), $0.1) }
        case .product(let all):
            let constant = all.filter { !$0.depends(on: x) }, rest = all.filter { $0.depends(on: x) }
            if !constant.isEmpty {
                let inner = Expr.times(rest)
                result += misintegrated(inner, x).map { (.multiply(constant + [$0.0]), $0.1) }
                if let f = integrate(inner) { result.append((f, Mistake(.integralFactor, "The factor \(Expr.times(constant).inline) stays in front of the integral.", weight: 2))) }
            } else if rest.count == 2 {
                let parts = rest.map(integrate)
                if let p = parts[0], let q = parts[1] { result.append((.product([p, q]), Mistake(.byParts, "The integral of a product is not the product of the integrals. " + advice(rest, x), weight: 4))) }
                for i in 0..<2 {
                    guard let g = parts[1 - i] else { continue }
                    // \int fg' = fg \pm \int f'g
                    let f = rest[i], inner = Expr.multiply([f.differentiated(by: x), g])
                    let hint = "Integration by parts: $\\int uv^{\\prime}\\,dx=uv-\\int u^{\\prime}v\\,dx$."
                    if let rest = integrate(algebra.form(inner).map(algebra.expr) ?? inner) {
                        // \sin^{2}x for \int\sin x\cos x\,dx only lacks a factor.
                        for (wrong, end) in [(Expr.product([f, g]) + rest, g.unsigned.isNegative ? " Here $v$ has a minus of its own, so the two make a plus." : " The second part is subtracted."), (.product([f, g]), " The second part is missing.")] where algebra.form(.quotient(wrong.differentiated(by: x), a))?.constant == nil {
                            result.append((wrong, Mistake(.byParts, hint + end, weight: 3)))
                        }
                    }
                }
            }
        case .quotient(let p, let q):
            if !q.depends(on: x) { result += misintegrated(p, x).map { (.divide($0.0, q), $0.1) } }
            if q.depends(on: x), p.depends(on: x), let f = integrate(p), let g = integrate(q) { result.append((.quotient(f, g), Mistake(.integral, "The integral of a quotient is not the quotient of the integrals.", weight: 4))) }
            if !p.depends(on: x) {
                let logarithm = Expr.multiply([p, .function(.ln, .function(.abs, q))])
                if let k = slope(q, x) { if !k.isOne { result += factor(logarithm, k) } } else {
                    let inner = q.differentiated(by: x), change = algebra.form(inner).map(algebra.expr) ?? inner
                    result.append((logarithm, Mistake(.integral, "$\\int\\frac{1}{u}\\,dx=\\ln|u|$ only works if $u^{\\prime}$ stands above the fraction bar. Here $u=\(q.latex)$ and $u^{\\prime}=\(change.latex)$.", weight: 3)))
                }
                if q == v { result.append((.multiply([p, .divide(.power(v, .zero), .zero)]), Mistake(.integralPowerRule, "The power rule does not work for $x^{-1}$: $\\int\\frac{1}{x}\\,dx=\\ln|x|+C$.", weight: 4))); result.append((.multiply([.negative(p), .power(v, -2)]), Mistake(.differentiatedInstead, "$\\int\\frac{1}{x}\\,dx=\\ln|x|+C$. This is the derivative.", weight: 4))) }
                if case .power(let u, let n) = q, let n = n.rational { result += powers(u, -n, x).map { (.multiply([p, $0.0]), $0.1) } }
            }
        case .variable: result += powers(a, .one, x)
        case .power(let u, let n):
            if let n = n.rational, u.depends(on: x) { result += powers(u, n, x) }
            if !u.depends(on: x), let k = slope(n, x) {
                let log = Expr.function(.ln, u)
                if u != .e { result.append((.divide(.multiply([a, log]), k), Mistake(.integral, "Integrating $a^{x}$ divides by $\\ln a$. Multiplying by it is for the derivative.", weight: 3))) }
                if u != .e { result.append((.divide(a, k), Mistake(.integral, "$\\int a^{x}\\,dx=\\frac{a^{x}}{\\ln a}+C$.", weight: 3))) }
                result.append((.divide(.power(u, .add([n, .one])), .add([n, .one])), Mistake(.integralPowerRule, "The power rule needs the variable in the base. $\\int e^{x}\\,dx=e^{x}+C$.", weight: 3)))
                if !k.isOne { result += factor(u == .e ? a : .divide(a, log), k) }
            }
        case .root(let u, let n): if let n = n.rational?.inverse { result += powers(u, n, x) }
        case .function(let name, let u):
            guard let k = slope(u, x), let right = integrate(.function(name, v))?.replacing(x, with: u) else { break }
            result.append((.divide(.negative(right), k), Mistake(.integralSign, "Check the sign: the integral of \(Expr.function(name, v).inline) is \((integrate(.function(name, v)) ?? v).inline).", weight: 3)))
            if !k.isOne { result += factor(right, k) }
            if name == .ln { result.append((.quotient(.one, u), Mistake(.differentiatedInstead, "$\\frac{1}{x}$ is the derivative of $\\ln x$. For the integral use parts: $\\int\\ln x\\,dx=x\\ln x-x+C$.", weight: 4))) }
        default: break
        }
        return result
    }

    private func slope(_ u: Expr, _ x: String) -> Expr? {
        guard let f = algebra.form(u.differentiated(by: x)), !f.isZero else { return nil }
        let k = algebra.expr(f)
        return k.depends(on: x) ? nil : k
    }

    /// Slips with the factor of a linear inside.
    private func factor(_ f: Expr, _ k: Expr) -> [(Expr, Mistake)] {
        [(f, Mistake(.integralFactor, "The inside has the derivative \(k.inline), so divide by \(k.inline).", weight: 4)),
         (.multiply([k, f]), Mistake(.integralFactor, "Divide by the inner derivative \(k.inline) when you integrate. Multiplying is for the derivative.", weight: 4))]
    }

    private func powers(_ u: Expr, _ n: Rational, _ x: String) -> [(Expr, Mistake)] {
        let m = n + .one, rule = "$\\int x^{n}\\,dx=\\frac{x^{n+1}}{n+1}+C$. "
        guard !m.isZero else { return [] }
        let (up, new) = (Expr.power(u, Expr(m)), Expr(m))
        // \int\sin^{3}x\,dx = \frac{\sin^{4}x}{4}
        guard let k = slope(u, x) else {
            let whole = Expr.divide(up, new).neat, inner = u.differentiated(by: x)
            let mistake = Mistake(.integralPowerRule, "The power rule works for powers of \(Expr.variable(x).inline), not of \(u.inline). Differentiating \(whole.inline) also brings the factor \((algebra.form(inner).map(algebra.expr) ?? inner).inline).", weight: 4)
            return [(whole, mistake), (up, mistake)]
        }
        func over(_ e: Expr) -> Expr { .divide(e, k) }
        var result: [(Expr, Mistake)] = [
            (over(up), Mistake(.integralPowerRule, rule + "Divide by the new exponent \(new.inline).", weight: 4)),
            (over(.multiply([new, up])), Mistake(.integralPowerRule, rule + "Divide by the new exponent, do not multiply.", weight: 3)),
            (over(.divide(up, Expr(n))), Mistake(.integralPowerRule, rule + "Divide by the new exponent \(new.inline), not by the old one.", weight: 4)),
            (over(.multiply([Expr(n), up])), Mistake(.integralPowerRule, rule, weight: 2)),
            (over(.divide(.power(u, Expr(n)), Expr(n))), Mistake(.integralPowerRule, rule + "The exponent goes up by one.", weight: 3)),
            (over(.divide(.power(u, Expr(n)), new)), Mistake(.integralPowerRule, rule + "The exponent goes up by one.", weight: 3)),
        ]
        if n.isNegative { result.append((over(.divide(.power(u, Expr(n - .one)), Expr(n - .one))), Mistake(.integralPowerRule, rule + "One more than \(Expr(n).inline) is \(new.inline).", weight: 4))) }
        if !k.isOne { result += factor(.divide(up, new), k) }
        return result
    }

    private func limit(_ a: Expr, _ x: String, _ to: Expr, _ side: Int, _ report: (Expr, Mistake) -> Void) {
        guard let right = a.exactLimit(by: x, to: to, side: side, algebra) else { return }
        if case .quotient(let p, let q) = a {
            let above = p.exactLimit(by: x, to: to, side: side, algebra), below = q.exactLimit(by: x, to: to, side: side, algebra)
            if above?.isZero == true, below?.isZero == true {
                let hint = "Putting in \(to.inline) gives $\\frac{0}{0}$, which says nothing yet. Cancel a common factor or use l'Hôpital's rule."
                for wrong in [Expr.zero, .one] where wrong != right { report(wrong, Mistake(.limitIndeterminate, hint, weight: 4)) }
            }
            if above?.isInfinite == true, below?.isInfinite == true {
                let hint = "$\\frac{\\infty}{\\infty}$ says nothing yet. Compare the highest powers of \(Expr.variable(x).inline)."
                for wrong in [Expr.zero, .one, .infinity, .negative(.infinity)] where wrong != right { report(wrong, Mistake(.limitAtInfinity, hint, weight: 4)) }
            }
        }
        if to.unsigned.1 == .infinity {
            report(right.negated, Mistake(.limitAtInfinity, "Check the sign: what does each part do for \(Expr.variable(x).inline) towards \(to.inline)?", weight: 4))
            if let other = a.exactLimit(by: x, to: to.negated, side: 0, algebra), other != right { report(other, Mistake(.limitAtInfinity, "This is the limit for the other direction. Here \(Expr.variable(x).inline) goes to \(to.inline).", weight: 5)) }
            report(.zero, Mistake(.limitAtInfinity, a.contains { if case .root = $0 { return true } else { return false } } ? "$\\infty-\\infty$ says nothing yet. Multiply by the sum of the two parts, over itself." : "Compare the highest powers of numerator and denominator.", weight: 1))
            if case .power(let p, let n) = a, let p = p.exactLimit(by: x, to: to, side: side, algebra), p.isOne, n.exactLimit(by: x, to: to, side: side, algebra)?.isInfinite == true {
                report(.one, Mistake(.limitIndeterminate, "$1^{\\infty}$ says nothing yet: the base goes to $1$ while the exponent grows. Take the logarithm first.", weight: 4))
            }
        } else {
            report(right.negated, Mistake(.wrongSign, "Check the sign of this limit.", weight: 1))
        }
    }
}

extension Expr {
    fileprivate var isPowerOfOne: Bool { if case .power(.one, _) = self { return true } else { return false } }

    /// The same numerator over the same denominator, or the same number.
    /// `2(x+3)` and `(x+3)^{2}` have `x+3` in brackets.
    func hasInBrackets(_ sum: Expr) -> Bool {
        switch self {
        case .product(let all): return all.contains(sum)
        case .power(let base, _): return base == sum
        default: return false
        }
    }

    func looksLike(_ other: Expr, _ algebra: Algebra) -> Bool {
        if isPowerOfOne { return other.isPowerOfOne }
        // (x+3-x-3)(x+3+x-3) is 0 as well.
        if case .product(let all) = self, all.allSatisfy({ $0.terms.count > 1 }) { return other.factors.map { algebra.form($0) } == all.map { algebra.form($0) } }
        if hasLogarithm, !variables.isEmpty { return terms.count == other.terms.count }
        guard case .quotient(let a, let b) = self.unsigned.1, !variables.isEmpty else { return variables.isEmpty }
        if b.isOne { return true }
        guard case .quotient(let p, let q) = other.unsigned.1 else { return false }
        return algebra.form(a) == algebra.form(p) && algebra.form(b) == algebra.form(q)
    }
}
