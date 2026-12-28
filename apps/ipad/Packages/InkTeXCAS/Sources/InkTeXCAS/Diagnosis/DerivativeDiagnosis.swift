import Foundation

/// Explains a wrong derivative: which rule was applied wrongly, and to what.
struct DerivativeDiagnosis {
    let algebra: Algebra
    let budget: Budget

    // MARK: The right result

    /// The derivative as one would write it, by each letter of `path` in turn.
    func result(_ a: Expr, by path: [String]) -> Expr {
        path.reduce(a) { shaped($0.differentiated(by: $1)) }
    }

    /// The shortest usual form. Powers of brackets stay together, and denominators are not multiplied out.
    func shaped(_ e: Expr) -> Expr {
        if e.isUndefined || e.hasOpenPart { return e.neat }
        guard !e.hasDecimals else {
            let short = [e.neat, e].map(\.withNumbersJoined).min { $0.size(limit: 300) <= $1.size(limit: 300) }!
            guard let form = algebra.form(e).map(algebra.expr), form.size(limit: 300) < short.size(limit: 300) else { return short }
            return form
        }
        let neat = e.neat
        var best = neat, size = neat.size(limit: 300) * 20
        func offer(_ e: Expr, _ price: Int) {
            let cost = e.size(limit: 300) * price
            if cost < size { (best, size) = (e, cost) }
        }
        let (isNegative, body) = neat.unsigned
        if case .quotient(let a, let b) = body, a.terms.count > 1, let top = algebra.form(a).map(algebra.expr) {
            let short = Expr.quotient(top, b).neat
            offer(isNegative ? .negative(short) : short, 20)
        }
        // -2x\cos x+x^{2}\sin x for -(2x\cos x-x^{2}\sin x)
        if isNegative || body.factors.first?.rational != nil, body.factors.count < 3, body.factors.last!.terms.count > 1 { offer(opened(neat), 19) }
        if let f = algebra.form(neat) {
            offer(algebra.expr(f), neat.isPolynomialLike ? 20 : 23)
            if case .quotient = body, let product = algebra.factored(f) { offer(product, 23) }
            if let short = algebra.withRootBelow(f) { offer(short, 18) }
        }
        // 1-x^{2} rather than -x^{2}+1
        return best.map { node in
            guard case .sum(let all) = node, all.count == 2, all[0].unsigned.isNegative, !all[1].unsigned.isNegative else { return node }
            return .sum([all[1], all[0]])
        }
    }

    /// A side of a differentiated equation: `3(y+xy')` as `3y+3xy'`.
    func opened(_ e: Expr) -> Expr {
        let all = e.neat.terms.flatMap { term -> [Expr] in
            let (isNegative, body) = term.unsigned
            guard case .product(let factors) = body, let k = factors.firstIndex(where: { $0.terms.count > 1 }), factors.filter({ $0.rational != nil }).count == factors.count - 1 else { return isNegative ? body.terms.map(\.negated) : body.terms }
            return factors[k].terms.map { part in
                let whole = Expr.multiply(factors.enumerated().map { $0.offset == k ? part : $0.element })
                return isNegative ? whole.negated : whole
            }
        }
        return Expr.total(all).neat
    }

    // MARK: Slips in the rules

    /// The slip in differentiating `a` that leads to `new`. `place` puts a value in for a derivative at one point.
    func slip(_ a: Expr, _ x: String, _ new: Expr, at place: (Expr) -> Expr = { $0 }) -> Mistake? {
        guard let target = ExpressionDiagnosis.Fingerprint(new, names: a.variables.union(new.variables), integers: []) else { return nil }
        let likeness = ExpressionDiagnosis.Likeness(new, algebra), hasMinus = new.contains { if case .negative = $0 { return true } else { return false } }
        var best: Mistake?, score = Int.min
        let slips = a.misdifferentiated(by: x) + indexAbove(a, x, new) + otherForms(of: a, for: new).flatMap { form in
            form.misdifferentiated(by: x).map { wrong, mistake in (wrong, Mistake(mistake.kind, mistake.hint, weight: mistake.weight + (mistake.kind == .wrongSign ? 0 : 2))) }
        }
        for (wrong, mistake) in slips where mistake.weight + 2 > score && budget.check() {
            let wrong = place(wrong)
            guard !wrong.isUndefined, target.matches(wrong), hasMinus || !mistake.hint.hasSuffix(Expr.partsAreAdded), Compare.values(wrong, new).isEqual else { continue }
            let total = mistake.weight + likeness.bonus(wrong)
            if total > score { (best, score) = (mistake, total) }
        }
        best?.weight += 4
        return best
    }

    /// How the student may have written the function before differentiating it, by the look of the result: `\frac{\sin x}{\cos x}` for the tangent, `3x^{-2}` for `\frac{3}{x^{2}}`.
    private func otherForms(of a: Expr, for new: Expr) -> [Expr] {
        var result: [Expr] = []
        func isRatio(_ e: Expr) -> Bool { if case .function(let name, _) = e { return [.tan, .cot, .sec, .csc].contains(name) } else { return false } }
        if a.contains(where: isRatio), !new.contains(where: isRatio) {
            result.append(a.map { node in
                switch node {
                case .function(.tan, let u): return .quotient(.function(.sin, u), .function(.cos, u))
                case .function(.cot, let u): return .quotient(.function(.cos, u), .function(.sin, u))
                case .function(.sec, let u): return .quotient(.one, .function(.cos, u))
                case .function(.csc, let u): return .quotient(.one, .function(.sin, u))
                default: return node
                }
            })
        }
        if new.hasBarePower, case let powers = inPowers(a), powers != a { result.append(powers) }
        return result
    }

    /// `3x^{-2}` for `\frac{3}{x^{2}}`, and `x^{\frac{2}{3}}` for `\sqrt[3]{x^{2}}`
    private func inPowers(_ a: Expr) -> Expr {
        let roots = a.map { node -> Expr in
            guard case .root(let u, let n) = node, let n = n.rational, !n.isZero, !u.variables.isEmpty else { return node }
            guard case .power(let v, let m) = u, let m = m.rational, let ratio = m.divided(by: n) else { return .power(u, Expr(Rational.one.divided(by: n)!)) }
            return .power(v, Expr(ratio))
        }
        return roots.map { node -> Expr in
            guard case .quotient(let c, let b) = node, c.variables.isEmpty, !b.variables.isEmpty else { return node }
            guard case .power(let u, let n) = b, let n = n.rational else { return .multiply([c, .power(b, .minusOne)]) }
            return .multiply([c, .power(u, b.hasDecimals ? .written(-n) : Expr(-n))])
        }
    }

    /// The derivative in the way of the student: `-\frac{1}{2}x^{-\frac{3}{2}}` for someone who writes roots and fractions as powers.
    func shaped(_ right: Expr, of a: Expr, by x: String, like new: Expr) -> Expr {
        // 2\cos 2x for \sin 2x, also if the function was \sin^{2} x
        let direct = result(a, by: [x])
        if direct.size(limit: 60) < right.size(limit: 60), Compare.values(direct, right).isEqual { return shaped(direct, of: a, by: x, like: new) }
        func isMonomial(_ e: Expr) -> Bool {
            let parts = e.unsigned.1.factors.filter { $0.depends(on: x) }
            guard parts.count < 2, let part = parts.first else { return true }
            if case .power(.variable, let n) = part { return n.rational != nil } else { return part.name != nil }
        }
        guard new.hasBarePower, case let powers = inPowers(a), powers.terms.allSatisfy(isMonomial) else { return right }
        let terms = powers.terms.map { $0.differentiated(by: x) }
        let result = powers.hasDecimals ? Expr.add(terms.map(\.withNumbersJoined)) : Expr.add(terms.map(\.neat)).neat
        return !result.isUndefined && Compare.values(result, right).isEqual ? result : right
    }

    /// `\frac{3}{2}x^{\frac{1}{2}}` for the derivative of `\sqrt[3]{x^{2}}`
    private func indexAbove(_ a: Expr, _ x: String, _ new: Expr) -> [(Expr, Mistake)] {
        guard new.hasBarePower else { return [] }
        var hint: String?
        let wrong = a.map { node -> Expr in
            guard case .root(let u, let n) = node, u.depends(on: x), let n = n.rational else { return node }
            let (v, m) = { () -> (Expr, Rational) in if case .power(let v, let m) = u, let m = m.rational { return (v, m) } else { return (u, .one) } }()
            guard !m.isZero, m != n, let right = m.divided(by: n), let turned = n.divided(by: m) else { return node }
            hint = "\(node.inline) is \(Expr.power(v, Expr(right)).inline): the index of the root goes below."
            return .power(v, Expr(turned))
        }
        return hint.map { [(wrong.differentiated(by: x), Mistake(.powerRule, $0, weight: 3))] } ?? []
    }

    /// Explains a derivative by the function it comes from.
    /// - Parameter a: What was differentiated last: the function, or the derivative one order lower.
    func explain(_ a: Expr, _ x: String, _ new: Expr) -> Diagnosis {
        let right = result(a, by: [x])
        func found(_ mistake: Mistake) -> Diagnosis { Diagnosis(mistake: mistake, correction: right.latex, right: right) }
        let power = exponent(of: a, x, new)
        if let mistake = power?.isHidden == true ? power?.mistake : slip(a, x, new) ?? power?.mistake ?? half(of: a, x, new) { return found(mistake) }
        // The rule may be right and the algebra after it wrong. The page does not show the form that this compares with.
        /// `2x` in `\sin 2x`
        func insides(_ e: Expr) -> Set<Expr> {
            var result = Set<Expr>()
            e.visit { if case .function(let name, let u) = $0, name.isTrigonometric { result.insert(u) } }
            return result
        }
        for form in [a.differentiated(by: x), right] where budget.check() {
            if let slip = ExpressionDiagnosis(algebra: algebra, budget: budget).explain(form, new), slip.isExplained, slip.mistake.weight >= 3, !slip.isFarFetched(for: new), !slip.mistake.hint.contains(form.unsigned.1.inline) {
                // An identity only comes into play where the angle changes.
                if slip.mistake.kind == .trigIdentity, insides(new).isSubset(of: insides(form)) { continue }
                return found(slip.mistake)
            }
        }
        return found(part(of: a, x, new) ?? rule(for: a, x))
    }

    /// `5x^{3}` for the derivative of `x^{5}`, alone or in a sum: the right number in front, but the exponent is not one less.
    /// - Returns: The mistake, and whether the function has the power as a root or below a fraction bar.
    private func exponent(of a: Expr, _ x: String, _ new: Expr) -> (mistake: Mistake, isHidden: Bool)? {
        typealias Monomial = (front: Expr, power: Expr, n: Rational)
        func monomials(_ e: Expr) -> [Monomial]? {
            var result = [Monomial]()
            for term in inPowers(e).terms {
                var front = [Expr](), power: Expr?, (isNegative, size) = term.unsigned
                if case .quotient(let top, let below) = size, below.variables.isEmpty { (size, front) = (top, [.quotient(.one, below)]) }
                var n = Rational.zero
                for factor in size.factors {
                    if !factor.depends(on: x) { front.append(factor); continue }
                    if factor == .variable(x) { n = n + .one } else if case .power(.variable(x), let m) = factor, let m = m.rational { n = n + m } else { return nil }
                    power = power == nil ? factor : .power(.variable(x), a.hasDecimals ? .written(n) : Expr(n))
                }
                let number = Expr.multiply(front)
                result.append((isNegative ? number.negated : number, power ?? .one, n))
            }
            return result
        }
        guard var old = monomials(a), var written = monomials(new) else { return nil }
        old.removeAll { term in
            if term.n.isZero { return true }
            guard let i = written.firstIndex(where: { $0.n == term.n - .one && Compare.values($0.front, .multiply([term.front, Expr(term.n)])).isEqual }) else { return false }
            written.remove(at: i)
            return true
        }
        guard old.count == 1, written.count == 1, case .power(_, let m) = old[0].power, Compare.values(written[0].front, .multiply([old[0].front, m])).isEqual else { return nil }
        let rule = "Power rule: $\\left(x^{n}\\right)^{\\prime}=nx^{n-1}$. "
        // \frac{1}{x^{3}} and \sqrt{x}
        var other: Expr?
        if !a.contains(where: { $0 == old[0].power }) {
            if old[0].n.isNegative { other = .quotient(.one, .raise(.variable(x), Expr(-old[0].n))) } else { a.visit { if case .root = $0, self.inPowers($0) == old[0].power { other = $0 } } }
        }
        if let other { return (Mistake(.powerRule, rule + "\(other.inline) is \(old[0].power.inline), and one less than \(m.inline) is \(m.lowered.inline).", weight: 6), true) }
        return (Mistake(.powerRule, rule + "The exponent goes down by one: one less than \(m.inline) is \(m.lowered.inline).", weight: 6), false)
    }

    /// `\sqrt{1-x^{2}}-\frac{x}{\sqrt{1-x^{2}}}` for `x\sqrt{1-x^{2}}`: one part of the product rule is right, and the other is not. The same for the numerator of the quotient rule.
    private func half(of a: Expr, _ x: String, _ new: Expr) -> Mistake? {
        func d(_ e: Expr) -> Expr { e.differentiated(by: x) }
        func wrong(_ written: Expr, _ parts: [(value: Expr, words: String)]) -> String? {
            let terms = written.neatTerms
            guard terms.count > 1, terms.count < 7 else { return nil }
            /// Whether this part is on the page, as one term or as several.
            func isWritten(_ part: Expr) -> Bool {
                var left = terms
                for term in terms.contains(where: { Compare.values($0, part).isEqual }) ? [part] : part.neatTerms {
                    guard let i = left.firstIndex(where: { Compare.values($0, term).isEqual }) else { return false }
                    left.remove(at: i)
                }
                return !left.isEmpty
            }
            let found = parts.map { isWritten($0.value) }
            guard found[0] != found[1] else { return nil }
            return parts[found[0] ? 1 : 0].words
        }
        let (isNegative, body) = a.unsigned
        switch body {
        case .product(let all):
            let front = all.filter { !$0.depends(on: x) } + (isNegative ? [.minusOne] : []), rest = all.filter { $0.depends(on: x) }
            guard rest.count == 2 else { return nil }
            let parts = (0..<2).map { i in (Expr.multiply(front + [rest[1 - i], d(rest[i])]), "\(Expr.multiply(front + [rest[1 - i]]).inline) times the derivative of \(rest[i].inline)") }
            return wrong(new, parts).map { Mistake(.productRule, "Product rule: $(uv)^{\\prime}=u^{\\prime}v+uv^{\\prime}$. One part is right. Check the other one: it is \($0).", weight: 5) }
        case .quotient(let u, let v) where v.depends(on: x) && u.depends(on: x):
            guard case .quotient(let top, let below) = new.unsigned.1, Compare.values(below, .power(v, .two)).isEqual else { return nil }
            let parts = [(Expr.multiply([d(u), v]), "\(v.inline) times the derivative of \(u.inline)"), (Expr.negative(.multiply([u, d(v)])), "\(u.inline) times the derivative of \(v.inline)")]
            return wrong(new.unsigned.isNegative == isNegative ? top : top.negated, parts).map { Mistake(.quotientRule, "Quotient rule: $\\left(\\frac{u}{v}\\right)^{\\prime}=\\frac{u^{\\prime}v-uv^{\\prime}}{v^{2}}$. One part of the numerator is right. Check the other one: it is \($0).", weight: 5) }
        default: return nil
        }
    }

    /// The one term of a sum whose derivative is wrong.
    private func part(of a: Expr, _ x: String, _ new: Expr) -> Mistake? {
        let terms = a.neatTerms
        guard terms.count > 1, let written = algebra.form(new) else { return nil }
        let slopes = terms.map { algebra.form($0.differentiated(by: x)) }
        guard slopes.allSatisfy({ $0 != nil }), let gap = try? slopes.reduce(written, { try algebra.subtract($0, $1!) }) else { return nil }
        let pieces = new.neatTerms.compactMap(algebra.form)
        var suspects: [(Expr, Fraction)] = []
        for (term, slope) in zip(terms, slopes) {
            guard let found = try? algebra.add(gap, slope!), pieces.contains(found) else { continue }
            suspects.append((term, found))
        }
        guard suspects.count == 1, let (term, found) = suspects.first else { return nil }
        let (isNegative, size) = term.unsigned, wrong = algebra.expr(isNegative ? -found : found)
        return Mistake(.derivative, "Check the derivative of \(size.inline): it is not \(wrong.inline).", weight: 3)
    }

    /// Which rule to use, if nothing says what went wrong.
    private func rule(for a: Expr, _ x: String) -> Mistake {
        if !a.depends(on: x) { return Mistake(.constantRule, "\(a.inline) is a constant: it does not change with $\(x)$, so its derivative is $0$.", weight: 4) }
        let parts = a.unsigned.1.factors.filter { $0.depends(on: x) }, whole = Expr.times(parts)
        if parts.count > 1 { return Mistake(.productRule, "Use the product rule for \(whole.inline): $(uv)^{\\prime}=u^{\\prime}v+uv^{\\prime}$.", weight: 2) }
        switch whole {
        case .quotient(_, let b) where b.depends(on: x): return Mistake(.quotientRule, "Use the quotient rule for \(whole.inline): $\\left(\\frac{u}{v}\\right)^{\\prime}=\\frac{u^{\\prime}v-uv^{\\prime}}{v^{2}}$.", weight: 2)
        case .quotient(let u, _): return Mistake(.derivative, "Differentiate \(u.inline) again and keep the divisor.", weight: 2)
        case .function(_, let u) where u.name == nil, .root(let u, _) where u.name == nil, .power(let u, _) where u.name == nil && u.depends(on: x), .power(_, let u) where u.name == nil && u.depends(on: x):
            return Mistake(.chainRule, "Use the chain rule for \(whole.inline): differentiate the outside, keep the inside \(u.inline), and multiply by its derivative.", weight: 2)
        case .sum: return Mistake(.derivative, "Differentiate \(whole.inline) again, term by term.", weight: 2)
        default:
            let letters = a.variables.subtracting([x])
            return Mistake(.derivative, "Differentiate \(a.unsigned.1.inline) again" + (letters.isEmpty ? "." : ": only $\(x)$ varies, everything else counts as a constant."), weight: 2)
        }
    }

    /// `\frac{dy}{dx} = \frac{y'(t)}{x'(t)}` for a curve that is given by a parameter.
    func parametric(_ slope: Slope, _ new: Expr) -> Mistake {
        guard let body = slope.body, let pace = slope.pace, let t = slope.path.first else { return Mistake(.derivative, "Check this derivative again.", weight: 2) }
        let top = body.differentiated(by: t), rule = "$\\frac{dy}{dx}$ is $\\frac{dy}{d\(t)}$ divided by $\\frac{dx}{d\(t)}$"
        if slope.path.count == 2 {
            let wrong = top.differentiated(by: t), rule = "For the second derivative, differentiate $\\frac{dy}{dx}$ by $\(t)$ and divide by $\\frac{dx}{d\(t)}$ once more"
            if Compare.values(.quotient(wrong, pace.differentiated(by: t)), new).isEqual { return Mistake(.chainRule, rule + ". It is not the quotient of the second derivatives.", weight: 6) }
            if Compare.values(Expr.quotient(top, pace).differentiated(by: t), new).isEqual { return Mistake(.chainRule, rule + ".", weight: 6) }
            return Mistake(.chainRule, rule + ".", weight: 3)
        }
        if Compare.values(.quotient(pace, top), new).isEqual { return Mistake(.chainRule, rule + ", not the other way round.", weight: 6) }
        if Compare.values(.product([pace, top]), new).isEqual { return Mistake(.chainRule, rule + ". They are not multiplied.", weight: 6) }
        if Compare.values(top, new).isEqual { return Mistake(.chainRule, rule + ".", weight: 6) }
        return Mistake(.chainRule, rule + ". Check both parts.", weight: 3)
    }

    // MARK: Rewriting a derivative

    /// The slip in rewriting a derivative that is on the page already.
    /// - Parameter isRight: Nothing was wrong before, so the slip has to be in this step.
    func rewritten(_ old: Expr, _ new: Expr, isRight: Bool) -> Diagnosis? {
        var plain: Mistake?
        if case .quotient(let a, let b) = old.unsigned.1, case .quotient(let c, let d) = new.unsigned.1, let mistake = partlyCancelled(a, b, c, d) ?? halfCancelled(a, b, c, d) { return Diagnosis(mistake: mistake) }
        let slip = ExpressionDiagnosis(algebra: algebra, budget: budget).explain(old, new).flatMap { !isRight && $0.isFarFetched(for: new) ? nil : $0 }
        if let slip, slip.isExplained, slip.mistake.weight >= 3 { return slip }
        if case .quotient(let a, let b) = old.unsigned.1, case .quotient(let c, let d) = new.unsigned.1 {
            let sign: (Expr) -> Expr = { old.unsigned.isNegative == new.unsigned.isNegative ? $0 : $0.negated }
            if Compare.values(b, d).isEqual { plain = part(a, sign(c), "numerator") } else if Compare.values(a, sign(c)).isEqual { plain = part(b, d, "denominator") }
        }
        if let plain { return Diagnosis(mistake: plain) }
        guard isRight else { return nil }
        if let slip, slip.mistake.kind != .notEqual { return slip }
        return Diagnosis(mistake: Mistake(.derivative, "This is not equal to the derivative above. Check the step from \(old.inline).", weight: 2))
    }

    /// A slip in one half of a fraction.
    private func part(_ old: Expr, _ new: Expr, _ name: String) -> Mistake? {
        if let slip = ExpressionDiagnosis(algebra: algebra, budget: budget).explain(old, new), slip.isExplained, slip.mistake.weight >= 3 { return slip.mistake }
        guard let f = algebra.form(old), old.size(limit: 60) < 60 else { return nil }
        let right = algebra.expr(f)
        if right.size(limit: 12) < 12, right != old, old.steps > 1 { return Mistake(.arithmetic, "Check the \(name): \(old.inline) is \(right.inline).", weight: 3) }
        return Difference(algebra: algebra).describe(old, new).map { Mistake($0.kind, $0.hint, weight: 3) } ?? Mistake(.arithmetic, "Check the \(name): it is not equal to \(old.inline).", weight: 3)
    }

    /// `\frac{6y-3x^{2}}{3y^{2}-6x} = \frac{2y-3x^{2}}{y^{2}-2x}`: some terms were divided by 3 and others not.
    private func partlyCancelled(_ a: Expr, _ b: Expr, _ c: Expr, _ d: Expr) -> Mistake? {
        guard a.terms.count == c.terms.count, b.terms.count == d.terms.count, a.terms.count + b.terms.count > 2 else { return nil }
        var factor: Rational?, kept: [Expr] = []
        for (p, q) in zip(a.terms + b.terms, c.terms + d.terms) {
            guard let ratio = algebra.form(.quotient(p, q))?.constant, !ratio.isNegative else { return nil }
            if ratio.isOne { kept.append(p) } else if factor == nil || factor == ratio { factor = ratio } else { return nil }
        }
        guard let factor, factor.isInteger, let first = kept.first else { return nil }
        return Mistake(.illegalCancel, "Cancelling $\(Expr(factor).latex)$ divides every term above and below, also \(first.unsigned.1.inline).", weight: 6)
    }

    /// `\frac{x^{2}e^{x}-2xe^{x}}{x^{4}} = \frac{xe^{x}-2xe^{x}}{x^{3}}`: only one term was divided.
    private func halfCancelled(_ a: Expr, _ b: Expr, _ c: Expr, _ d: Expr) -> Mistake? {
        let (old, new) = (a.terms, c.terms)
        guard old.count == new.count, old.count > 1, let ratio = algebra.form(.quotient(b, d)), !(ratio.constant?.isOne ?? false), ratio.constant != -.one else { return nil }
        let factor = algebra.expr(ratio)
        guard ratio.constant == nil || old.count < 4 else { return nil }
        var kept: [Expr] = []
        for (p, q) in zip(old, new) {
            if Compare.values(p, q).isEqual { kept.append(p) } else if !Compare.values(p, .product([factor, q])).isEqual { return nil }
        }
        guard !kept.isEmpty, kept.count < old.count else { return nil }
        return Mistake(.illegalCancel, "Cancelling \(factor.inline) divides every term of the numerator, also \(kept[0].unsigned.1.inline).", weight: 6)
    }

    // MARK: Values at a point

    /// Explains a wrong value of a derivative, where `formula` is the derivative with its letters.
    func explain(value new: Expr, of formula: Expr, at point: [String: Expr]) -> Diagnosis {
        let put = formula.replacing(point), right = algebra.form(put).map(algebra.expr) ?? put
        func found(_ mistake: Mistake) -> Diagnosis { Diagnosis(mistake: mistake, correction: right.latex, right: right) }
        // 2\cos\frac{\pi}{6} for 2\cos 2x at \frac{\pi}{6}
        if let (x, value) = point.first, point.count == 1, value != right, let inside = formula.innerPart(x), Compare.values(formula.replacing(part: inside, with: value).replacing(point), new).isEqual {
            return found(Mistake(.substitution, "Inside stands \(inside.inline), not only $\(x)$: put $\(x)=\(value.latex)$ in there.", weight: 4))
        }
        // 2e^{2\cdot 0} with the exponent worked out
        let short = put.map { if case .power(let a, let n) = $0, n.rational == nil, let n = algebra.form(n)?.constant { return .power(a, Expr(n)) } else { return $0 } }
        if short != put, let slip = ExpressionDiagnosis(algebra: algebra, budget: budget).explain(short, new), slip.mistake.kind == .zeroExponent { return found(slip.mistake) }
        if put.steps > 1, put.terms.count > 1, Compare.values(right.negated, new).isEqual { return found(Mistake(.wrongSign, "Check the sign of \(put.inline).", weight: 3)) }
        if let slip = ExpressionDiagnosis(algebra: algebra, budget: budget).explain(put, new), slip.isExplained, slip.mistake.weight >= 3, slip.mistake.kind != .unlikeTerms, !slip.mistake.hint.contains(put.inline) || slip.mistake.kind != .arithmetic { return found(slip.mistake) }
        let used = point.filter { formula.depends(on: $0.key) }
        if used.isEmpty, let x = point.keys.sorted().first { return found(Mistake(.derivative, "There is no $\(x)$ left in this derivative, so it has the same value everywhere.", weight: 3)) }
        return found(Mistake(.substitution, "Put \(Judge.words(used)) into \(formula.inline) again" + (put.size(limit: 40) < 40 && put.steps > 1 ? ": \(put.inline)." : "."), weight: 2))
    }
}

extension Diagnosis {
    /// Rules for numbers and brackets that only fit a derivative by chance.
    func isFarFetched(for new: Expr) -> Bool {
        [.unlikeTerms, .functionIsNotFactor, .functionOfSum, .logOfSum, .rootOfSum, .addedExponents, .multipliedExponents].contains(mistake.kind) && new.terms.count == 1
    }
}

extension Expr {
    /// `x^{-2}` or `x^{\frac{1}{3}}` for something that could be a fraction or a root
    fileprivate var hasBarePower: Bool {
        contains { if case .power(let u, let n) = $0, !u.variables.isEmpty, let n = n.rational { return n.isNegative || !n.isInteger } else { return false } }
    }

    /// `2x` in `2\cos 2x` and in `e^{2x}`: the first inside that is more than the letter itself
    fileprivate func innerPart(_ x: String) -> Expr? {
        var result: Expr?
        visit { node in
            guard result == nil else { return }
            switch node {
            case .function(_, let u) where u != .variable(x) && u.depends(on: x), .power(_, let u) where u != .variable(x) && u.depends(on: x): result = u
            default: break
            }
        }
        return result
    }

    /// The terms once brackets around sums are opened and like terms added.
    var neatTerms: [Expr] { neat.terms }

    /// Made of sums, products and whole powers of letters only.
    var isPolynomialLike: Bool {
        switch self {
        case .number, .variable, .constant: return true
        case .sum(let all), .product(let all): return all.allSatisfy(\.isPolynomialLike)
        case .negative(let a): return a.isPolynomialLike
        case .quotient(let a, let b): return a.isPolynomialLike && b.rational != nil
        case .power(let a, let n): return a.isPolynomialLike && n.int.map { $0 >= 0 } == true
        default: return false
        }
    }
}
