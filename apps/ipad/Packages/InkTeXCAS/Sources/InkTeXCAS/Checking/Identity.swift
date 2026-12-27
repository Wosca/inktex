import Foundation

/// Whether one expression may stand for another, with an explanation if not.
struct Identity {
    enum Verdict: Equatable {
        case equal
        /// Fine for positive values only, or in one branch.
        case partly
        /// The digits do not settle it, or something is beyond the engine.
        case unknown
        /// An antiderivative without `+C`.
        case missingConstant
        case different(Diagnosis?)

        var isEqual: Bool { self == .equal }
    }

    let algebra: Algebra
    let budget: Budget

    /// `explains` is false if only the verdict matters; `isApproximate` stands for `\approx`.
    func compare(_ old: Expr, _ new: Expr, explains: Bool = true, isApproximate: Bool = false) -> Verdict {
        if old == new { return .equal }
        let verdict = judged(old, new, explains, isApproximate)
        guard verdict == .equal, isChance(old, new) else { return verdict }
        guard explains else { return .unknown }
        if old.hasLimit { return LimitDiagnosis(old, algebra, budget)?.byChance(new).map(Verdict.different) ?? .unknown }
        guard let a = old.insideIntegrals, let b = new.insideIntegrals, let found = ExpressionDiagnosis(algebra: algebra, budget: budget).explain(a.body, b.body), found.isExplained, found.mistake.weight >= 5 else { return .unknown }
        return .different(Diagnosis(mistake: found.mistake, correction: found.right.map { Expr.integral($0, by: a.x, from: a.from, to: a.to).latex }, right: result(old)))
    }

    private func judged(_ old: Expr, _ new: Expr, _ explains: Bool, _ isApproximate: Bool) -> Verdict {
        if case .list(.ratio, let a) = old, case .list(.ratio, let b) = new, a.count == b.count { return ratios(a, b, explains) }
        if old.contains(where: \.isMatrixNode) || new.contains(where: \.isMatrixNode) { return matrices(old, new, explains) }
        if explains, let found = movedOut(old, new) { return .different(found) }
        if old.hasIndefiniteIntegral || new.hasIndefiniteIntegral { return integrals(old, new, explains) }
        if old.hasOpenLimit || new.hasOpenLimit {
            guard let a = old.asLimit, let b = new.asLimit, a.x == b.x, a.to == b.to, a.side == b.side else { return .unknown }
            return Compare.values(a.body, b.body).isEqual ? .equal : .unknown
        }
        if old.isLimitOfName { return Compare.values(old, new).isEqual ? .equal : .unknown }
        if let verdict = diverging(old, new) ?? tooMuch(old, new) ?? endless(old, new) ?? endless(brackets: old, new) ?? undefined(old, new) ?? brackets(old, new, explains) { return verdict }
        if old.hasLongSum || new.hasLongSum {
            // Sums and integrals with parameters are slow by the numbers and often quick in exact form.
            if let a = algebra.form(old), let b = algebra.form(new), a == b { return .equal }
            // \int_{0}^{3}f(x)\,dx = \int_{0}^{1}f(x)\,dx+\int_{1}^{3}f(x)\,dx holds for any function, but \int_{-1}^{1}f(x)\,dx = 0 may be a fact about this one.
            if old.hasUnknownFunction || new.hasUnknownFunction {
                if !old.hasInfinity, !new.hasInfinity, Compare.values(old, new).isEqual { return .equal }
                guard explains, let found = areas(old, new) else { return .unknown }
                return .different(found)
            }
        }
        if explains, let found = rootsOfNegatives(old, new) { return .different(found) }
        // \lim_{b\to\infty}\int_{1}^{b}\frac{1}{x^{2}}\,dx
        if old.asLimit != nil, old.contains(where: \.hasBounds), !new.hasDecimals, case let verdict = limitVerdict(old, new), verdict != .unknown { return verdict }
        switch Compare.values(old, new, rough: algebra.rough, isApproximate: isApproximate) {
        case .equal, .equalAfterRounding:
            // |a+b| = |a|+|b| holds for some signs, but not as a rule.
            guard old.hasSizeOfSum || new.hasSizeOfSum, !old.hasDecimals, !Compare.holdForAllSigns(old, new) else { return .equal }
            return branch(old, new, explains)
        case .equalInPart:
            // x^{50}-1 and (x^{25}-1)^{2} look the same where x is large.
            if old.isRationalFunction, new.isRationalFunction, let a = algebra.form(old), let b = algebra.form(new), a != b { return .different(explains ? explain(old, new) : nil) }
            return branch(old, new, explains)
        // The exact value of a limit may still tell.
        case .tooCoarse: return old.asLimit != nil && explains ? limitVerdict(old, new) : .unknown
        case .unknown:
            // Beyond the numbers: the exact forms may still settle it.
            if let a = algebra.form(old), let b = algebra.form(new) {
                if a == b { return .equal }
                // \int_{0}^{\infty}e^{-x}\,dx = 2
                if old.hasLongSum, Compare.values(algebra.expr(a), algebra.expr(b)) == .different { return .different(explains ? explain(old, new) : nil) }
            }
            return old.usesCalculus && explains ? limitVerdict(old, new) : .unknown
        case .different:
            // One of the two values of \pm was chosen.
            if old.hasPlusMinus, !new.hasPlusMinus, [1, -1].contains(where: { Compare.values(old.withSign($0), new).isEqual }) { return .partly }
            if isForOneSign(old, new) { return .partly }
            // |x-5| = x-5
            if explains, old.hasSizeOfSum, case .different(let found) = branch(old, new, explains) { return .different(found) }
            if isLooselyWritten(old, new, isApproximate) { return .equal }
            if isIndicator(old, new) || hasWholePeriods(old, new) || hasRoundedFactor(old, new) { return .unknown }
            if Expr.addsDegreeSigns([old], [new]) { return judged(old.withDegreeSigns, new, explains, isApproximate) }
            if let found = missingDegreeSign(old, new, isApproximate) { return .different(found) }
            // \lim\frac{f(x)}{g(x)} = \lim\frac{f'(x)}{g'(x)}: other functions can have the same limit.
            if old.hasLimit, old.hasUnknownFunction || new.hasUnknownFunction {
                guard explains, let found = explain(old, new), found.mistake.weight >= 5 else { return .unknown }
                return .different(found)
            }
            guard explains else { return .different(nil) }
            if isApproximate, let found = Calculation(algebra: algebra, budget: budget).wrongDigits(old, new) { return .different(found) }
            // \sin(30^{\circ}+45^{\circ}) = \sin 30\cos 45-\cos 30\sin 45: there is more to say than that the signs are missing.
            return .different(explain(old, old.hasTrigonometry && old.hasDegrees && !new.hasDegrees ? new.withDegreeSigns : new, isApproximate: isApproximate))
        }
    }

    /// `\sqrt{-4}\cdot\sqrt{-9} = \sqrt{36}`: the rule for products of roots needs numbers that are not negative.
    private func rootsOfNegatives(_ old: Expr, _ new: Expr) -> Diagnosis? {
        func inside(_ e: Expr) -> Rational? { if case .root(let a, .number(2)) = e, let value = a.fractionValue, value.isNegative { return value } else { return nil } }
        guard old.variables.isEmpty, new.variables.isEmpty, !old.hasDecimals, old.contains(where: { inside($0) != nil }) else { return nil }
        var parts: [Expr] = []
        let wrong = old.map { node -> Expr in
            switch node {
            case .product(let all):
                let roots = all.filter { inside($0) != nil }
                guard roots.count == 2 else { return node }
                parts = parts.isEmpty ? roots : parts
                return .multiply(all.filter { inside($0) == nil } + [.sqrt(Expr(inside(roots[0])! * inside(roots[1])!))])
            case .power(let a, .number(2)):
                guard let value = inside(a) else { return node }
                parts = parts.isEmpty ? [a, a] : parts
                return Expr(value.magnitude)
            default: return node
            }
        }
        guard !parts.isEmpty, Compare.values(wrong, new).isEqual else { return nil }
        let open = old.map { node -> Expr in inside(node).map { .multiply([.i, .sqrt(Expr($0.magnitude))]) } ?? node }
        guard let form = algebra.form(open), case let right = algebra.expr(form), !Compare.values(right, new).isEqual else { return nil }
        let first = Expr.multiply([.sqrt(Expr(inside(parts[0])!.magnitude)), .i]), shown = algebra.form(first).map(algebra.expr) ?? first
        return Diagnosis(mistake: Mistake(.rootOfProduct, "$\\sqrt{a}\\cdot\\sqrt{b}=\\sqrt{ab}$ does not hold if both numbers are negative. Write \(parts[0].inline) as \(shown.inline) first, then use $i^{2}=-1$.", weight: 8), correction: right.latex, right: right)
    }

    /// `\sqrt{x^{2}-6x+9} = x-3` holds where `x-3` is positive.
    private func isForOneSign(_ old: Expr, _ new: Expr) -> Bool {
        guard old.contains(where: { if case .root(let a, let n) = $0 { return n.int.map { $0 % 2 == 0 } == true && !a.variables.isEmpty } else { return false } }), let f = algebra.form(old), let g = algebra.form(new) else { return false }
        let plain = algebra.expr(f)
        func open(_ sign: Int) -> Expr { plain.map { if case .function(.abs, let u) = $0 { return sign > 0 ? u : u.negated } else { return $0 } } }
        let positive = open(1)
        return positive != plain && (algebra.form(positive) == g || algebra.form(open(-1)) == g)
    }

    /// `A_{ij}^{2} = A_{ij}` and `X_{i}^{2} = X_{i}` where every entry is 0 or 1.
    private func isIndicator(_ old: Expr, _ new: Expr) -> Bool {
        guard case .power(let a, let n) = old, a == new, let name = new.name, let index = name.range(of: "_"), n.int.map({ $0 > 1 }) == true else { return false }
        return name[index.upperBound...].contains(where: \.isLetter)
    }

    /// `\frac{40700}{373}x\approx 109x`
    func hasRoundedFactor(_ old: Expr, _ new: Expr) -> Bool {
        guard !new.variables.isEmpty, !old.usesCalculus, let ratio = algebra.form(.quotient(old, new))?.constant, !ratio.isOne, let f = algebra.form(new), let whole = f.top.content.divided(by: f.bottom.content), whole.isInteger, whole.magnitude > 9 else { return false }
        let exact = whole * ratio
        return !exact.isInteger && (exact - whole).magnitude * 2 < .one
    }

    /// `\int_{0}^{T}\cos^{2}(\omega t)\,dt = \frac{T}{2}` holds for whole periods, and the page may not say that `T` is one.
    private func hasWholePeriods(_ old: Expr, _ new: Expr) -> Bool {
        guard old.contains(where: \.hasBounds), let value = result(old) else { return false }
        return isAtWholePeriods(value, new)
    }

    /// Whether `\frac{T}{2}+\frac{\sin 2\omega T}{4\omega}` is the new line once the sine at the end of a period is zero.
    func isAtWholePeriods(_ value: Expr, _ new: Expr) -> Bool {
        func waves(_ e: Expr) -> Set<Expr> {
            var found: Set<Expr> = []
            e.visit { if case .function(let name, let u) = $0, name == .sin || name == .cos { found.insert(u) } }
            return found
        }
        let left = waves(value).subtracting(waves(new)).filter { $0.variables.count > 1 }
        guard !left.isEmpty else { return false }
        return [Expr.one, .negative(.one)].contains { end in
            Compare.values(value.map { node in
                guard case .function(let name, let u) = node, left.contains(u) else { return node }
                return name == .sin ? .zero : end
            }, new).isEqual
        }
    }

    private func branch(_ old: Expr, _ new: Expr, _ explains: Bool) -> Verdict {
        let explainer = ExpressionDiagnosis(algebra: algebra, budget: budget)
        guard explains, let found = explainer.branch(old, new) ?? explainer.branch(new, old) else { return .partly }
        return .different(found)
    }

    func explain(_ old: Expr, _ new: Expr, isApproximate: Bool = false) -> Diagnosis? {
        if let found = termsApart(old, new) ?? sameBounds(old, new) { return found }
        if let found = BoundsDiagnosis(old, algebra: algebra, budget: budget)?.explain(new) ?? SeriesDiagnosis(old, algebra: algebra, budget: budget)?.explain(new) { return found }
        // e^{x} = \sum_{n=0}^{\infty}\frac{x^{n}}{n}
        if !old.hasLongSum, old.variables.count == 1, let x = old.variables.first, let (_, a, k, from, _) = new.series(to: .infinity), let found = SeriesDiagnosis.function(old, series: new, a, k, from, x, algebra) { return found }
        if let limit = LimitDiagnosis(old, algebra, budget) { return limit.explain(new) }
        let explainer = ExpressionDiagnosis(algebra: algebra, budget: budget, isApproximate: isApproximate)
        if let a = inDegrees(old), let b = inDegrees(new), var found = explainer.explain(a, b) {
            found.right = algebra.form(a).map { .degrees(algebra.expr($0.top.coefficients(in: algebra.atom(Printer.degreeSign))[1])) }
            return found
        }
        var found = explainer.explain(old, new)
        // \frac{d}{dx}x^{3} = 3x
        if found == nil || found?.mistake.kind == .notEqual, case .derivative(let a, let x, 1) = old { found = DerivativeDiagnosis(algebra: algebra, budget: budget).explain(a, x, new) }
        if found != nil, let right = bracketed(old, like: new) { (found!.right, found!.correction) = (right, right.latex) }
        if found != nil, found!.right == nil { found!.right = result(old) }
        return found
    }

    /// `\int_{0}^{\pi}\sin 2x\,dx = [-\cos 2x]_{0}^{\pi}` is wrong, although both are 0: what stands in the brackets counts.
    private func brackets(_ old: Expr, _ new: Expr, _ explains: Bool) -> Verdict? {
        guard new.usesCalculus, case .integral(_, let x, let p?, let q?)? = old.firstIntegral, old.contains(where: \.hasBounds) else { return nil }
        var isSame = false
        let inside = new.map { node -> Expr in
            guard case .evaluated(let f, x, p, q) = node else { return node }
            isSame = true
            return f
        }
        guard isSame, !inside.usesCalculus, case .different(let found) = integrals(old.unbounded, inside, true) else { return nil }
        // \int_{0}^{2\pi}(1+\cos x)\,dx = [x]_{0}^{2\pi} leaves out what is 0 anyway: only a slip in integrating counts if the values agree.
        let isSlip = found.map { [.integralFactor, .integralSign, .integralPowerRule, .differentiatedInstead].contains($0.mistake.kind) } ?? false
        if !isSlip {
            let isOff = Compare.values(old, new, rough: algebra.rough) == .different
            if !isOff || found?.isExplained != true, let slip = otherBracket(old, new) { return .different(slip) }
            if !isOff { return nil }
            // \int_{0}^{\pi}x\sin nx\,dx = [-\frac{x\cos nx}{n}]_{0}^{\pi} for whole numbers n
            if let n = old.waveNumber, [1, 2, 3].allSatisfy({ Compare.values(old.replacing(n, with: Expr($0)), new.replacing(n, with: Expr($0))).isEqual }) { return .equal }
        }
        return .different(found.map { found in
            let right = bracketed(old, like: new)
            return Diagnosis(mistake: found.mistake, correction: right?.latex, right: right, isExplained: found.isExplained)
        })
    }

    /// `\int_{0}^{1}2x\,dx = [x^{4}]_{0}^{1}`: the values agree by chance. `nil` if something was only left out, as in `[x]_{0}^{2\pi}` for `1+\cos x`.
    private func otherBracket(_ old: Expr, _ new: Expr) -> Diagnosis? {
        guard case .integral(let a, let x, _?, _?) = old, case .evaluated(let f, x, _?, _) = new, !a.usesCalculus, !a.hasUnknownFunction, !f.hasUnknownFunction, a.variables.isSuperset(of: f.variables), case let slope = f.differentiated(by: x), !slope.isUndefined, let form = algebra.form(a) else { return nil }
        let terms = algebra.expr(form).terms
        guard terms.count < 6 else { return nil }
        for choice in 1..<(1 << terms.count) where Compare.values(slope, .total(terms.indices.filter { choice >> $0 & 1 == 1 }.map { terms[$0] })) != .different { return nil }
        let right = bracketed(old, like: new), shown = algebra.form(slope).map(algebra.expr) ?? slope
        return Diagnosis(mistake: Mistake(.integral, "Differentiate what stands in the brackets to check: that gives \(shown.inline), not \(a.inline).", weight: 6), correction: right?.latex, right: right, isExplained: true)
    }

    /// `[\frac{x^{3}}{3}]_{0}^{2}` for `\int_{0}^{2}x^{2}\,dx`, if the new line has such brackets.
    private func bracketed(_ old: Expr, like new: Expr) -> Expr? {
        func isBracket(_ e: Expr) -> Bool { if case .evaluated(_, _, _?, _) = e { return true } else { return false } }
        guard new.contains(where: isBracket), !old.contains(where: isBracket), old.contains(where: \.hasBounds) else { return nil }
        let right = old.map { node -> Expr in
            guard case .integral(let a, let x, let from?, let to?) = node, let f = a.antiderivative(by: x, algebra) else { return node }
            return .evaluated(algebra.written(f, by: x), by: x, from: from, to: to)
        }
        return right.hasIntegral ? nil : right
    }

    /// `\int_{a}^{b}f(x)\,dx = \int_{b}^{a}f(x)\,dx` and the like, for a function that nobody knows.
    private func areas(_ old: Expr, _ new: Expr) -> Diagnosis? {
        guard case .integral(let a, let x, let from?, let to?) = old else { return nil }
        if new == .integral(a, by: x, from: to, to: from) {
            return Diagnosis(mistake: Mistake(.boundsSwapped, "Swapping the bounds changes the sign of an integral.", weight: 5), right: new.negated)
        }
        let halves = new.factors.compactMap { node -> Expr? in if case .integral(let b, x, from, to) = node { return b } else { return nil } }
        guard halves.count == 2, new.factors.count == 2, Expr.multiply(halves) == .multiply(a.factors) || algebra.form(halves[0] * halves[1]).map({ $0 == algebra.form(a) }) == true else { return nil }
        return Diagnosis(mistake: Mistake(.integral, "The integral of a product is not the product of the integrals.", weight: 6), isOpen: true)
    }

    /// `360^{\circ}-120^{\circ}` with the degree sign as a unit, so that it is worked out in degrees and not as a part of \pi. `nil` if it is no such angle.
    private func inDegrees(_ e: Expr) -> Expr? {
        guard e.contains(where: { if case .degrees = $0 { return true } else { return false } }) else { return nil }
        let plain = e.map { node -> Expr in if case .degrees(let a) = node { return .multiply([a, Printer.degreeSign]) } else { return node } }
        guard let f = algebra.form(plain), f.isPolynomial, f.bottom.constant != nil, !f.top.terms.isEmpty, case let unit = algebra.atom(Printer.degreeSign), f.top.terms.allSatisfy({ $0.key.power(of: unit) == 1 }) else { return nil }
        return plain
    }

    /// The expression with everything worked out.
    func result(_ e: Expr) -> Expr? {
        let open = e.map { node -> Expr in
            switch node {
            case .derivative(let a, let x, let order): return (0..<order).reduce(a) { result, _ in result.differentiated(by: x) }
            case .integral(let a, let x, let from, let to):
                guard let f = a.antiderivative(by: x, algebra) else { return node }
                guard let from, let to else { return f + .variable("C") }
                // \int_{0}^{1}\ln x\,dx: x\ln x has only a limit at 0.
                return algebra.form(node).map(algebra.expr) ?? f.replacing(x, with: to) - f.replacing(x, with: from)
            case .limit(let a, let x, let to, let side): return a.exactLimit(by: x, to: to, side: side, algebra) ?? node
            case .evaluated(let a, let x, let from, let to): return from.map { a.evaluated(x, at: to) - a.evaluated(x, at: $0) } ?? a.evaluated(x, at: to)
            default: return node
            }
        }
        guard !open.usesCalculus, !open.isUndefined else { return nil }
        if open.isInfinite { return open }
        guard let f = algebra.form(open) else { return open == e ? nil : open }
        let plain = algebra.expr(f)
        return plain == e || plain.size(limit: 60) >= 60 ? nil : plain
    }

    /// A limit that is infinite on both sides, or on one.
    private func limitVerdict(_ old: Expr, _ new: Expr) -> Verdict {
        if let found = fromSlip(old, new) { return .different(found) }
        guard let (a, x, to, side) = old.asLimit, new.variables.isEmpty, let explains = LimitDiagnosis(old, algebra, budget) else { return .unknown }
        let old = a.approach(by: x, to: to, side: side, algebra)
        var value = new
        if let (b, y, target, direction) = new.asLimit {
            switch b.approach(by: y, to: target, side: direction, algebra) {
            case .value(let found): value = found
            case .split, .swings: if case .value = old { return .different(explains.explain(new)) } else { return .unknown }
            case .unknown: return .unknown
            }
        } else if new.usesCalculus { return .unknown }
        switch old {
        case .value(let right):
            if algebra.isSameValue(right, value) { return .equal }
            return right.isInfinite || value.isInfinite || Compare.values(right, value) == .different ? .different(explains.explain(new)) : .unknown
        // \frac{1}{z} goes to the one infinity of the complex numbers.
        case .split, .swings: return value.isInfinite && ["z", "w", "s", "\\zeta"].contains(x) || new.hasPlusMinus || new.usesCalculus ? .unknown : .different(explains.explain(new))
        case .unknown: return .unknown
        }
    }

    /// `\lim_{h\to 0}\frac{\sqrt{h}}{h}` for `\lim_{h\to 0}\frac{\sqrt{x+h}-\sqrt{x}}{h}`: the new limit has no value that could be compared, but a well-known slip leads to it.
    private func fromSlip(_ old: Expr, _ new: Expr) -> Diagnosis? {
        guard let a = old.asLimit, let b = new.asLimit, a.x == b.x, a.to == b.to, a.side == b.side, b.body.contains(where: { if case .root = $0 { return true } else { return false } }), a.body.exactLimit(by: a.x, to: a.to, side: a.side, algebra) != nil, b.body.exactLimit(by: a.x, to: a.to, side: a.side, algebra) == nil,
              Compare.values(a.body, b.body) == .different, let slip = ExpressionDiagnosis(algebra: algebra, budget: budget).explain(a.body, b.body), slip.isExplained, slip.mistake.weight > 5 else { return nil }
        return LimitDiagnosis(old, algebra, budget)?.explain(new)
    }

    private func undefined(_ old: Expr, _ new: Expr) -> Verdict? {
        // Many books leave 0^{0} undefined, others take 1.
        if new == .noValue, case .power(.zero, .zero) = old { return .equal }
        func divides(_ e: Expr) -> Bool { e.variables.isEmpty && !e.usesCalculus && e.contains { if case .quotient(_, let b) = $0, b.variables.isEmpty, algebra.form(b)?.isZero == true { return true } else { return false } } }
        let isMarked = new == .noValue
        if old.variables.isEmpty, let pole = old.pole {
            guard !isMarked, new.variables.isEmpty, !new.isInfinite, new.pole == nil, WrittenNumber(new) != nil else { return isMarked || new.pole != nil ? .equal : .unknown }
            return .different(Diagnosis(mistake: Mistake(.divisionByZero, "\(pole.inline) is undefined: it would divide by $0$.", weight: 6)))
        }
        if divides(old) { return isMarked || divides(new) ? .equal : new.isInfinite ? .unknown : .different(Diagnosis(mistake: Mistake(.divisionByZero, "Dividing by $0$ is undefined.", weight: 6))) }
        if divides(new), !isMarked, !new.variables.isEmpty || Compare.values(old, .zero) != .unknown {
            return .different(Diagnosis(mistake: Mistake(.divisionByZero, "This divides by $0$, which is undefined. Look at the denominator again.", weight: 6)))
        }
        // \tan 90^{\circ}, \ln 0
        if isMarked, old.variables.isEmpty {
            guard !old.hasUnknownFunction else { return .unknown }
            var env = Env()
            guard old.lanes(&env).v[0].isFinite else { return .equal }
            let isTop = { if case .quotient(let a, _) = old { return algebra.form(a)?.isZero == true } else { return false } }()
            return .different(Diagnosis(mistake: Mistake(old.hasLongSum ? .series : .divisionByZero, isTop ? "The $0$ is on top here. Only dividing by $0$ is undefined." : "\(old.inline) has a value.", weight: 5), right: result(old), isOpen: result(old) == nil))
        }
        if case .function(let name, let u) = old, let f = algebra.form(u)?.constant, !f.isInteger || f.isZero || f.isNegative, name == .ln || name == .log, f.isZero || f.isNegative, new.variables.isEmpty, !new.isComplex, !new.isInfinite {
            return .different(Diagnosis(mistake: Mistake(.logCancel, "The logarithm is only defined for positive numbers, so \(old.inline) has no value.", weight: 6)))
        }
        return nil
    }
}

extension Expr {
    /// A definite integral or sum.
    var hasLongSum: Bool {
        contains {
            switch $0 {
            case .integral, .series: return true
            default: return false
            }
        }
    }

    /// A node that only makes sense for matrices.
    var isMatrixNode: Bool {
        switch self {
        case .matrix, .transpose, .determinant, .cross: return true
        default: return false
        }
    }
}

extension Expr {
    /// Letters and numbers with `+`, `-`, `\cdot`, fractions and whole powers only: such expressions are equal everywhere or nearly nowhere.
    var isRationalFunction: Bool {
        switch self {
        case .number, .variable: return true
        case .power(let a, let n): return n.int != nil && a.isRationalFunction
        case .sum, .product, .quotient, .negative: return children.allSatisfy(\.isRationalFunction)
        default: return false
        }
    }
}
