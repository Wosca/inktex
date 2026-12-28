import Foundation

/// Writes the right expression the way the student was going: expanded, factorised, as a completed square, in partial fractions,
/// with exponents instead of roots, or as a number with a point or a power of ten.
struct Shape {
    let algebra: Algebra
    let budget: Budget

    struct Result {
        var expr: Expr
        /// Whether the number was rounded.
        var isExact = true

        /// Behind a name or the line above.
        var relation: Relation { isExact ? .equal : .approximately }
    }

    /// The student's own line with the wrong part put right: `\frac{8}{12}+\frac{1}{12}` as `\frac{8}{12}+\frac{3}{12}`.
    func repaired(_ old: Expr, _ new: Expr) -> Result? {
        guard !new.hasMatrix, new.size(limit: 60) < 60, !old.isBeyondNumbers, !new.isBeyondNumbers else { return nil }
        if let opened = opened(old, new) ?? termByTerm(old, new) { return Result(expr: opened) }
        // \frac{(a+b)^{3}}{2} for whoever leaves the brackets as they are
        if let bracket = Bracket(old, new) { return repaired(bracket.short(old), bracket.short(new)).map { Result(expr: bracket.long($0.expr), isExact: $0.isExact) } }
        // -\sin(2\pi-x) for \sin(2\pi-x)
        if old.hasTrigonometry, new.terms.count == 1, case let turned = new.negated, turned != old, Compare.values(turned, old) == .equal { return Result(expr: turned) }
        if let near = nearby(old, new) { return Result(expr: near) }
        if let whole = cancelled(old, new) { return Result(expr: whole) }
        let part = Locator(algebra: algebra, budget: budget).part(old, new)
        // 80\cdot 0.15 for 80\cdot 15, where 15\% of 80 is meant
        if part.new != new, part.old.percentage != nil, let value = part.old.fractionValue, let places = value.decimalPlaces, places > 0 { return Result(expr: part.repair(.decimal(value, places: places))) }
        // 3\cdot\frac{2^{5}-1}{2-1} for 3\cdot\frac{2^{4}-1}{2-1}
        if part.new != new, case .power(let a, let n) = part.old, case .power(a, _) = part.new, a.rational != nil, n.rational != nil { return Result(expr: part.repair(part.old)) }
        if case .sum(let all) = part.old, case .sum(let others) = part.new, all.count == others.count {
            // \frac{2}{3}+\frac{1}{4} = \frac{2}{12}+\frac{1}{12}
            let terms = zip(all, others).compactMap { over($0, $1) ?? ($0 == $1 ? $0 : nil) }
            if terms.count == all.count { return Result(expr: part.repair(.sum(terms))) }
        }
        if let same = kept(part.old, part.new) ?? cancelled(part.old, part.new) ?? (part.old.isFractional ? over(part.old, part.new) : nil) { return Result(expr: part.repair(same)) }
        if let opened = opened(part.old, part.new) { return Result(expr: part.repair(opened)) }
        // (x^{2}+1)^{2} below, where the student has x^{2}+1
        func bases(_ e: Expr) -> [Expr] { e.factors.map { if case .power(let a, _) = $0 { return a } else { return $0 } } }
        if part.new != new, part.old.isProductOfSums, bases(part.new).allSatisfy(bases(part.old).contains), case let whole = part.repair(part.old), whole != old { return Result(expr: whole) }
        if part.new != new, let inner = repaired(part.old, part.new) ?? of(part.old, like: part.new, after: part.old), !inner.expr.isUndefined {
            // \frac{3}{x^{0}} = 3
            let whole = part.repair(inner.expr).map { node in if case .quotient(let a, let b) = node, b.isOne, node != inner.expr { return a } else { return node } }
            // \frac{x+2}{3}, not \frac{2(x+2)}{6}
            if case .quotient(let above, let below) = whole.unsigned.1, case .quotient(let top, _) = new.unsigned.1, let n = below.int, let c = above.factors[0].int, above.isProductOfSums, !top.isProductOfSums, let share = Rational(c, n), Rational(share.bottom) != Rational(n) { return nil }
            return whole == old || whole == new || whole.hasFractionBelow && !new.hasFractionBelow || whole.hasLooseFactors && !new.hasLooseFactors || whole.addends > new.addends && hasLikeTerms(whole) && !hasLikeTerms(new) ? nil : Result(expr: whole, isExact: inner.isExact)
        }
        guard new.terms.count > 1, let f = algebra.form(old), let e = oneTerm(f, new, from: old), e != old else { return nil }
        return Result(expr: e)
    }

    /// The opposite, with the sign inside the numerator where that is shorter: `\frac{1-\ln x}{x^{2}}` for `\frac{\ln x-1}{x^{2}}`
    private func turned(_ e: Expr) -> Expr {
        guard case .quotient(let a, let b) = e else { return e.negated }
        if a.unsigned.isNegative, a.terms.count == 1 { return .quotient(a.unsigned.1, b) }
        let terms = a.terms.map(\.negated), positive = terms.filter { !$0.unsigned.isNegative }
        return terms.count > 1 && !positive.isEmpty ? .quotient(.sum(positive + terms.filter(\.unsigned.isNegative)), b) : e.negated
    }

    /// `8-2x-2` for `6(x+1)`, where `8-2(x+1)` was taken from left to right.
    private func opened(_ old: Expr, _ new: Expr) -> Expr? {
        guard case .sum(let all) = old, case .product(let factors) = new.unsigned.1, factors.count == 2, factors[0].rational != nil, factors[1].isProductOfSums || factors[1].terms.count > 1, !old.variables.isEmpty, all.contains(where: { $0.rational != nil }), all.contains(where: { $0.unsigned.1.factors.last == factors[1] }) else { return nil }
        return .sum(old.openedTerms.flatMap { algebra.form($0).map { algebra.expr($0).terms } ?? [$0] })
    }

    /// `6x-2-4x-8` for `6x-1-4x-2`, where `2(3x-1)-4(x+2)` was multiplied out term by term.
    private func termByTerm(_ old: Expr, _ new: Expr) -> Expr? {
        guard new.terms.count > 2, old.terms.contains(where: { $0.unsigned.1.factors.contains { $0.terms.count > 1 } }), !old.hasFraction else { return nil }
        let opened = old.openedTerms, written = new.terms
        guard opened.count == written.count else { return nil }
        var terms: [Expr] = []
        for (a, b) in zip(opened, written) {
            guard let p = algebra.form(a), let q = algebra.form(b), p.isPolynomial, q.isPolynomial, p.top.terms.count == 1, p.top.terms.keys.first == q.top.terms.keys.first else { return nil }
            terms.append(p == q ? b : algebra.expr(p))
        }
        return terms == written ? nil : .sum(terms)
    }

    /// The student's own line with one sign or one function changed, where angles or factors are about: `\frac{2\sin x\cos x}{2\cos^{2}x}` for `\frac{2\sin x\cos x}{2\sin^{2}x}`.
    private func nearby(_ old: Expr, _ new: Expr) -> Expr? {
        let isFactored = new.isProductOfSums
        guard old.hasTrigonometry || old.hasLogarithm || isFactored, !old.usesCalculus, !new.usesCalculus, old.variables == new.variables, new.size(limit: 30) < 30, let target = ExpressionDiagnosis.Fingerprint(old, names: old.variables, integers: Compare.integerNames([old])) else { return nil }
        // \frac{\cos^{2}x}{\cos x}
        func cancels(_ e: Expr) -> Bool {
            guard case .quotient(_, let b) = e.unsigned.1, let below = algebra.form(b), let f = algebra.form(e) else { return false }
            return f.bottom != below.top
        }
        let partner: [MathFunction: MathFunction] = [.sin: .cos, .cos: .sin, .tan: .cot, .cot: .tan]
        var result: Expr?
        func walk(_ e: Expr, _ rebuild: (Expr) -> Expr) {
            func check(_ changed: Expr) {
                let whole = rebuild(changed)
                if result == nil, whole != old, budget.check(), target.matches(whole), Compare.values(whole, old) == .equal, !cancels(whole) || cancels(new) { result = whole }
            }
            guard result == nil else { return }
            if case .function(let name, let u) = e, let other = partner[name] { check(.function(other, u)) }
            if case .sum(let all) = e { for i in all.indices.reversed() where all[i].rational == nil || isFactored { check(.sum(all.indices.map { $0 == i ? all[$0].negated : all[$0] })) } }
            let children = e.children
            for i in children.indices where !children[i].children.isEmpty {
                walk(children[i]) { changed in
                    var all = children
                    all[i] = changed
                    return rebuild(e.with(all))
                }
            }
        }
        walk(new) { $0 }
        // (n-3)^{2} for (n-3)(n-3)
        if let found = result, isFactored, case .product(let all) = found.unsigned.1, let i = all.indices.dropLast().first(where: { all[$0].terms.count > 1 && all[$0] == all[$0 + 1] }) {
            let whole = Expr.times(all[..<i] + [.power(all[i], .two)] + all[(i + 2)...])
            result = found.unsigned.isNegative ? .negative(whole) : whole
        }
        return result
    }

    /// `x+2+1`, where the student has added up already.
    func hasLikeTerms(_ e: Expr) -> Bool {
        e.contains { node in
            guard case .sum(let all) = node else { return false }
            let forms = all.compactMap { term -> Monomial? in
                guard let f = algebra.form(term), f.isPolynomial, f.top.terms.count == 1 else { return nil }
                return f.top.terms.first?.key
            }
            return Set(forms).count < forms.count
        }
    }

    /// Over the denominator that goes with it, if the student's is another one: `\frac{20}{24}+\frac{9}{24} = \frac{29}{48}` as `\frac{29}{24}`, and `4\cdot\frac{3}{8} = \frac{3}{32}` as `\frac{12}{8}`.
    private func kept(_ old: Expr, _ new: Expr) -> Expr? {
        guard case .quotient(let top, let bottom) = new.unsigned.1, old.size(limit: 40) < 30 else { return nil }
        let parts = old.terms.map { ($0.unsigned.isNegative, $0.unsigned.1.inOneFraction) }, natural = parts[0].1.bottom
        guard !natural.isOne, !natural.unsigned.isNegative, parts.allSatisfy({ $0.1.bottom == natural }), let below = algebra.form(natural), let written = algebra.form(bottom), below != written else { return nil }
        guard let above = algebra.form(.add(parts.map { $0.0 ? $0.1.top.negated : $0.1.top })), let value = try? algebra.divide(above, below), !value.isPolynomial || !value.top.content.isInteger else { return nil }
        let size = algebra.expr(above).unsigned, isCalculation = old.variables.isEmpty && old.steps > 1
        guard algebra.form(top) == algebra.form(size.1) || isCalculation && (try? algebra.divide(written, below))?.constant?.isInteger == true else { return nil }
        let whole = Expr.quotient(size.1, natural.isProductOfSums ? natural : algebra.expr(below))
        return whole == old.unsigned.1 || whole == new.unsigned.1 ? nil : size.isNegative ? .negative(whole) : whole
    }

    /// `\frac{(x-1)(x+1)}{(x+1)^{2}} = \frac{x-1}{(x+1)^{2}}`: the numerator is right, and the factor is still below.
    private func cancelled(_ old: Expr, _ new: Expr) -> Expr? {
        guard case .quotient(let a, let b) = old, case .quotient(let c, _) = new, let p = algebra.form(a), let q = algebra.form(b), let r = algebra.form(c), [p, q, r].allSatisfy(\.isPolynomial), p.top.terms.count > 1, let factor = p.top.divided(by: r.top), factor.constant == nil, factor.content.isInteger, let below = q.top.divided(by: factor), below.content.isInteger, !below.leading.value.isNegative else { return nil }
        // (x-1)^{4} without x-1 is (x-1)^{3}.
        for (i, part) in b.factors.enumerated() {
            guard case .power(let u, let n) = part, let n = n.int, n > 1, algebra.form(u)?.top == factor else { continue }
            return .quotient(c, .times(b.factors.enumerated().map { $0.offset == i ? .raise(u, Expr(n - 1)) : $0.element }))
        }
        return below.constant?.isOne == true ? c : .quotient(c, algebra.expr(below))
    }

    /// The value over the denominator that the student has: `\frac{2}{x}` as `\frac{2x}{x^{2}}`.
    private func over(_ old: Expr, _ new: Expr) -> Expr? {
        guard case .quotient(_, let bottom) = new.unsigned.1, let a = algebra.form(old), let b = algebra.form(bottom), a.constant.map({ !$0.isInteger }) ?? true, !a.isPolynomial || a.top.content.isInteger == false, b.isPolynomial, b.top.divided(by: a.bottom).map({ $0.content.isInteger }) == true || a.isPolynomial else { return nil }
        guard let top = try? algebra.multiply(a, b), top.isPolynomial, top.top.content.isInteger, !top.isZero, isReadable(top.top, over: b.top, after: old) else { return nil }
        let above = algebra.expr(top), whole = Expr.quotient(above.unsigned.1, bottom)
        guard whole != old, whole != new, whole != old.unsigned.1 else { return nil }
        return above.terms.count == 1 && above.unsigned.isNegative ? .negative(whole) : .quotient(above, bottom)
    }

    /// `\frac{2x}{x^{2}}` is a way to write `\frac{2}{x}` where fractions get a common denominator, but `\frac{x^{2}y}{x^{3}}` is no result of a division,
    /// and neither is `\frac{18}{3b}` for `\frac{2}{\frac{b}{3}}`.
    private func isReadable(_ top: Poly, over bottom: Poly, after old: Expr?) -> Bool {
        let isReduced = top.content.divided(by: bottom.content)?.bottom == bottom.content.magnitude.top
        if case .quotient(_, .quotient)? = old?.unsigned.1, !isReduced { return false }
        // \frac{1}{\sqrt{2}} is \frac{\sqrt{2}}{2}, not \frac{2\sqrt{2}}{4}.
        if let old, old.terms.count == 1, old.variables.isEmpty, !isReduced { return false }
        // \frac{x+2}{x} is what is left of \frac{x^{2}-4}{x^{2}-2x}, not \frac{2x+4}{2x}.
        if let old, !isReduced, case .quotient(_, let below) = old.unsigned.1, let given = algebra.form(below), given.isPolynomial, bottom.divided(by: given.top) == nil { return false }
        if Poly.gcd(top, bottom).constant != nil { return true }
        guard let old, !old.contains(where: { if case .power(_, let n) = $0 { return n.rational?.isNegative == true } else { return false } }) else { return false }
        if case .quotient(_, .quotient) = old.unsigned.1 { return false }
        // Whoever cancels in \frac{x^{3}}{x^{5}} is not after \frac{x^{6}}{x^{8}}.
        if case .quotient(let a, let b) = old.unsigned.1, let above = algebra.form(a), let below = algebra.form(b), above.isPolynomial, below.isPolynomial, Poly.gcd(above.top, below.top).constant == nil { return false }
        return old.terms.allSatisfy { term in algebra.form(term.unsigned.1.inOneFraction.bottom).map { bottom.divided(by: $0.top) != nil } ?? false }
    }

    /// `x^{2}-3x+2x-5` as `x^{2}-3x+2x-6`: one term of a sum is wrong.
    private func oneTerm(_ f: Fraction, _ new: Expr, from old: Expr? = nil) -> Expr? {
        guard f.isPolynomial, let g = algebra.form(new), g.isPolynomial, case let gap = f.top - g.top else { return nil }
        var terms = new.terms, places: [(at: Int, value: Rational)] = []
        // -2y^{2}+8xy for -2y^{2}+8x
        if gap.terms.count == 2 {
            let products = old?.openedTerms.compactMap { algebra.form($0) } ?? []
            for (key, value) in gap.terms.sorted(by: { algebra.expr(Poly($0.key, .one)).latex < algebra.expr(Poly($1.key, .one)).latex }) where g.top.terms[key] == nil || products.contains(Fraction(Poly(key, value))) {
                let wrong = gap - Poly(key, value), found = terms.indices.filter { algebra.form(terms[$0]) == Fraction(wrong.scaled(by: -1)) }
                guard found.count == 1 else { continue }
                terms[found[0]] = algebra.expr(Poly(key, value))
                return .sum(terms)
            }
            return nil
        }
        guard gap.terms.count == 1, let (monomial, value) = gap.terms.first else { return nil }
        for (i, term) in terms.enumerated() {
            if let t = algebra.form(term), t.isPolynomial, t.top.terms.count == 1, let c = t.top.terms[monomial] { places.append((i, c)) }
        }
        // 3x+6-2x-8 for 3(x+2)-2(x-4): only 8 is one of the products.
        if places.count > 1, let old {
            let products = old.openedTerms.flatMap(\.dividedTerms).compactMap { algebra.form($0)?.top.terms[monomial] }
            places = places.filter { products.contains($0.value + value) }
        }
        // a^{2}+b^{2}+c^{2}+2ab+2bc: one of the products is missing.
        if places.isEmpty, terms.count > 3, new.variables.count > 1, f.top.terms.count == terms.count + 1 { return .sum(terms + [algebra.expr(gap)]) }
        guard places.count == 1, let place = places.first, !(place.value + value).isZero else { return nil }
        terms[place.at] = algebra.expr(Poly(monomial, place.value + value))
        return .sum(terms)
    }

    /// `nil` where nothing better than the line above, or nothing short enough, can be shown.
    func of(_ right: Expr, like new: Expr, after old: Expr? = nil) -> Result? {
        // |3-4i| = 5
        let right = right.settled.map { node in
            guard case .function(.abs, let z) = node, let (x, y) = algebra.complexParts(z) else { return node }
            return .sqrt(x * x + y * y)
        }
        guard !right.countsWithInfinity else { return nil }
        // The result of a rule may be multiplied out, where the line above is not.
        let start = old.flatMap { Bracket($0, new, isKept: false) == nil || Bracket(right, new, isKept: false) != nil || Compare.values($0, right) != .equal ? nil : $0 } ?? right
        if let bracket = Bracket(start, new, isKept: false), let inner = of(bracket.short(start), like: bracket.short(new), after: old.map(bracket.short)) { return Result(expr: bracket.long(inner.expr), isExact: inner.isExact) }
        if right.contains(where: \.isFactorial), let short = algebra.form(right.withSharedFactorials(algebra)).map(algebra.expr), !short.contains(where: \.isFactorial), short != new { return Result(expr: short) }
        if let (base, n) = PowerDiagnosis(algebra: algebra).joined(right) {
            if new.contains(where: { if case .power(_, let n) = $0 { return n.rational?.isInteger == false } else { return false } }) { return Result(expr: .power(base, Expr(n))) }
            return Result(expr: n.isInteger ? .raise(base, Expr(n)) : .root(.raise(base, Expr(Rational(n.top))), index: Expr(Rational(n.bottom))))
        }
        if new.variables.isEmpty, let value = right.sameValue { return Result(expr: algebra.number(value)) }
        guard !right.isUndefined, !right.isInfinite, !right.hasMatrix, let f = algebra.form(right) else { return right.isUndefined || !right.isShort ? nil : Result(expr: right) }
        // \left(n+2\right)\left(n+1\right) as it was written out
        if right != old, right.isProductOfSums, old?.contains(where: { if case .function(.factorial, _) = $0 { return true } else { return false } }) == true { return Result(expr: right) }
        // (3-x)(3+x) for (9-x)(9+x)
        if right != old, right.isProductOfSums, new.isProductOfSums, right.factors.count == new.factors.count, right.factors.allSatisfy({ factor in algebra.form(factor).map { algebra.expr($0).size(limit: 40) >= factor.size(limit: 40) } == true }) { return Result(expr: right) }
        if !new.variables.isEmpty, new.terms.count == 1, case let turned = turned(new), turned != old, Compare.values(turned, right) == .equal { return Result(expr: turned) }
        // \frac{3(x+1)-2(x-1)}{6} for 3(x+1)-2(x-1)
        if right.isFractional, !new.isFractional, !new.variables.isEmpty, new.terms.count > 1, let g = algebra.form(new), let ratio = (try? algebra.divide(g, f))?.constant, ratio.isInteger, ratio > .one { return Result(expr: .quotient(new, Expr(ratio))) }
        // 3^{2x+2} for 3^{2x+1}
        if case .power(let base, _) = new, base.rational != nil, let whole = onOneBase(f, like: new), whole != old { return Result(expr: whole) }
        if let scaled = scaled(f, new), scaled.isShort, scaled != old { return Result(expr: scaled) }
        if !right.variables.isEmpty, right.hasLogarithm, !right.usesCalculus, let e = logarithms(right, like: new), e.isShort, e != old, e != new { return Result(expr: e) }
        if f.atoms.allSatisfy(algebra.isConstant) { return number(right, f, like: new, after: old) }
        var choices = [shaped(f, like: new, after: old)]
        choices.append({ algebra.expr(f) })
        if new.isProductOfSums { choices.append({ algebra.factored(f) }) }
        // 1+2\sin x\cos x for (\sin x+\cos x)^{2}, and \sin x for \frac{1-\cos^{2}x}{\sin x}
        if right.hasTrigonometry, let short = withoutCosineSquared(right), short.size(limit: 40) < algebra.expr(f).size(limit: 40) { choices.insert({ short }, at: 0) }
        // \sin x for \tan x\cos x
        if right.hasTrigonometry { choices.append({ algebra.form(right.inSinesAndCosines).map(algebra.expr).flatMap { $0.size(limit: 40) < right.size(limit: 40) ? $0 : nil } }) }
        for choice in choices {
            // \frac{2\sqrt{x}}{x} is no better than \frac{2}{\sqrt{x}} above.
            if let old, case .quotient(_, let below) = old.unsigned.1, below.contains(where: { if case .root = $0 { return true } else { return false } }), choice() == old { return nil }
            guard let e = choice(), e.isShort, e != new, old.map({ $0.hasSameParts(as: e) || isTurned($0, e) }) != true else { continue }
            // \sin a\cos b+\cos a\sin b and \frac{\tan a+\tan b}{1-\tan a\tan b} as the rule has it
            if right != old, right != new, right.hasTrigonometry, !right.usesCalculus, e.hasSameParts(as: right) || right.unsigned.1.isOneFraction && e.isOneFraction && right.size(limit: 60) <= e.size(limit: 60) { return Result(expr: right) }
            // \frac{\ln 20}{\ln 5} is better than \frac{2\ln 2+\ln 5}{\ln 5}.
            if right != old, right != new, right.hasLogarithm, right.size(limit: 40) < e.size(limit: 40), !right.usesCalculus { return Result(expr: right) }
            // \sqrt[3]{\frac{3}{4}}\sqrt[3]{\frac{V}{\pi}} without a rational denominator
            if right != old, right != new, new.isDrawnRoot, right.size(limit: 40) < e.size(limit: 40), !right.usesCalculus { return Result(expr: right) }
            return Result(expr: e)
        }
        // 2^{x+1} for 2\cdot 2^{x}
        if let old, right != old, right != new, right.isShort, right.size(limit: 60) <= old.size(limit: 60), !old.hasSameParts(as: right) { return Result(expr: right) }
        return nil
    }

    /// `-\frac{\sin x}{\cos x-1}` is no way on from `\frac{\sin x}{1-\cos x}`.
    private func isTurned(_ a: Expr, _ b: Expr) -> Bool {
        guard case .quotient(_, let p) = a.unsigned.1, case .quotient(_, let q) = b.unsigned.1, a.unsigned.isNegative != b.unsigned.isNegative else { return false }
        return algebra.form(p.negated) == algebra.form(q)
    }

    /// With `1-\sin^{2}x` for every `\cos^{2}x`, multiplied out. Above and below on their own: `\frac{\sin^{2}x}{\cos^{2}x}` for `\frac{1-\cos^{2}x}{\cos^{2}x}`.
    private func withoutCosineSquared(_ e: Expr) -> Expr? {
        guard let f = algebra.form(e) else { return nil }
        if case .quotient(let a, let b) = algebra.expr(f), !a.children.isEmpty, !b.children.isEmpty, e != b {
            let parts = [a, b].map { part in withoutCosineSquared(part).flatMap { $0.size(limit: 40) < part.size(limit: 40) ? $0 : nil } }
            if parts[0] != nil || parts[1] != nil { return algebra.form(.quotient(parts[0] ?? a, parts[1] ?? b)).map(algebra.expr) }
        }
        let open = algebra.expr(f).map { node -> Expr in
            guard case .power(.function(.cos, let u), 2) = node else { return node }
            return .one - .power(.function(.sin, u), .two)
        }
        return algebra.form(open).map(algebra.expr)
    }

    /// `\ln\frac{x^{2}}{y}` for whoever puts logarithms together, else `2\ln x-\ln y`.
    private func logarithms(_ right: Expr, like new: Expr) -> Expr? {
        if LogarithmDiagnosis.parts(new.unsigned.1) != nil {
            guard LogarithmDiagnosis.parts(right.unsigned.1) == nil, let (u, base) = LogarithmDiagnosis(algebra: algebra).joined(right), let f = algebra.form(u) else { return nil }
            return LogarithmDiagnosis.log(algebra.withRootBelow(f) ?? algebra.expr(f), base)
        }
        let spread = right.withLogarithmsSpread
        guard spread.terms.allSatisfy({ $0.hasLogarithm || $0.variables.isEmpty }) else { return nil }
        if hasLikeTerms(spread) { return algebra.form(spread).map(algebra.expr) }
        return .add(spread.terms.map { term in algebra.form(term)?.constant.map(algebra.number) ?? term })
    }

    // MARK: Numbers

    private func number(_ right: Expr, _ f: Fraction, like new: Expr, after old: Expr?) -> Result? {
        if let value = f.constant, !value.isZero {
            if new.contains(where: \.isMixedNumber) { return Result(expr: value.mixed) }
            // 0.05 = \frac{5}{10}
            if case .quotient(_, let below) = new.unsigned.1, below == 10 || below.int.map({ [100, 1000, 10000].contains($0) }) == true, case .decimal(_, let places)? = old?.unsigned.1, let unit = Rational(10).raised(to: places) {
                let size = Expr.quotient(Expr((value * unit).magnitude), Expr(unit))
                return Result(expr: value.isNegative ? .negative(size) : size)
            }
            // \frac{2}{5} = \frac{8}{10}: with the student's denominator
            if case .quotient(let top, let below) = new.unsigned.1, top.rational != nil, old?.isFractional ?? !new.isReducedFraction, let d = below.rational, d.isInteger, !value.isInteger, value.bottom != d.top, (value * d).isInteger {
                let size = Expr.quotient(Expr((value * d).magnitude), below), e = value.isNegative ? Expr.negative(size) : size
                if e != old { return Result(expr: e) }
            }
            if !new.isStandardForm, let e = powers(value, like: new, after: old) { return Result(expr: e) }
        }
        // \log_{2}10 = 5: 1+\log_{2}5 is no help.
        if new.rational != nil, f.constant == nil, right.hasLogarithm, let plain = algebra.shown(right)?.expr, plain.hasLogarithm, plain.size(limit: 40) >= (old ?? right).size(limit: 40), let value = Style.rounded(right.number(), digits: 3, isStandardForm: false) { return Result(expr: value, isExact: false) }
        guard let shown = algebra.shown(right, like: new), shown.expr.isShort || shown.expr.rational != nil, shown.expr != old, old?.terms.count ?? 1 < 2 || old?.hasSameParts(as: shown.expr) != true else { return nil }
        // \log_{5}100, not 2+2\log_{5}2
        if case .log(let base, let v) = right, right != old, shown.isExact, shown.expr.terms.count > 1 {
            return Result(expr: new.contains { if case .quotient(_, let q) = $0 { return q.hasLogarithm } else { return false } } ? .quotient(.function(.ln, v), .function(.ln, base)) : right)
        }
        return Result(expr: shown.expr, isExact: shown.isExact)
    }

    /// `3\cdot 3^{4} = 3^{5}` and `60 = 2^{2}\cdot 3\cdot 5`, if the student writes powers or prime factors.
    private func powers(_ value: Rational, like new: Expr, after old: Expr?) -> Expr? {
        let factors = new.unsigned.1.factors, hasPower = factors.contains { if case .power(let a, let n) = $0 { return a.rational != nil && n.int != nil } else { return false } }
        guard value.isInteger || hasPower, !value.isNegative, hasPower || factors.count > 1 else { return nil }
        // Back from a plain number: with another factor, or all prime factors.
        if case .number? = old, factors.allSatisfy({ $0.int != nil || $0.isWholePower }), let same = withOtherFactor(value, factors) { return same }
        if case .number? = old, factors.allSatisfy({ $0.int != nil || $0.isWholePower }), let primes = try? Algebra.primes(value), primes.allSatisfy({ $0.count > 0 }) {
            return .times(primes.flatMap { prime, count in hasPower && count > 1 ? [Expr.power(Expr(prime), Expr(count))] : Array(repeating: Expr(prime), count: count) })
        }
        guard hasPower else { return nil }
        var bases: [Rational] = []
        func collect(_ e: Expr) {
            if case .power(let a, let n) = e, let a = a.rational, a.isInteger, a > .one, n.int != nil, !bases.contains(a) { bases.append(a) }
            e.children.forEach(collect)
        }
        old.map(collect)
        // 5^{2}-3^{2} is 16; the 2 in 2^{2} is not from the exercise.
        if old?.terms.count ?? 1 == 1 { collect(new) }
        for base in bases {
            // 2^{2000} is too large for a logarithm by the numbers.
            let size = value.double.isFinite && value.double != 0 ? log2(value.double) : Double(value.top.bitWidth - value.bottom.bitWidth)
            let n = Int(clamped: (size / log2(base.double)).rounded())
            if abs(n) > 1, abs(n) < 4000, base.raised(to: n) == value { return .power(Expr(base), Expr(n)) }
        }
        return nil
    }

    /// `4\cdot 25` for `100 = 4\cdot 24`, and `2^{3}\cdot 3^{2}` for `72 = 2^{3}\cdot 3^{3}`.
    private func withOtherFactor(_ value: Rational, _ factors: [Expr]) -> Expr? {
        guard factors.count > 1 else { return nil }
        func isPrime(_ e: Expr) -> Bool { e.int.map { n in n > 1 && n < 10_000 && !(2..<n).prefix { $0 * $0 <= n }.contains { n % $0 == 0 } } ?? true }
        let isInPrimes = factors.allSatisfy(isPrime) && (factors.count > 2 || factors.contains(where: \.isWholePower))
        for i in factors.indices.reversed() {
            var all = factors
            all.remove(at: i)
            guard let rest = Expr.product(all).fractionValue, let other = value.divided(by: rest), other.isInteger, other > .one else { continue }
            var right: Expr? = Expr(other)
            if case .power(let a, _) = factors[i] {
                right = (1...30).first { n in a.rational?.raised(to: n) == other }.map { $0 == 1 ? a : .power(a, Expr($0)) }
            } else if isInPrimes, !isPrime(Expr(other)) { right = nil }
            guard let right, right != factors[i] else { continue }
            all.insert(right, at: i)
            return .product(all)
        }
        return nil
    }

    // MARK: With letters

    private func shaped(_ f: Fraction, like new: Expr, after old: Expr?) -> () -> Expr? {
        {
            let size = new.unsigned.1
            if old?.terms.contains(where: \.isProductOfSums) != true, let square = completedSquare(f, like: new) { return square }
            if new.terms.count > 1 {
                if let repaired = repaired(f, new) { return repaired }
                if !f.isPolynomial, let parts = partialFractions(f, like: new) { return parts }
            }
            if algebra.style.hasFractionalPowers || algebra.style.hasNegativePowers || !f.isPolynomial && new.terms.count > 1, let spread = algebra.spread(f), spread != old { return spread }
            if let taken = takenOut(f, size, isNegative: new.unsigned.isNegative) { return taken }
            if size.isProductOfSums, let product = algebra.factored(f) { return product }
            if case .quotient(let a, let b) = size { return quotient(f, a, b, after: old) }
            if let joined = joined(f, like: size) { return joined }
            let plain = algebra.expr(f)
            if let short = algebra.withRootBelow(f), short.size(limit: 120) <= plain.size(limit: 120) + 2 { return short }
            // Whoever expands wants to see the terms.
            if new.terms.count == 1, old?.terms.count == 1, let product = algebra.factored(f), product.size(limit: 120) * 5 < plain.size(limit: 120) * 4 { return product }
            return plain
        }
    }

    /// The student's own line, if only the number in front is wrong: `8(\cos 90^{\circ}+i\sin 90^{\circ})`.
    private func scaled(_ right: Fraction, _ new: Expr) -> Expr? {
        let size = new.unsigned.1
        // 3(2x+3) for 2x+3
        if new.terms.count > 1, !new.variables.isEmpty, right.isPolynomial, !new.hasDecimals, let f = algebra.form(new), let ratio = (try? algebra.divide(right, f))?.constant, ratio.isInteger, ratio.magnitude > .one, ratio.magnitude < 100 {
            return ratio.isNegative ? .negative(.product([Expr(-ratio), new])) : .product([Expr(ratio), new])
        }
        guard size.terms.count == 1, size.rational == nil, !size.isDegrees, !size.isStandardForm, !size.hasDecimals, let f = algebra.form(size), f.constant == nil, let ratio = (try? algebra.divide(right, f))?.constant, !ratio.isZero else { return nil }
        // \frac{x}{4} and \frac{\pi}{4} keep their number below.
        if case .quotient = size { return nil }
        let number = size.factors[0].rational ?? .one, value = number * ratio, rest = size.factors.dropFirst(size.factors[0].rational == nil ? 0 : 1)
        guard rest.allSatisfy({ $0.rational == nil }), rest.contains(where: { $0.terms.count > 1 || !$0.children.isEmpty }), value.isInteger || !number.isInteger else { return nil }
        let result = Expr.times((value.magnitude.isOne ? [] : [algebra.number(value.magnitude)]) + rest)
        return value.isNegative ? .negative(result) : result
    }

    /// `-(x^{2}-4x+3)` and `3x(x+2)`: the bracket that belongs to the student's factor.
    private func takenOut(_ f: Fraction, _ new: Expr, isNegative: Bool) -> Expr? {
        let factors = new.factors, sums = factors.filter { $0.terms.count > 1 }
        guard sums.count == 1, !factors.contains(where: { $0.unsigned.1.isWholePower || $0.isProductOfSums && $0.terms.count == 1 }), isNegative || factors.count > 1 else { return nil }
        let size = Expr.times(factors.filter { $0.terms.count == 1 }), front = isNegative ? size.negated : size
        // 3x(2x+3) for 3(2x+3): the bracket is right. But 3x(2x+3) for 3x(2x^{2}+3x) as well.
        if !size.isOne, let own = algebra.form(sums[0]), let g = try? algebra.divide(f, own), g.isPolynomial, g.top.terms.count == 1, g.top.leading.key.degree >= algebra.form(size)?.top.leading.key.degree ?? 0, g.top.content.isInteger, case let (isMinus, outside) = algebra.expr(g).unsigned, !outside.isOne {
            return isMinus ? .negative(.product(outside.factors + sums)) : .product(outside.factors + sums)
        }
        guard let g = algebra.form(front), let inner = try? algebra.divide(f, g), inner.isPolynomial, inner.top.terms.count > 1, inner.top.content.isInteger, inner.top.content.isOne || factors.count > 1 else { return nil }
        let bracket = algebra.expr(inner)
        return size.isOne ? .negative(bracket) : isNegative ? .negative(.product(size.factors + [bracket])) : .product(size.factors + [bracket])
    }

    /// `\frac{5x-1}{(x+1)(x-1)}` with factors where the student has them.
    private func quotient(_ f: Fraction, _ top: Expr, _ bottom: Expr, after old: Expr?) -> Expr? {
        func part(_ e: Expr, like shape: Expr) -> Expr { shape.isProductOfSums ? algebra.form(e).flatMap(algebra.factored) ?? e : e }
        // \frac{-x-8}{6} over the student's denominator
        // \frac{n(n+1)}{2} rather than \frac{n}{2}(n+1), whatever stands above
        // x for \frac{4x}{4}, but \frac{4x}{2} for \frac{x}{2}+\frac{3x}{2}
        let isWhole = f.isPolynomial && f.top.content.isInteger && f.top.terms.count == 1 && old?.terms.count == 1 && old?.unsigned.1.inOneFraction.bottom != bottom
        if !isWhole, old?.isFractional != false || f.isPolynomial && f.top.content.bottom == bottom.int.map({ BigInt($0) }), let below = algebra.form(bottom), below.isPolynomial, below.top.divided(by: f.bottom)?.constant != nil, let above = try? algebra.multiply(f, below), above.isPolynomial, above.top.content.isInteger, !above.isZero, isReadable(above.top, over: below.top, after: old) {
            // \frac{x+1}{x-1} rather than \frac{-x-1}{1-x}
            if above.top.terms.count > 1, above.top.terms.values.allSatisfy(\.isNegative), below.top.leading.value.isNegative { return .quotient(part(algebra.expr(-above), like: top), algebra.expr(-below)) }
            let plain = algebra.expr(above), upper = oneTerm(above, top) ?? part(plain, like: top)
            let result = upper.unsigned.isNegative && upper.terms.count == 1 ? Expr.negative(.quotient(upper.unsigned.1, bottom)) : .quotient(upper, bottom)
            if result != old { return result }
        }
        // \frac{2x^{2}+2x}{15} rather than \frac{2x^{2}}{15}+\frac{2x}{15}
        if f.isPolynomial, f.top.terms.count > 1, case let unit = Rational(f.top.content.bottom), !unit.isOne, let above = try? algebra.multiply(f, Fraction(unit)) { return .quotient(part(algebra.expr(above), like: top), Expr(unit)) }
        // (x^{2}+1)^{2} below, as in the line above
        func below(_ b: Expr) -> Expr {
            guard case .quotient(_, let given)? = old?.unsigned.1, given.isProductOfSums else { return part(b, like: bottom) }
            return algebra.form(given) == algebra.form(b) ? given : part(b, like: given)
        }
        switch algebra.withRootBelow(f) ?? algebra.expr(f) {
        case .quotient(let a, let b): return .quotient(part(a, like: top), below(b))
        case .negative(.quotient(let a, let b)): return .negative(.quotient(part(a, like: top), below(b)))
        case let plain: return top.isProductOfSums ? algebra.factored(f) ?? plain : plain
        }
    }

    /// `2(x-2)^{2}-5` for whoever completes the square.
    private func completedSquare(_ f: Fraction, like new: Expr) -> Expr? {
        guard f.isPolynomial, let square = new.squareTerm, let x = square.base.variables.sorted().first(where: { algebra.form(square.base)?.top.degree(in: algebra.atom(.variable($0))) == 1 && f.top.degree(in: algebra.atom(.variable($0))) == 2 }) else { return nil }
        guard new.terms.allSatisfy({ $0 == square.term || !$0.depends(on: x) }) else { return nil }
        let c = f.top.coefficients(in: algebra.atom(.variable(x))).map { Fraction($0) }
        // (2x-3)^{2} and not 4(x-\frac{3}{2})^{2}
        if new.terms.count == 1, c[2].constant?.magnitude.isOne != true, let square = algebra.factored(f), square.factors.allSatisfy({ $0.terms.count == 1 }), square.squareTerm != nil { return square }
        guard let shift = try? algebra.divide(c[1], algebra.multiply(c[2], Fraction(2))), let rest = try? algebra.subtract(c[0], algebra.multiply(c[2], algebra.multiply(shift, shift))) else { return nil }
        let inside = Expr.add([.variable(x), algebra.expr(shift)]), power = Expr.power(inside, .two)
        guard inside.terms.count > 1 else { return nil }
        let isMinus = c[2] == Fraction(-1), front = algebra.expr(c[2])
        return .add([c[2] == .one ? power : isMinus ? .negative(power) : front.unsigned.isNegative ? .negative(.times(front.unsigned.1.factors + [power])) : .times(front.factors + [power]), algebra.expr(rest)])
    }

    /// The student's own line with one sign changed, where it is a sum of products: `x^{2}(x-3)-4(x-3)`.
    private func repaired(_ f: Fraction, _ new: Expr) -> Expr? {
        guard new.terms.contains(where: \.isProductOfSums), new.size(limit: 60) < 60 else { return nil }
        var result: Expr?, tries = 0
        func walk(_ e: Expr, _ rebuild: (Expr) -> Expr, _ depth: Int) {
            guard result == nil, depth < 6 else { return }
            if case .sum(let all) = e {
                for i in all.indices where result == nil && tries < 16 && budget.check() {
                    tries += 1
                    var some = all
                    some[i] = all[i].negated
                    let other = rebuild(.sum(some))
                    if algebra.form(other) == f { result = other }
                }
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
        walk(new, { $0 }, 0)
        return result
    }

    /// `\frac{2}{x-1}+\frac{3}{x+2}` or `x+2+\frac{3}{x+1}` over the student's denominators.
    private func partialFractions(_ f: Fraction, like new: Expr) -> Expr? {
        guard f.atoms.count == 1, let atom = f.atoms.first, case .variable = algebra.atoms[atom] else { return nil }
        func numbers(_ p: Poly) -> [Rational] { p.coefficients(in: atom).map { $0.constant ?? .zero } }
        var below: [(written: Expr, poly: Poly)] = []
        for term in new.terms {
            guard case .quotient(_, let b) = term.unsigned.1, b.variables.count == 1 else { continue }
            guard let p = algebra.form(b), p.isPolynomial, !below.contains(where: { $0.poly == p.top }) else { return nil }
            below.append((b, p.top))
        }
        guard !below.isEmpty, let whole = try? below.reduce(Poly.one, { try Poly.times($0, $1.poly) }), let scale = whole.divided(by: f.bottom), let top = try? Poly.times(f.top, scale) else { return nil }
        let (quotient, rest) = Self.divide(numbers(top), numbers(whole))
        func written(_ c: [Rational]) -> Expr {
            var p = Poly()
            for (n, value) in c.enumerated() { p.add(Monomial(atom: atom, power: n), value) }
            return algebra.expr(p)
        }
        var terms = quotient.contains { !$0.isZero } ? [written(quotient)] : []
        for part in below {
            var value: Expr
            if below.count == 1 { value = written(rest) } else {
                let line = numbers(part.poly)
                guard line.count == 2, let other = whole.divided(by: part.poly) else { return nil }
                let root = (-line[0]).divided(by: line[1])!
                guard let c = Self.value(rest, at: root).divided(by: Self.value(numbers(other), at: root)) else { return nil }
                value = algebra.number(c)
            }
            guard !value.isZero else { continue }
            // \frac{1}{2(x-1)} rather than a fraction in a fraction
            let (isNegative, size) = value.unsigned
            if case .quotient(let p, let q) = size { value = .quotient(p, .multiply([q, part.written])) } else { value = .quotient(size, part.written) }
            terms.append(isNegative && size.terms.count == 1 ? .negative(value) : value)
        }
        return .add(terms)
    }

    private static func value(_ c: [Rational], at x: Rational) -> Rational { c.reversed().reduce(.zero) { $0 * x + $1 } }

    /// Long division of polynomials by their coefficients, the constant first.
    private static func divide(_ a: [Rational], _ b: [Rational]) -> (quotient: [Rational], rest: [Rational]) {
        var rest = a, quotient = [Rational](repeating: .zero, count: max(1, a.count - b.count + 1))
        guard let lead = b.last, !lead.isZero else { return (quotient, rest) }
        while rest.count >= b.count {
            let c = rest.last!.divided(by: lead)!, at = rest.count - b.count
            quotient[at] = c
            for i in b.indices { rest[at + i] = rest[at + i] - c * b[i] }
            rest.removeLast()
        }
        return (quotient, rest.isEmpty ? [.zero] : rest)
    }

    /// `a^{m}\cdot a^{n}` as `a^{m+n}` and `2\cdot 2^{x}` as `2^{x+1}`.
    private func onOneBase(_ f: Fraction, like new: Expr) -> Expr? {
        guard case .power(let first, let written) = new, !written.variables.isEmpty, first.children.isEmpty, f.top.terms.count == 1, f.bottom.terms.count == 1, let (above, c) = f.top.terms.first, let (below, d) = f.bottom.terms.first else { return nil }
        // 3^{x+3} for 9^{x+3} and 1^{x}
        let bases = Set((above.powers + below.powers).compactMap { one -> Expr? in if case .power(let b, _) = algebra.atoms[one.atom], b.int != nil { return b } else { return nil } })
        let base = first.int != nil && bases.count == 1 && !bases.contains(first) ? bases.first! : first
        var exponent: [Expr] = []
        for (m, sign) in [(above, 1), (below, -1)] {
            for (atom, power) in m.powers {
                if algebra.atoms[atom] == base { exponent.append(Expr(power * sign)) } else if case .power(base, let n) = algebra.atoms[atom] { exponent.append(.multiply([Expr(power * sign), n])) } else { return nil }
            }
        }
        let value = (c.divided(by: d) ?? .one).double
        if value != 1 {
            guard let b = base.int, b > 1, value > 0, case let k = (log(value) / log(Double(b))).rounded(), abs(k) < 60, pow(Double(b), k) == value else { return nil }
            exponent.append(Expr(Int(k)))
        }
        guard let sum = algebra.form(.add(exponent)), sum.constant == nil else { return nil }
        return .power(base, algebra.expr(sum))
    }

    /// `2^{x}\cdot 3^{x}` as `6^{x}`, if the student has one base.
    private func joined(_ f: Fraction, like new: Expr) -> Expr? {
        if let whole = onOneBase(f, like: new) { return whole }
        let plain = algebra.expr(f)
        if case .power = plain { return nil }
        // 10\cdot 10^{x} as 10^{x+1}
        if case .power(let base, let n) = new, !n.variables.isEmpty, case .product(let all) = plain, all.count == 2, let c = all[0].rational, case .power(base, let m) = all[1], let b = base.rational, b.isInteger,
           let k = (1...12).first(where: { b.raised(to: $0) == c }), let sum = algebra.form(m + Expr(k)) { return .power(base, algebra.expr(sum)) }
        guard case .power(let base, let n) = new, let base = base.int, base > 1, !n.variables.isEmpty, f.isPolynomial, f.top.terms.count == 1, let (m, c) = f.top.terms.first, c.isOne, m.powers.count > 1 else { return nil }
        var value = 1, exponent: Expr?
        for (atom, power) in m.powers {
            guard case .power(let b, let n) = algebra.atoms[atom], let b = b.int, power > 0, power < 8, exponent == nil || exponent == n else { return nil }
            exponent = n
            for _ in 0..<power { value *= b }
            guard value < 1_000_000 else { return nil }
        }
        return exponent.map { .power(Expr(value), $0) }
    }
}

extension Expr {
    /// A fraction or a sum with fractions, where a common denominator may be the next step.
    /// The same terms and factors in another order.
    fileprivate func hasSameParts(as other: Expr) -> Bool {
        func sorted(_ e: Expr) -> Expr {
            e.map { node in
                switch node {
                case .sum(let all): return .sum(all.sorted { $0.latex < $1.latex })
                case .product(let all): return .product(all.sorted { $0.latex < $1.latex })
                default: return node
                }
            }
        }
        return self == other || sorted(self) == sorted(other)
    }

    /// `\frac{\sin x}{\cos x}` for `\tan x`, and so on.
    fileprivate var inSinesAndCosines: Expr {
        map { node in
            guard case .function(let name, let u) = node else { return node }
            let (sine, cosine) = (Expr.function(.sin, u), Expr.function(.cos, u))
            switch name {
            case .tan: return .quotient(sine, cosine)
            case .cot: return .quotient(cosine, sine)
            case .sec: return .quotient(.one, cosine)
            case .csc: return .quotient(.one, sine)
            default: return node
            }
        }
    }

    /// `\frac{12}{2}` and `\frac{8}{2}` for `\frac{12+8}{2}`
    fileprivate var dividedTerms: [Expr] { if case .quotient(let a, let b) = self { return a.terms.map { .quotient($0, b) } } else { return [self] } }

    var isOneFraction: Bool { if case .quotient = self { return true } else { return false } }

    /// `\frac{3}{\frac{1}{x^{2}}}`
    fileprivate var hasFractionBelow: Bool { contains { if case .quotient(_, let b) = $0 { return b.isFractional } else { return false } } }

    /// `\frac{3}{4}`, but not `\frac{6}{8}`
    fileprivate var isReducedFraction: Bool {
        guard case .quotient(let a, let b) = unsigned.1, let p = a.int, let q = b.int else { return false }
        return Residues.gcd(p, q) == 1
    }

    var isFractional: Bool { terms.contains { if case .quotient = $0.unsigned.1 { return true } else { return $0.factors.contains { if case .quotient = $0 { return true } else { return false } } } } }

    /// `6x\cdot x` or `2\cdot 3x`, where a product was not put together.
    /// How many terms all the sums in it have.
    fileprivate var addends: Int { children.reduce(terms.count > 1 ? terms.count : 0) { $0 + $1.addends } }

    /// `3x\sqrt{2x}`: one root, with what came out of it in front.
    var isDrawnRoot: Bool {
        let factors = unsigned.1.factors
        return factors.count > 1 && factors.filter { if case .root = $0 { return true } else { return false } }.count == 1
    }

    var hasLooseFactors: Bool {
        contains { node in
            guard case .product(let all) = node else { return false }
            let bases = all.flatMap(\.factors).map { factor -> Expr in
                if factor.rational != nil { return .one }
                if case .power(let a, _) = factor { return a } else { return factor }
            }
            return Set(bases).count < bases.count
        }
    }
}

// MARK: - Writing

extension Algebra {
    /// `3` and `-4` of `3-4i`, if there are no letters and `i` occurs.
    func complexParts(_ z: Expr) -> (Expr, Expr)? {
        guard z.isComplex, z.variables.isEmpty, let f = form(z), f.isPolynomial else { return nil }
        let parts = f.top.coefficients(in: atom(.i))
        return parts.count == 2 ? (expr(parts[0]), expr(parts[1])) : nil
    }

    /// A result as the student would write it, and whether that is exact. Next to decimals a long number is rounded.
    func shown(_ e: Expr, like new: Expr? = nil) -> (expr: Expr, isExact: Bool)? {
        if e.variables.isEmpty, e.isBeyondNumbers || new?.isBeyondNumbers == true { return PrimePowers(e)?.expr(like: new).map { ($0, true) } }
        let f = form(e), isPercent = new?.unsigned.1.percentage != nil && !e.isAmount
        // 5\cdot 2^{3} = 10^{3} is no power of ten but a wrong rule.
        let isWanted = new?.unsigned.1.isPowerOfTen != true || style.hasPowersOfTen || f?.constant.map { value in value.top.description.drop { $0 == "-" }.allSatisfy { $0 == "0" || $0 == "1" } } == true
        let isStandard = new?.isStandardForm == true && isWanted, digits = max(3, new?.significantDigits ?? 0)
        let isAngle = new?.contains { if case .degrees = $0 { return true } else { return false } } ?? false
        if isAngle, !style.hasDegrees, let angle = form(.quotient(.multiply([e, 180]), .constant(.pi)))?.constant { return (.degrees(number(angle)), true) }
        // 1.2\cdot\frac{180^{\circ}}{\pi} is 1.2 in radians.
        if let value = f?.constant, !isAngle || value.isZero {
            if isPercent, let places = (value * 100).decimalPlaces, places <= max(2, new?.decimalPlaces ?? 0) { return (.percent(places == 0 ? .number(value * 100) : .decimal(value * 100, places: places)), true) }
            if isStandard, let short = Style.standardForm(value.magnitude, largestPlaces: max(3, digits)) { return (value.isNegative ? .negative(short) : short, true) }
            // 2.4\cdot 10^{0}
            if isStandard, case let size = value.magnitude, size >= 1, size < 10, let places = size.decimalPlaces, places > 0, places <= max(3, digits) { return (value.isNegative ? .negative(.decimal(size, places: places)) : .decimal(size, places: places), true) }
            // 99999\cdot 99999 = 9999800002: all digits count.
            if value.isInteger, !isStandard, value.magnitude.top.description.count <= max(e.wholeDigits, new?.wholeDigits ?? 0) + 1 { return (Expr(value), true) }
            let plain = number(value)
            let isShort = !plain.hasLongNumber && plain.isStandardForm
            let isLong = plain.hasLongNumber || !value.isInteger && value.bottom > 9999 && !plain.hasDecimals && !isShort || (style.hasDecimals || style.hasPowersOfTen) && !value.isInteger && !isShort && (!plain.hasDecimals && !isStandard && (new?.rational == nil || new?.hasDecimals == true || value.bottom > 99) || plain.decimalPlaces > max(4, (new?.decimalPlaces ?? 0) + 2))
            if !isLong, !isPercent, !(isStandard && !value.isInteger) { return (plain, true) }
        } else if e.isComplex, new?.hasDecimals != true, let plain = complexValue(e) {
            return (plain, true)
        } else if let f, !isPercent, !isStandard, new?.hasDecimals != true, new.map({ isNearly(e, $0) }) != true {
            let plain = rootOverPi(f) ?? joined(expr(f))
            if plain.isShort { return (plain, true) }
        }
        var env = Env()
        let value = e.lanes(&env).v[0]
        guard value.isFinite, e.variables.isEmpty else { return nil }
        // \frac{\pi}{3} = 60^{\circ}
        if isAngle, case let angle = value * 180 / .pi, abs(angle - angle.rounded()) < 1e-9, abs(angle) < 1e6 { return (.degrees(Expr(Int(clamped: angle.rounded()))), true) }
        // 1.000002 and not 1.00
        if !isPercent, !isAngle, !isStandard, let exact = f?.constant, !exact.isInteger, exact.magnitude > 1, let places = exact.decimalPlaces, places < 9, abs(value) < pow(10, Double(digits - 1)),
           abs(value - value.rounded()) < 0.5 * pow(10, (log10(abs(value))).rounded(.down) + 1 - Double(digits)) { return (.decimal(exact, places: places), true) }
        guard let rounded = Style.rounded(isPercent ? value * 100 : isAngle ? value * 180 / .pi : value, digits: digits, isStandardForm: isStandard) else { return nil }
        return (isPercent ? .percent(rounded) : isAngle ? .degrees(rounded) : rounded, false)
    }

    /// `\sqrt{5000} = 72`: someone who writes a whole number close to a root wants to know the root as a number.
    private func isNearly(_ e: Expr, _ new: Expr) -> Bool {
        guard let n = new.unsigned.1.int, n > 2 else { return false }
        var env = Env()
        return abs(abs(e.lanes(&env).v[0]) - Double(n)) < 0.1 * Double(n)
    }

    /// Every term over a denominator of one term, with exponents where the student has them: `x^{\frac{5}{6}}`, `e^{2x}+2+e^{-2x}`.
    func spread(_ f: Fraction) -> Expr? {
        guard f.bottom.terms.count == 1, f.top.terms.count <= 10, let (below, divisor) = f.bottom.terms.first else { return nil }
        let isE = f.atoms.contains { if case .power(.constant(.e), _) = atoms[$0] { return true } else { return atoms[$0] == .e } }
        guard style.hasFractionalPowers || !below.isOne else { return nil }
        var terms: [Expr] = []
        for term in expr(f.top).terms {
            guard let g = form(term), let (above, c) = g.top.terms.first, g.top.terms.count == 1, let value = c.divided(by: divisor) else { return nil }
            var powers: [(base: Expr, exponent: Rational)] = [], natural: [Expr] = [], rest: [Expr] = []
            func note(_ m: Monomial, _ sign: Int) {
                for (atom, power) in m.powers {
                    let count = Rational(power * sign)
                    func add(_ base: Expr, _ exponent: Rational) {
                        // \sqrt[3]{x^{2}} = x^{\frac{2}{3}}
                        if case .power(let inner, let n) = base, let n = n.rational { return add(inner, n * exponent) }
                        if let i = powers.firstIndex(where: { $0.base == base }) { powers[i].exponent = powers[i].exponent + exponent } else { powers.append((base, exponent)) }
                    }
                    switch atoms[atom] {
                    case .root(let a, let index) where index.int != nil: add(a, count * index.rational!.inverse!)
                    case .constant(.e): natural.append(Expr(count))
                    case .power(.constant(.e), let n): natural.append(.multiply([Expr(count), n]))
                    case .power(let a, let n) where n.rational != nil: add(a, count * n.rational!)
                    case .power(let a, let n) where sign < 0: rest.append(.power(a, form(.multiply([Expr(count), n])).map(expr) ?? .multiply([Expr(count), n])))
                    default: add(atoms[atom], count)
                    }
                }
            }
            let (used, joined) = joined(above.powers + below.powers.map { ($0.atom, -$0.power) })
            note(used.reduce(above) { $0.without($1) }, 1)
            note(used.reduce(below) { $0.without($1) }, -1)
            rest += joined
            let size = value.magnitude
            var top: [Expr] = [], bottom: [Expr] = []
            for (base, exponent) in powers.sorted(by: { Self.rank($0.base) < Self.rank($1.base) }) where !exponent.isZero {
                if exponent.isNegative, !style.hasNegativePowers { bottom.append(.raise(base, Expr(-exponent))) } else { top.append(.raise(base, Expr(exponent))) }
            }
            if !natural.isEmpty, let sum = form(.add(natural)), !sum.isZero { rest.append(.raise(.e, expr(sum))) }
            top += rest
            var result: Expr
            if bottom.isEmpty {
                result = size.isOne && !top.isEmpty ? .times(top) : .times([number(size)] + top)
            } else {
                let front = size.top.isOne && !top.isEmpty ? [] : [Expr(Rational(size.top))]
                result = .quotient(.times(front + top), .times((size.bottom.isOne ? [] : [Expr(Rational(size.bottom))]) + bottom))
            }
            if value.isNegative { result = .negative(result) }
            terms.append(result)
        }
        return isE || !terms.isEmpty ? .total(terms) : nil
    }

    private static func rank(_ e: Expr) -> String {
        switch e {
        case .number: return "0"
        case .constant: return "1"
        case .variable(let name): return "2" + name
        default: return "3" + e.latex
        }
    }
}

extension Expr {
    /// Short enough to be read at one glance.
    var isShort: Bool { terms.count <= 10 && size(limit: 80) < 80 && !hasLongNumber }

    fileprivate var isWholePower: Bool { if case .power(let a, let n) = self { return a.int != nil && n.int != nil } else { return false } }

    /// The term `a(x+b)^{2}` of a sum, if there is exactly one.
    var squareTerm: (term: Expr, base: Expr)? {
        let found = terms.compactMap { term -> (term: Expr, base: Expr)? in
            for factor in term.unsigned.1.factors { if case .power(let base, let n) = factor, n.int == 2, base.terms.count > 1 { return (term, base) } }
            return nil
        }
        return found.count == 1 ? found[0] : nil
    }

    /// Digits of the longest whole number: 5 for `99999\cdot 7`.
    fileprivate var wholeDigits: Int {
        if case .number(let value) = self, value.isInteger { return value.magnitude.top.description.count }
        return children.map(\.wholeDigits).max() ?? 0
    }

    /// Digits of the longest decimal: 3 for `0.0125`.
    var significantDigits: Int {
        if unitFactor != nil { return 0 }
        if case .decimal(let value, let places) = self, let scale = Rational(10).raised(to: places) { return (value * scale).top.magnitude.description.count }
        return children.map(\.significantDigits).max() ?? 0
    }
}
