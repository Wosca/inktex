import Foundation

/// Slips in a single term of a side that was written down again.
extension EquationDiagnosis {
    private struct Part {
        let value: Fraction
        /// The `5` and the `2x` of `5(2x-3)`, and the same term with something else in the place of `2x`.
        var origin: (front: Expr, inside: Expr, with: (Expr) -> Expr)?
    }

    /// Multiplied out one level, but not put together. `nil` if there is more to it than numbers and powers.
    private func parts(_ e: Expr, isOpened: Bool) -> [Part]? {
        var result: [Part] = []
        for (i, term) in e.terms.enumerated() where !term.isZero {
            let (isNegative, size) = term.unsigned, factors = size.factors
            if isOpened, factors.count > 1 || isNegative && size.terms.count > 1, let k = factors.firstIndex(where: { $0.terms.count > 1 }), factors.filter({ $0.terms.count > 1 }).count == 1 {
                let rest = Expr.times(factors.enumerated().filter { $0.offset != k }.map(\.element)), front = isNegative ? Expr.negative(rest) : rest
                for (j, u) in factors[k].terms.enumerated() {
                    guard let value = form(.multiply([front, u])), value.isPolynomial else { return nil }
                    func with(_ v: Expr) -> Expr {
                        let bracket = Expr.sum(factors[k].terms.enumerated().map { $0.offset == j ? v : $0.element }), whole = Expr.times(factors.enumerated().map { $0.offset == k ? bracket : $0.element })
                        return .total(e.terms.enumerated().map { $0.offset == i ? isNegative ? .negative(whole) : whole : $0.element })
                    }
                    result.append(Part(value: value, origin: (front, u, with)))
                }
            } else {
                guard let value = form(term), value.isPolynomial else { return nil }
                result.append(Part(value: value))
            }
        }
        return result
    }

    /// As many terms as were written: `3x-3-2x-4` rather than `x-7`.
    func opened(_ e: Expr, like new: Expr) -> Expr? {
        guard new.terms.count > 2, let all = parts(e, isOpened: true), all.count == new.terms.count, form(new).map({ $0.top.terms.count < all.count }) == true else { return nil }
        return .sum(all.map { algebra.expr($0.value) })
    }

    /// `x^{2}+4x-5 = 0` for `-x^{2}+4x+5 = 0`: multiplied by `-1`, or by `-2`, but some signs stayed.
    func turnedSigns(_ search: Search) {
        guard let new = search.open, search.right.isZero, new.exprs[1].isZero, let f = form(search.left), let g = form(new.exprs[0]), f.isPolynomial, g.isPolynomial, f.top.terms.count > 1, f.top.terms.count == g.top.terms.count, let c = g.top.leading.value.divided(by: f.top.leading.value), !c.isOne,
              g.top.terms.allSatisfy({ f.top.terms[$0.key].map { $0 * c }?.magnitude == $0.value.magnitude }) else { return }
        let slips = new.exprs[0].terms.filter { form($0).map { t in t.top.terms.count == 1 && f.top.terms[t.top.leading.key].map { $0 * c } == -t.top.leading.value } ?? false }.map(\.unsigned.1.inline)
        guard let last = slips.last else { return }
        let names = (slips.count > 1 ? slips.dropLast().joined(separator: ", ") + " and " : "") + last, factor = algebra.number(c).inline
        let hint = c.isNegative ? "Multiplying by \(factor) turns every sign around, also that of \(names)." : "Multiplying by \(factor) does not change any sign, so check the sign of \(names)."
        search.note(Mistake(.wrongSign, hint, weight: 6), 3, Chain(algebra.neat(algebra.expr(Fraction(f.top.scaled(by: c)))), new.relations[0], .zero))
    }

    /// `d-b` rather than `-b+d`
    static func plusFirst(_ terms: [Expr]) -> Expr { .total(terms.filter { !$0.unsigned.isNegative } + terms.filter(\.unsigned.isNegative)) }

    /// `ax-cx = b-d` for `ax+b = cx+d`: a whole side has the wrong sign.
    func turnedSide(_ search: Search) {
        guard let new = search.open?.exprs, search.relation == .equal, !new[0].isZero, !new[1].isZero, let old = form(search.left - search.right), let sum = form(.sum(new)), sum == old || sum == -old else { return }
        let left = search.left.variables, right = search.right.variables, unknowns = left.isDisjoint(with: right) ? left.union(right) : left.intersection(right)
        // The side without the unknown is the one that was subtracted the wrong way round.
        guard let i = new.firstIndex(where: { unknowns.isDisjoint(with: $0.variables) && $0.terms.count > 1 }), !unknowns.isDisjoint(with: new[1 - i].variables) else { return }
        let side = new[i], turned = side.terms.map(\.negated)
        let correct = Self.plusFirst(turned)
        let isOrder = side.terms.count == 2 && side.terms.filter(\.unsigned.isNegative).count == 1
        let hint = isOrder ? "Mind the order: it is \(correct.inline), not \(side.inline)." : "Every sign in \(side.inline) is turned around. It is \(correct.inline)."
        search.note(Mistake(.wrongSign, hint, weight: 6), 3, i == 0 ? Chain(correct, .equal, new[1]) : Chain(new[0], .equal, correct))
    }

    /// `2\sin^{2}x+\sin x-1 = 0` for `2\cos^{2}x+\sin x = 1`: an identity was used, and the line is right with one other sign.
    func oneSign(_ search: Search) {
        guard search.score < 9, let new = search.open, search.left.hasTrigonometry || search.right.hasTrigonometry, new.exprs[0].hasTrigonometry || new.exprs[1].hasTrigonometry, new.exprs.map(\.terms.count).reduce(0, +) > 2 else { return }
        var found: [(Expr, Chain)] = []
        for k in [0, 1] {
            let terms = new.exprs[k].terms
            for i in terms.indices where !terms[i].isZero && budget.check() {
                let side = Expr.total(terms.indices.map { $0 == i ? terms[$0].negated : terms[$0] }), sides = k == 0 ? (side, new.exprs[1]) : (new.exprs[0], side)
                if Self.ratio(search.left, search.right, sides.0, sides.1) != nil { found.append((terms[i].unsigned.1, Chain(sides.0, new.relations[0], sides.1))) }
            }
        }
        guard found.count == 1 else { return }
        search.note(Mistake(.wrongSign, "Check the sign of \(found[0].0.inline).", weight: 5), 3, found[0].1)
        if let kind = search.best?.mistake.kind, [.wrongSign, .trigIdentity].contains(kind) { search.put(found[0].1) }
    }

    /// `3(3x-1)-2(x+2) = 1` for `\frac{3x-1}{4}-\frac{x+2}{6} = \frac{1}{3}`, `2A = 2(a+c)h` for `A = \frac{1}{2}(a+c)h`: 12 times one side and 3 times the other.
    func unevenFactors(_ search: Search) {
        let (l, r) = (search.left, search.right), isFormula = l.variables.union(r.variables).count > 1, places = max(l.decimalPlaces, r.decimalPlaces)
        // A fraction on each side is cross multiplied.
        guard search.relation == .equal, let new = search.open?.sides.compactMap({ $0 }), new.count == 2, l.terms.count + r.terms.count > 2 || isFormula && l.hasFraction != r.hasFraction, let m = places > 0 ? Rational(10).raised(to: places) : commonDenominator(l.terms + r.terms).flatMap(form)?.constant, m > .one,
              let p = factor(from: l, to: new[0].expr), let q = factor(from: r, to: new[1].expr), p != q, p >= .one, q >= .one, p.isInteger, q.isInteger, p == m || q == m, isFormula || min(p, q) > .one else { return }
        let isLeft = p == m, n = Expr(m), (old, written) = isLeft ? (r, new[1].expr) : (l, new[0].expr), whole = Side(times(m, old))
        // 3x+2x is not a multiple of \frac{x}{2}-\frac{x}{3} term by term.
        guard !old.hasFraction || old.terms.count == 1 else { return }
        let correct = Chain(isLeft ? [new[0], whole] : [whole, new[1]], [.equal])
        let hint = min(p, q).isOne ? "Only one side was multiplied by \(n.inline). Multiply both sides." : "The \(isLeft ? "left" : "right") side was multiplied by \(n.inline), and \(n.inline) times \(old.inline) is \(whole.expr.inline), not \(written.inline)."
        search.note(Mistake(.oneSided, hint, weight: 7), 3, correct)
    }

    /// `(a+c)h` for 2 times `\frac{1}{2}(a+c)h`
    private func times(_ n: Rational, _ e: Expr) -> Expr {
        if e.terms.count > 1 { return tidy(.multiply([Expr(n), e])) }
        if case .quotient(let above, let below) = e { return below.rational?.inverse.map { times(n * $0, above) } ?? tidy(.multiply([Expr(n), e])) }
        let rest = e.factors.filter { $0.rational == nil }, number = e.factors.compactMap(\.rational).reduce(n, *)
        return rest.isEmpty ? Expr(number) : .multiply((number.isOne ? [] : [Expr(number)]) + rest)
    }

    /// One term that is not what it should be. `source` has the terms of the line above that can have been copied wrong, and `isInPlace` says that nothing moved.
    func oneTerm(_ old: Expr, _ new: Expr, from source: [Expr], isInPlace: Bool) -> (mistake: Mistake, right: Expr?)? {
        let isCopy = !source.isEmpty
        guard !new.children.isEmpty || !new.variables.isEmpty || isCopy, var was = parts(old, isOpened: true), var is_ = parts(new, isOpened: false) else { return nil }
        for part in was {
            guard let i = is_.firstIndex(where: { $0.value == part.value }), let k = was.firstIndex(where: { $0.value == part.value }) else { continue }
            is_.remove(at: i)
            was.remove(at: k)
        }
        guard was.count == 1, is_.count == 1 else { return nil }
        let (a, b) = (algebra.expr(was[0].value), algebra.expr(is_[0].value))
        guard was[0].value.top.terms.count == 1, is_[0].value.top.terms.count == 1, b.variables.isSubset(of: a.variables) else { return nil }
        let value = is_[0].value, right = new.terms.firstIndex { form($0) == value }.map { i in Expr.total(new.terms.enumerated().map { $0.offset == i ? a : $0.element }) }
        if let (front, inside, _) = was[0].origin {
            // t(u+v) as u+tv
            if let part = form(inside), !front.unsigned.1.isOne, part == is_[0].value || part == -is_[0].value { return (Mistake(.partialDistribution, "Multiply every term in the brackets by \(front.unsigned.1.inline), also \(inside.unsigned.1.inline).", weight: 7), right) }
            return was[0].value == -is_[0].value || front.unsigned.1.isOne ? nil : (Mistake(.arithmetic, "Check $\(front.latex)\\cdot \(inside.unsigned.isNegative ? "(\(inside.latex))" : inside.latex)$: it is \(a.inline), not \(b.inline).", weight: 5), right)
        }
        guard isCopy, a.variables.isEmpty && b.variables.isEmpty || was[0].value.atoms == is_[0].value.atoms else { return nil }
        let isCopied = source.contains { form($0.unsigned.1) == form(a.unsigned.1) }
        if isInPlace { return (Mistake(was[0].value == -is_[0].value ? .wrongSign : .coefficient, isCopied ? "The line above has \(a.inline) here, not \(b.inline)." : "Check \(b.inline): from the line above it has to be \(a.inline).", weight: 4), right) }
        guard a.unsigned.isNegative == b.unsigned.isNegative, isCopied else { return nil }
        return (Mistake(.coefficient, "The line above has \(a.unsigned.1.inline), not \(b.unsigned.1.inline).", weight: 5), right)
    }

    /// `x^{2}-5x` as `x(x-5x)`, `x^{3}-3x^{2}-4x+12` as `x^{2}(x-3)-4(x+3)`: one term in the brackets is wrong.
    func takenOut(_ old: Expr, _ new: Expr) -> (mistake: Mistake, right: Expr?)? {
        guard old.terms.count > 1, var was = parts(old, isOpened: false), var is_ = parts(new, isOpened: true), is_.contains(where: { $0.origin != nil }) else { return nil }
        for part in was {
            guard let i = is_.firstIndex(where: { $0.value == part.value }), let k = was.firstIndex(where: { $0.value == part.value }) else { continue }
            is_.remove(at: i)
            was.remove(at: k)
        }
        guard was.count == 1, is_.count == 1, let (front, inside, with) = is_[0].origin, let part = form(inside), let divisor = form(front), let share = try? algebra.divide(was[0].value, divisor) else { return nil }
        // `x-\lambda = 0` and `\lambda(1-x) = 0` are two conditions for a minimum, not one step.
        if !share.isPolynomial, front.variables.contains(where: { $0.hasPrefix("\\lambda") || $0.hasPrefix("\\mu") }) { return nil }
        let isWhole = share.isPolynomial, right = with(algebra.expr(share)), term = algebra.expr(was[0].value), written = algebra.expr(is_[0].value)
        let correct = isWhole && form(right) == form(old) ? right : nil
        if part == was[0].value || part == -was[0].value { return (Mistake(.factoring, "When you take \((front.unsigned.1.isOne ? front : front.unsigned.1).inline) out, divide every term by it, also \(term.unsigned.1.inline).", weight: 7), correct) }
        return (Mistake(.factoring, "Multiply out to check: $\(front.latex)\\cdot \(inside.unsigned.isNegative ? "(\(inside.latex))" : inside.latex)$ is \(written.inline), not \(term.inline).", weight: isWhole ? 6 : 4), correct)
    }

    /// `2\pi r^{2}+2\pi rh` as `2r(r+h)`: the brackets are right, and what stands in front is not.
    func wrongFront(_ old: Expr, _ new: Expr) -> (mistake: Mistake, right: Expr?)? {
        guard let a = form(old), let b = form(new), a.isPolynomial, b.isPolynomial, let ratio = try? algebra.divide(a, b), ratio.top.terms.count == 1, ratio.bottom.terms.count == 1, ratio.constant?.magnitude.isOne != true,
              let first = parts(new, isOpened: true)?.first, let (front, inside, _) = first.origin, let term = try? algebra.multiply(first.value, ratio), let correct = form(.divide(old, .times(new.unsigned.1.factors.filter { $0.terms.count > 1 }))) else { return nil }
        let right = correct.isPolynomial ? Expr.times(algebra.expr(correct).factors + new.unsigned.1.factors.filter { $0.terms.count > 1 }) : nil
        return (Mistake(.factoring, "Multiply out to check: $\(front.latex)\\cdot \(inside.unsigned.isNegative ? "(\(inside.latex))" : inside.latex)$ is \(algebra.expr(first.value).inline), not \(algebra.expr(term).inline).", weight: 4), right)
    }

    /// `3(x-1)-2(x+2)` as `3x-1-2x-2`: every bracket opened in the same wrong way.
    func everyBracket(_ e: Expr, atLeast least: Int = 2) -> (wrong: Expr, mistake: Mistake)? {
        var hint: String?, count = 0
        let wrong = Expr.sum(e.terms.flatMap { term -> [Expr] in
            let (isNegative, size) = term.unsigned
            guard case .product(let all) = size, let k = all.firstIndex(where: { $0.terms.count > 1 }), all.filter({ $0.terms.count > 1 }).count == 1 else { return [term] }
            let front = Expr.times(all.enumerated().filter { $0.offset != k }.map(\.element)), terms = all[k].terms
            count += 1
            hint = hint ?? "The number in front multiplies every term in the brackets: \(size.inline) is \(tidy(size).inline)."
            return ([.multiply([front, terms[0]])] + terms.dropFirst()).map { isNegative ? $0.negated : $0 }
        })
        guard count >= least, let hint else { return nil }
        return (wrong, Mistake(.partialDistribution, hint, weight: 7))
    }
}
