import Foundation

/// Slips in one step that treats both sides of an equation. `left` is the side that something was done to.
extension EquationDiagnosis {
    func steps(_ left: Expr, _ right: Expr, _ search: Search, _ report: Report) {
        let name = search.name
        moving(left, right, name, first: search.open?.exprs.first { !$0.isZero }?.terms.first, report)
        dividing(left, right, name, report)
        multiplying(left, right, report)
        everyTerm(left, right, search, report)
        clearing(left, right, search, report)
        // v^{2} = u^{2}+2as is solved for s without a root, and nobody gets x = 1 from 2^{x} = x^{2} like that.
        if name.map({ !right.depends(on: $0) }) != false { inverses(left, right, report) }
        logarithms(left, right, report)
        exponents(left, right, report)
    }

    func tidy(_ e: Expr) -> Expr { algebra.form(e).map(algebra.expr) ?? e }

    /// A letter that a term has lost: `a\sin x-ab\cos x` as `a(\sin x-\cos x)`.
    func lostLetter(_ old: Expr, _ new: Expr) -> Mistake? {
        guard let f = form(old), let g = form(new), f.isPolynomial, g.isPolynomial, f.top.terms.count == g.top.terms.count, f.top.terms.count > 1 else { return nil }
        let gone = f.top.terms.filter { g.top.terms[$0.key] != $0.value }, come = g.top.terms.filter { f.top.terms[$0.key] != $0.value }
        guard gone.count == 1, come.count == 1, let was = gone.first, let is_ = come.first, let ratio = try? algebra.divide(Fraction(Poly(was.key, was.value)), Fraction(Poly(is_.key, is_.value))), ratio.isPolynomial, !algebra.expr(ratio).variables.isEmpty else { return nil }
        // \cos\theta may be 1 because of \theta = 0, and so may the first value D_{0}.
        let whole = algebra.expr(Poly(was.key, was.value.magnitude)), part = algebra.expr(ratio)
        let mayBeOne = part.factors.allSatisfy { if case .function(_, let u) = $0 { return u.variables.isDisjoint(with: new.variables) } else { return $0.name?.hasSuffix("0}") == true || $0.name?.hasSuffix("_0") == true } }, weight = mayBeOne ? 4 : 5
        if is_.key.isOne { return Mistake(.missingTerm, "Check \(whole.inline): only \(algebra.expr(Poly(is_.key, is_.value.magnitude)).inline) is left of it here.", weight: weight) }
        return Mistake(.missingTerm, "\(algebra.expr(ratio).inline) got lost in \(whole.inline).", weight: weight)
    }

    static func signHint(_ size: Expr) -> String { "The sign of \(withoutZeros(size).inline) changes when it moves to the other side." }

    /// `B` for `Be^{-0}`
    private static func withoutZeros(_ e: Expr) -> Expr {
        func isOne(_ e: Expr) -> Bool { if case .power(_, let n) = e { return n.variables.isEmpty && n.neat.isZero } else { return false } }
        return e.contains(where: isOne) ? e.map { isOne($0) ? .one : $0 }.neat : e
    }
    /// `t` has the wrong sign on the other side.
    static func moved(_ t: Expr, weight: Int) -> Mistake {
        var mistake = Mistake(.signOnMoving, signHint(t.unsigned.1), weight: weight)
        mistake.moved = t
        return mistake
    }
    /// The sign of `t` is wrong, but it may never have moved.
    static func unsure(_ t: Expr) -> String { "Check the sign of \(t.unsigned.1.inline): only a term that moves to the other side changes its sign." }

    /// `5x-3 = 2x+9 \to 5x-2x = 3-9`: 9 has another sign although it is still on the right. `nil` if that cannot be told.
    func hasStayed(_ t: Expr, _ search: Search) -> Bool? {
        func terms(_ e: Expr) -> [Expr] { e.terms.contains(t) ? e.terms : multipliedOut(e).terms }
        let isLeft = terms(search.left).contains(t)
        // (x-3)^{2}-4 = 0 \to x^{2}-6x+13 = 0
        if let new = search.open?.exprs, (isLeft ? search.right : search.left).isZero, new[isLeft ? 1 : 0].isZero { return true }
        // Everything on one side: x^{2}+x = 6 \to x^{2}-x-6 = 0
        if let new = search.open?.exprs, !search.left.isZero, !search.right.isZero {
            if new[isLeft ? 0 : 1].isZero { return false }
            let own = terms(isLeft ? search.left : search.right), written = new[isLeft ? 0 : 1].terms
            if new[isLeft ? 1 : 0].isZero, own.contains(t), written.contains(t.negated), own.contains(where: written.contains) { return true }
        }
        // x = 5+y for x+3 = 8-y
        if search.open == nil, let x = search.name, case let (own, other) = isLeft ? (search.left, search.right) : (search.right, search.left), !own.depends(on: x), terms(own).contains(t), other.terms.first(where: { $0.depends(on: x) })?.unsigned.isNegative == false { return true }
        guard terms(search.right).contains(t) != isLeft, let x = search.left.variables.intersection(search.right.variables).sorted().first(where: { !t.depends(on: $0) }) else { return false }
        let old = form(search.left - search.right)?.top.coefficients(in: algebra.atom(.variable(x)))
        guard let new = search.open?.exprs else {
            // 3(x-2) = 2(x+5): x is collected where there is more of it, so 6 has to move.
            return old?.count == 2 && old?[1].constant.map { $0.isNegative != isLeft } == true ? false : nil
        }
        let (here, there) = isLeft ? (new[0], new[1]) : (new[1], new[0])
        if here.terms.contains(t.negated) { return true }
        if there.terms.contains(t) { return false }
        // 3x = -6: which side x was moved to
        guard new[0].depends(on: x) != new[1].depends(on: x) else { return false }
        guard let f = old, let g = form(new[0] - new[1])?.top.coefficients(in: algebra.atom(.variable(x))),
              f.count == 2, g.count == 2, let a = f[1].constant, let b = g[1].constant else { return nil }
        // Turned round if the sign of x is not that of its new side
        return (a.isNegative == b.isNegative) == (isLeft != new[0].depends(on: x))
    }
    static func goneHint(_ t: Expr) -> String {
        let (isNegative, size) = t.unsigned
        return "\(size.inline) is gone on one side only. Do the same on both sides: \(isNegative ? "add \(size.inline) on" : "subtract \(size.inline) from") both."
    }

    // MARK: Terms

    /// `ax-ab` for `a(x-b)`
    func multipliedOut(_ e: Expr) -> Expr { .total(e.terms.flatMap { term in term.unsigned.1.factors.contains { $0.terms.count > 1 } ? tidy(term).terms : [term] }) }

    /// `first`: the first term of the new line.
    func moving(_ left: Expr, _ right: Expr, _ name: String?, first: Expr? = nil, _ report: Report) {
        let terms = left.terms, others = right.terms
        guard !(terms.count == 1 && left.isZero) else { return }
        // Nobody moves the letter away that is to stand alone in the end.
        func stays(_ t: Expr) -> Bool { name.map { t.depends(on: $0) && !right.depends(on: $0) } ?? false }
        // ax^{2}-bx = 0 \to ax = -b: the first term is the one that stays.
        for i in right.isZero && name == nil ? Array(terms.indices.reversed()) : Array(terms.indices) where !terms[i].isZero && !stays(terms[i]) {
            let t = terms[i], rest = Expr.total(terms.indices.filter { $0 != i }.map { terms[$0] }), size = t.unsigned.1
            guard terms.count > 1 || !right.isZero else { continue }
            let correct = (rest, right - t)
            report(rest, .sum(right.terms + [t]), correct, Self.moved(t, weight: terms.count > 1 ? 7 : 3))
            guard terms.count > 1 else { continue }
            report(rest, right, correct, Mistake(.oneSided, Self.goneHint(t), weight: 6))
            // x+3 = 7 \to x = 7\cdot 3
            if terms.count == 2, size.rational?.isZero == false {
                let hint = "\(size.inline) is \(t.unsigned.isNegative ? "subtracted" : "added") here, so undo it by \(t.unsigned.isNegative ? "adding" : "subtracting"), not by "
                report(rest, .quotient(right, size), correct, Mistake(.wrongInverse, hint + "dividing.", weight: 5))
                if right.unsigned.1 != .one { report(rest, .product([size, right]), correct, Mistake(.wrongInverse, hint + "multiplying.", weight: 5)) }
            }
        }
        // Two terms moved with one wrong sign
        if terms.count > 2 {
            for i in terms.indices {
                for j in terms.indices where j != i && !stays(terms[i]) && !stays(terms[j]) {
                    let rest = Expr.total(terms.indices.filter { $0 != i && $0 != j }.map { terms[$0] })
                    report(rest, .sum(right.terms + [terms[i], terms[j].negated]), (rest, right - terms[i] - terms[j]), Self.moved(terms[i], weight: 5))
                }
            }
        }
        // A term from each side
        for t in terms where terms.count > 1 && !stays(t) {
            for s in others where !s.isZero && !(name.map { s.depends(on: $0) && !left.depends(on: $0) } ?? false) {
                let l = (left - t) - s, r = right - s - t
                report((left - t) + s, r, (l, r), Self.moved(s, weight: 6))
                for u in others where u != s && !u.isZero { report(l, r - u - u, (l, r), Self.moved(u, weight: 6)) }
                report(l, right - s + t, (l, r), Self.moved(t, weight: 6))
                // 3x-6 = 5x+20 \to 3x+5x = 20-6
                if name == nil { report((left - t) + s, right - s + t, (l, r), Mistake(.signOnMoving, "Every term that moves to the other side changes its sign, here \(s.unsigned.1.inline) and \(t.unsigned.1.inline).", weight: 6)) }
            }
        }
        // Everything on one side
        if !right.isZero, name.map({ left.depends(on: $0) && right.depends(on: $0) }) ?? true {
            // x = x^{2}-4x \to x^{2}-3x = 0: x^{2} has stayed, so it was x that moved.
            let hasStayed = first.map { others.contains($0) && !terms.contains($0) } ?? false
            if others.count > 1, !hasStayed { report(.sum(terms + others), .zero, (left - right, .zero), Mistake(.signOnMoving, "Every term that moves to the other side changes its sign, here \(others.dropLast().map(\.inline).joined(separator: ", ")) and \(others.last!.inline).", weight: 7)) }
            for j in others.indices where others.count > 1 || !hasStayed {
                let moved = others.indices.map { $0 == j ? others[$0] : others[$0].negated }
                report(.sum(terms + moved), .zero, (left - right, .zero), Self.moved(others[j], weight: 6))
            }
        }
    }

    // MARK: Factors

    /// A number in front, or a known factor, and the rest: every way to see a side as `c\cdot u`.
    private func splits(_ e: Expr) -> [(Expr, Expr)] {
        let (isNegative, size) = e.unsigned
        func signed(_ c: Expr) -> Expr { isNegative ? .negative(c) : c }
        let factors = size.factors
        guard factors.count > 1 else { return isNegative ? [(.minusOne, size)] : [] }
        let known = factors.filter(\.variables.isEmpty)
        if !known.isEmpty { return known.count < factors.count ? [(signed(.times(known)), .times(factors.filter { !$0.variables.isEmpty }))] : [] }
        return factors.count > 5 ? [] : factors.indices.map { i in (signed(factors[i]), .times(factors.indices.filter { $0 != i }.map { factors[$0] })) }
    }

    /// `c\cdot u = r`
    private func dividing(_ left: Expr, _ right: Expr, _ name: String?, _ report: Report) {
        let others = right.terms
        // 6x^{2} = 9x \to 6x = 9x
        for x in left.terms.count == 1 ? left.unsigned.1.factors : [] {
            guard case .power(let base, let n) = x, base.name != nil, n.int ?? 0 > 1, right.variables.contains(base.name!) else { continue }
            let less = tidy(.quotient(left, base))
            report(less, right, (less, .quotient(right, base)), Mistake(.oneSided, "Only one side was divided by \(base.inline). Divide both sides.", weight: 6))
        }
        // h = \frac{A(a+b)}{2} for \frac{(a+b)h}{2} = A
        if let x = name.map({ Expr.variable($0) }), case .quotient(let above, let below) = left.unsigned.1, above.factors.contains(x), above.factors.count > 1, !below.depends(on: x.name!) {
            let rest = Expr.quotient(.times(above.factors.filter { $0 != x }), below), c = left.unsigned.isNegative ? rest.negated : rest
            report(x, .product([c, right]), (x, .quotient(right, c)), Mistake(.wrongInverse, "\(x.inline) is multiplied by \(c.inline), so divide both sides by \(c.inline). Do not multiply again.", weight: 7))
        }
        for (c, unknown) in splits(left) where name.map({ unknown.depends(on: $0) || right.depends(on: $0) }) ?? true {
            // (1-e^{2\pi i})J = r says nothing about J.
            if c.variables.isEmpty, c.complex([:]).size < 1e-12 { continue }
            let correct = (unknown, Expr.quotient(right, c)), size = c.unsigned.1
            if size.isOne {
                report(unknown, right, correct, Mistake(.wrongSign, "The minus in front of \(unknown.inline) has to go to the other side as well.", weight: 6))
                continue
            }
            if let value = size.rational, !value.isInteger {
                for (wrong, mistake) in Isolation.fraction(c, c.unsigned.isNegative ? -value : value, of: unknown, right) { report(unknown, wrong, correct, mistake) }
                continue
            }
            let hint = "\(unknown.inline) is multiplied by \(c.inline), so divide both sides by \(c.inline)"
            report(unknown, right - c, correct, Mistake(.wrongInverse, hint + ". Do not subtract it.", weight: 6))
            report(unknown, right + c, correct, Mistake(.wrongInverse, hint + ". Do not move it over by adding.", weight: 5))
            report(unknown, .product([c, right]), correct, Mistake(.wrongInverse, hint + ". Do not multiply again.", weight: 6))
            report(unknown, .quotient(c, right), correct, Mistake(.wrongInverse, hint + ": \(right.inline) goes above and \(c.inline) below.", weight: 6))
            report(unknown, right, correct, Mistake(.oneSided, "Only one side was divided by \(c.inline). Divide both sides.", weight: 6))
            report(left, .quotient(right, c), correct, Mistake(.oneSided, "Only one side was divided by \(c.inline). Divide both sides.", weight: 6))
            report(unknown, .negative(.quotient(right, c)), correct, Mistake(.wrongSign, "Check the sign when you divide by \(c.inline).", weight: 6))
            for i in others.indices where others.count > 1 {
                report(unknown, .sum(others.indices.map { $0 == i ? others[$0] : .quotient(others[$0], c) }), correct, Mistake(.partOfSideDivided, "Divide every term by \(c.inline), also \(others[i].unsigned.1.inline).", weight: 6))
            }
        }
    }

    /// `\frac{u}{d} = r`
    private func multiplying(_ left: Expr, _ right: Expr, _ report: Report) {
        // \frac{2}{3}x is 2x over 3.
        if case .product(let all) = left.unsigned.1, let c = all[0].rational, !c.isInteger, !c.top.isOne, all[0].decimalPlaces == 0 {
            let whole = Expr.quotient(.multiply([Expr(Rational(c.top))] + all.dropFirst()), Expr(Rational(c.bottom)))
            return multiplying(left.unsigned.isNegative ? .negative(whole) : whole, right, report)
        }
        guard case .quotient(let u, let d) = left.unsigned.1 else { return }
        let isNegative = left.unsigned.isNegative, top = isNegative ? Expr.negative(u) : u, others = right.terms
        if !u.isOne {
            let correct = (top, Expr.product([d, right])), hint = "\(u.inline) is divided by \(d.inline), so multiply both sides by \(d.inline)"
            report(top, .quotient(right, d), correct, Mistake(.wrongInverse, hint + ". Do not divide again.", weight: 6))
            report(top, right - d, correct, Mistake(.wrongInverse, hint + ". Do not subtract it.", weight: 5))
            report(top, right + d, correct, Mistake(.wrongInverse, hint + ". Do not add it.", weight: 5))
            report(top, right, correct, Mistake(.oneSided, "The denominator \(d.inline) is gone on one side only. Multiply both sides by it.", weight: 6))
            // x+1 = 3x-1 for \frac{x+1}{x-1} = 3
            let parts = d.terms
            for i in parts.indices where parts.count > 1 {
                report(top, .sum(parts.indices.map { $0 == i ? parts[$0] : .multiply([right, parts[$0]]) }), correct, Mistake(.partialDistribution, "Put brackets around \(d.inline): \(right.inline) multiplies every term, also \(parts[i].unsigned.1.inline).", weight: 6))
            }
            for i in others.indices where others.count > 1 {
                report(top, .sum(others.indices.map { $0 == i ? others[$0] : .multiply([d, others[$0]]) }), correct, Mistake(.clearedOneTerm, "Multiply every term by \(d.inline), also \(others[i].unsigned.1.inline).", weight: 6))
            }
            // \frac{a}{b} = \frac{c}{d}
            if case .quotient(let r, let s) = right.unsigned.1 {
                let sign = right.unsigned.isNegative != isNegative
                func signed(_ e: Expr) -> Expr { sign ? .negative(e) : e }
                let cross = (Expr.multiply(u.hasTrigonometry ? [s, u] : [u, s]), signed(.multiply([d, r]))), here = Self.equation(cross.0.hasAngleFunction ? cross.0.asOneFraction : tidy(cross.0), cross.1.hasAngleFunction ? cross.1.asOneFraction : tidy(cross.1)), hint = "Multiply crosswise: $\\frac{a}{b}=\\frac{c}{d}$ gives $ad=bc$\(here == "$ad=bc$" ? "" : ", here \(here)")."
                report(u * r, signed(d * s), cross, Mistake(.crossMultiplication, hint, weight: 6))
                report(u * d, signed(r * s), cross, Mistake(.crossMultiplication, hint, weight: 6))
                report(u, signed(r), cross, Mistake(.crossMultiplication, hint + " Comparing the numerators only works for equal denominators.", weight: 5))
                if sign { report(u * s, d * r, cross, Mistake(.wrongSign, "The minus sign got lost when you multiplied crosswise.", weight: 6)) }
            }
        }
        // a/x = r
        if !d.variables.isEmpty, u.variables.isEmpty {
            let correct = (d, Expr.quotient(top, right))
            report(d, .product([top, right]), correct, Mistake(.wrongInverse, "Multiply both sides by \(d.inline) first, then divide by \(right.inline).", weight: 6))
            report(d, .quotient(right, top), correct, Mistake(.invertedWrongFraction, "Multiplying both sides by \(d.inline) gives $\(Expr.multiply([right, d]).latex)=\(top.latex)$. So divide \(top.inline) by \(right.inline), not the other way round.", weight: 6))
        }
    }

    // MARK: Every term

    /// Every term over something, but one was forgotten.
    private func everyTerm(_ left: Expr, _ right: Expr, _ search: Search, _ report: Report) {
        let terms = left.terms, others = right.terms
        // 6x = 4 is halved, too: 3x = 4, but x = \frac{4}{3} has another reason.
        func front(_ t: Expr) -> Int { t.unsigned.1.int ?? splits(t).first?.0.unsigned.1.int ?? 1 }
        let shared = (terms + others).filter { !$0.isZero }.map(front).reduce(0, Residues.gcd)
        guard terms.count > 1 || shared > 1 && !search.isSolved else { return }
        var divisors = (2...10).filter { shared % $0 == 0 }.map { Expr($0) }
        for term in terms + others {
            if let c = splits(term).first?.0.unsigned.1, !c.isOne, !c.isZero, c.rational?.isInteger == true, !divisors.contains(c) { divisors.append(c) }
        }
        // Nobody divides v^{2} = u^{2}+2as by 2 to get u.
        if search.isSolved, let name = search.name { divisors.removeAll { c in !(terms + others).contains { $0.depends(on: name) && front($0) % (c.int ?? 1) == 0 } } }
        for c in divisors.prefix(6) {
            let over = { (e: Expr) in Expr.quotient(e, c) }
            let correct = (Expr.sum(terms.map { tidy(over($0)) }), over(right))
            func missed(_ t: Expr) -> Mistake { Mistake(.partOfSideDivided, "Divide every term by \(c.inline), also \(t.unsigned.1.inline).", weight: 6) }
            for i in terms.indices { report(.sum(terms.indices.map { $0 == i ? terms[$0] : over(terms[$0]) }), over(right), correct, missed(terms[i])) }
            report(.sum(terms.map(over)), right, correct, Mistake(.oneSided, "Only one side was divided by \(c.inline). Divide both sides.", weight: 6))
            guard others.count > 1 else { continue }
            for i in others.indices { report(.sum(terms.map(over)), .sum(others.indices.map { $0 == i ? others[$0] : over(others[$0]) }), correct, missed(others[i])) }
        }
    }

    /// The denominators on both sides: the `x` and `x+1` of `\frac{2}{x}+\frac{3}{x+1}`, the `e^{x}` of `e^{-x}`.
    private func bottoms(_ terms: [Expr]) -> [Expr] { terms.compactMap(bottom(of:)) }

    private func bottom(of term: Expr) -> Expr? {
        term.unsigned.1.factors.lazyCompactMap {
            if case .quotient(_, let d) = $0 { return d }
            if case .power(let base, .negative(let n)) = $0, base.variables.isEmpty, !n.variables.isEmpty { return .power(base, n) }
            return nil
        }.first
    }

    /// The least common multiple of all denominators.
    func commonDenominator(_ terms: [Expr]) -> Expr? {
        let bottoms = bottoms(terms)
        guard !bottoms.isEmpty else { return nil }
        if bottoms.allSatisfy({ $0.rational != nil }) { return tidy(.list(.lcm, bottoms)) }
        // (x-1)(x+2) already has the x-1 in it.
        let long = bottoms.max { $0.factors.count < $1.factors.count }!, forms = long.factors.map(algebra.form)
        let rest = bottoms.filter { d in d != long && !forms.contains(algebra.form(d)) }
        return rest.reduce(into: [long]) { if !$0.contains($1) { $0.append($1) } }.reduce(.one) { .multiply([$0, $1]) }
    }

    /// Clearing fractions.
    private func clearing(_ left: Expr, _ right: Expr, _ search: Search, _ report: Report) {
        let terms = left.terms, others = right.terms, bottoms = bottoms(terms + others), name = search.name
        let written = search.open?.exprs.flatMap { multipliedOut($0).terms }.compactMap(form) ?? []
        // 0.3x+0.5 = 2 \to 3x+5 = 2, 0.25x+3 = 5 \to x+3 = 20
        if name == nil, search.open?.exprs.first?.name == nil, case let places = max(left.decimalPlaces, right.decimalPlaces), places > 0, places < 5 {
            let fronts = (terms + others).compactMap { splits($0).first?.0.unsigned.1.rational?.inverse }.filter { $0.isInteger && !$0.isOne }
            for m in ([Rational(10).raised(to: places) ?? .one] + fronts.prefix(2)).map(Expr.init) {
                let whole = { (e: Expr) in Expr.sum(e.terms.map { tidy(.multiply([m, $0])) }) }
                for (l, r) in [(whole(left), right), (left, whole(right))] where terms.count + others.count > 2 {
                    report(l, r, (whole(left), whole(right)), Mistake(.oneSided, "Only one side was multiplied by \(m.inline). Multiply both sides.", weight: 6))
                }
                // 0.2x+1.5 = 0.7x-1 \to 2x+1.5 = 7x-1
                let plain = (terms + others).filter { $0.variables.isEmpty && !$0.isZero }
                if plain.count > 1, plain.count < terms.count + others.count {
                    let some = { (e: Expr) in Expr.sum(e.terms.map { $0.variables.isEmpty ? $0 : tidy(.multiply([m, $0])) }) }
                    report(some(left), some(right), (whole(left), whole(right)), Mistake(.clearedOneTerm, "Multiply every term by \(m.inline): also \(plain.map { $0.unsigned.1.inline }.joined(separator: " and ")).", weight: 7))
                }
                for side in [left, right] {
                    for t in side.terms where !t.isZero {
                        let missed = { (e: Expr) in Expr.sum(e.terms.map { $0 == t ? $0 : tidy(.multiply([m, $0])) }) }
                        report(missed(left), missed(right), (whole(left), whole(right)), Mistake(.clearedOneTerm, "Multiply every term by \(m.inline), also \(t.unsigned.1.inline).", weight: 7))
                    }
                }
            }
        }
        guard terms.count + others.count > 2, let common = commonDenominator(terms + others) else { return }
        for m in [common] + (bottoms.count > 1 && bottoms[0] != common ? [bottoms[0]] : []) {
            let times = { (e: Expr) in Expr.multiply([m, e]) }
            let correct = (Expr.sum(terms.map { tidy(times($0)) }), Expr.sum(others.map { tidy(times($0)) }))
            let whole = (Expr.sum(terms.map(times)), Expr.sum(others.map(times)))
            let hint = "Multiply every term by \(m.inline), also "
            report(whole.0, right, correct, Mistake(.oneSided, "Only one side was multiplied by \(m.inline). Multiply both sides.", weight: 6))
            for i in terms.indices { report(.sum(terms.indices.map { $0 == i ? terms[$0] : times(terms[$0]) }), whole.1, correct, Mistake(.clearedOneTerm, hint + "\(terms[i].unsigned.1.inline).", weight: 6)) }
            for i in others.indices where !others[i].isZero { report(whole.0, .sum(others.indices.map { $0 == i ? others[$0] : times(others[$0]) }), correct, Mistake(.clearedOneTerm, hint + "\(others[i].unsigned.1.inline).", weight: 6)) }
            // \frac{1}{a}+\frac{1}{b} = \frac{1}{c} \to bc-ac = ab
            func cleared(_ t: Expr) -> Expr {
                var whole = tidy(times(t.unsigned.1))
                if case .quotient(let top, let below) = t.unsigned.1, top.terms.count > 1 { whole = .multiply([tidy(.quotient(m, below)), top]) }
                return t.unsigned.isNegative ? whole.negated : whole
            }
            for t in terms + others where !t.isZero {
                let turned = { (e: Expr) in Expr.sum(e.terms.map { $0 == t ? times($0).negated : times($0) }) }
                // ac-bc = ab for \frac{1}{a}-\frac{1}{b} = \frac{1}{c}: ab is right.
                let shown = ([t] + terms + others).first { u in !u.isZero && written.contains { $0 == form(cleared(u).negated) } } ?? t
                report(turned(left), turned(right), correct, Mistake(.wrongSign, "Multiplying by \(m.inline) does not change any sign: \(shown.inline) becomes \(cleared(shown).inline).", weight: 6))
            }
            // \frac{x}{2}+3 = \frac{x}{3}+5 \to 3x+3 = 2x+5
            let plain = (terms + others).filter { bottom(of: $0) == nil && !$0.isZero }
            if plain.count > 1 {
                let some = { (e: Expr) in Expr.sum(e.terms.map { bottom(of: $0) == nil ? $0 : tidy(times($0)) }) }
                report(some(left), some(right), correct, Mistake(.clearedOneTerm, "Multiply every term by \(m.inline), not only the fractions: also \(plain.map { $0.unsigned.1.inline }.joined(separator: " and ")).", weight: 7))
            }
            // \frac{x}{2}+\frac{x}{3} = 5 \to 3x+2x = 10
            for part in bottoms + common.factors where part != m && !part.isOne {
                for t in terms + others where bottom(of: t) == nil && !t.isZero {
                    let some = { (e: Expr) in Expr.sum(e.terms.map { tidy(.multiply([$0 == t ? part : m, $0])) }) }
                    report(some(left), some(right), correct, Mistake(.clearedOneTerm, "Multiply every term by the same, here by \(m.inline): \(t.unsigned.1.inline) becomes \(tidy(.multiply([m, t.unsigned.1])).inline).", weight: 7))
                }
            }
            // Only the fraction got rid of its denominator.
            for i in terms.indices where terms.count > 1 { report(.sum(terms.indices.map { $0 == i ? times(terms[$0]) : terms[$0] }), right, correct, Mistake(.clearedOneTerm, "Multiply both sides and every term by \(m.inline), not only \(terms[i].unsigned.1.inline).", weight: 5)) }
        }
        // The numerators kept their own denominators instead of getting the others.
        guard terms.count > 1 else { return }
        let parts = terms.map { term -> (top: Expr, bottom: Expr)? in if case .quotient(let a, let b) = term.unsigned.1 { return (term.unsigned.isNegative ? a.negated : a, b) } else { return nil } }
        guard let first = parts[0], parts.allSatisfy({ $0 != nil }), parts.contains(where: { $0!.bottom != first.bottom }) else { return }
        let times = { (e: Expr) in Expr.multiply([common, e]) }, correct = (Expr.sum(terms.map { tidy(times($0)) }), Expr.sum(others.map(times)))
        let rest = tidy(.quotient(common, first.bottom))
        report(.sum(parts.map { .multiply([$0!.top, $0!.bottom]) }), correct.1, (.sum(parts.map { .multiply([$0!.top, tidy(.quotient(common, $0!.bottom))]) }), tidy(correct.1)),
               Mistake(.clearedOneTerm, "After multiplying by \(common.inline), the \(first.bottom.inline) under \(first.top.inline) cancels and \(rest.inline) is left: \(Expr.multiply([first.top, rest]).inline).", weight: 7))
        for shared in [Expr.one, common] { report(.sum(parts.map { .multiply([$0!.top, shared]) }), correct.1, correct, Mistake(.clearedOneTerm, "Multiply \(first.top.inline) by what its denominator lacks: \(rest.inline).", weight: 5)) }
    }
}
