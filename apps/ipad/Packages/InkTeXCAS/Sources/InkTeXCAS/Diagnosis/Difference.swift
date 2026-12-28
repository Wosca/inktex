import Foundation

/// Says what differs between two expressions when no known slip explains it.
struct Difference {
    let algebra: Algebra

    /// What is wrong with `new`, which should be equal to `old`.
    func describe(_ old: Expr, _ new: Expr) -> Mistake? {
        if old.isComplex || new.isComplex || old.variables.isEmpty && new.variables.isEmpty { return nil }
        if new.variables.isEmpty, let value = old.sameValue {
            return Mistake(.notEqual, "\(old.size(limit: 30) < 24 ? old.inline : "The line above") has the same value everywhere: \(algebra.number(value).inline), not \(new.inline).", weight: 3)
        }
        guard let a = algebra.form(old), let b = algebra.form(new) else { return values(old, new) }
        if a.isPolynomial, b.isPolynomial, let mistake = (keepsSquare(old, new) ? nil : square(a.top, new)) ?? grouping(a.top - b.top, new) ?? binomial(old, a.top - b.top) { return mistake }
        if let mistake = monomial(a, b, new) ?? bracket(old, new) { return mistake }
        // A product that should multiply out to the line above
        if new.isProductOfSums || new.isNegatedSum, a.isPolynomial, b.isPolynomial, a.top.terms.count > 1 { return factoring(a, b, new) }
        if let mistake = cancelling(old, new, a) ?? parts(a, b, old, new) ?? multiple(a, b, old, new) { return mistake }
        if let mistake = lostFactor(a, b, old, new) { return mistake }
        if a.isPolynomial { if b.isPolynomial, let mistake = coefficients(a.top, b.top, new, in: new, "", from: old.terms) { return mistake } } else if a.bottom == b.bottom, let mistake = numerator(old, new) { return mistake }
        return values(old, new)
    }

    /// `\frac{3x+1}{2\sqrt{x+1}}` for `\sqrt{x+1}+\frac{x}{2\sqrt{x+1}}`: over the denominator that is written, the numerator has to be `3x+2`.
    private func numerator(_ old: Expr, _ new: Expr) -> Mistake? {
        guard case .quotient(let top, let bottom) = new.unsigned.1, let own = algebra.form(top), own.isPolynomial,
              let right = algebra.form(.multiply([new.unsigned.isNegative ? old.negated : old, bottom])), right.isPolynomial else { return nil }
        return coefficients(right.top, own.top, top, in: top, " in the numerator")
    }

    /// `x^{2}-9 = x+3`: one of the factors is all that is left.
    private func lostFactor(_ a: Fraction, _ b: Fraction, _ old: Expr, _ new: Expr) -> Mistake? {
        guard a.isPolynomial, b.isPolynomial, a.top.terms.count > 1, b.top.terms.count > 1, new.terms.count > 1, let rest = a.top.divided(by: b.top), rest.constant == nil, rest.content.isInteger else { return nil }
        let other = algebra.expr(Fraction(rest))
        return Mistake(.factoring, "This is only one of the factors: \(old.inline) is $\(Expr.product(other.terms.count == 1 ? [other, new] : [new, other]).latex)$.", weight: 1)
    }

    /// `6x+9 = 2x+3` and `\frac{2x^{2}-8}{x-2} = x+2`: only a number in front is lost.
    private func multiple(_ a: Fraction, _ b: Fraction, _ old: Expr, _ new: Expr) -> Mistake? {
        guard new.terms.count > 1, !old.hasDecimals, !new.hasDecimals, let ratio = (try? algebra.divide(a, b))?.constant?.magnitude, !ratio.isOne, let inverse = ratio.inverse, ratio.isInteger || inverse.isInteger else { return nil }
        let n = Expr(ratio.isInteger ? ratio : inverse).inline, isSum = old.terms.count > 1 && !old.isFractional
        let rest = isSum ? "Only an equation can be \(ratio.isInteger ? "divided" : "multiplied") like that." : ratio.isInteger ? "The factor \(n) got lost." : "The division by \(n) got lost."
        return Mistake(.coefficient, (ratio.isInteger ? "This is the line above divided by \(n). " : "This is \(n) times the line above. ") + rest, weight: 0)
    }

    /// `(2a^{2}b)^{3} = 8a^{5}b^{4}`, `\frac{1}{3x^{2}} = 3x^{-2}`: the first letter or number that is not where it should be.
    private func monomial(_ a: Fraction, _ b: Fraction, _ new: Expr) -> Mistake? {
        guard !new.variables.isEmpty, [a.top, a.bottom, b.top, b.bottom].allSatisfy({ $0.terms.count == 1 }), let c = a.top.content.divided(by: a.bottom.content), let d = b.top.content.divided(by: b.bottom.content) else { return nil }
        func powers(_ f: Fraction) -> [Int: Int] {
            var result: [Int: Int] = [:]
            for (atom, n) in f.top.leading.key.powers { result[atom, default: 0] += n }
            for (atom, n) in f.bottom.leading.key.powers { result[atom, default: 0] -= n }
            return result
        }
        let (m, n) = (powers(a), powers(b)), names = Set(m.keys).union(n.keys).map { (atom: $0, expr: algebra.expr(Poly(Monomial(atom: $0), .one))) }.sorted { $0.expr.latex < $1.expr.latex }
        guard names.allSatisfy({ $0.expr.name != nil }) else { return nil }
        let wrong = names.filter { m[$0.atom, default: 0] != n[$0.atom, default: 0] }, isOnOneLine = !new.isFractional
        guard let first = wrong.first else {
            let size = Expr(max(c.magnitude, d.magnitude))
            if c * d == .one, c != d, size.int != nil { return Mistake(.coefficient, "\(size.inline) belongs \(c < d ? "below" : "above") the fraction bar, not \(c < d ? "above" : "below").", weight: 1) }
            // \frac{12x^{5}}{8x^{7}} = \frac{2}{3x^{2}}
            return a.isPolynomial || c == -d ? nil : Mistake(.coefficient, "The letters are right. The numbers give \(Expr(c).inline), not \(Expr(d).inline).", weight: 1)
        }
        // One wrong term of a sum or product is better named as a whole.
        guard wrong.count > 1 || !a.isPolynomial || !b.isPolynomial else { return nil }
        let (r, w) = (m[first.atom, default: 0], n[first.atom, default: 0]), x = first.expr
        if r == -w, !isOnOneLine { return Mistake(.negativeExponent, "\(Expr.raise(x, Expr(abs(r))).inline) belongs \(r < 0 ? "below" : "above") the fraction bar, not \(r < 0 ? "above" : "below").", weight: 1) }
        if w == 0 { return Mistake(.missingTerm, "\(Expr.raise(x, Expr(abs(r))).inline) is missing\(isOnOneLine ? "" : r < 0 ? " below the fraction bar" : " above the fraction bar").", weight: 1) }
        return Mistake(.multipliedExponents, "Check the powers of \(x.inline): together they give \(r == 0 ? "$1$" : r < 0 && !isOnOneLine ? Expr.quotient(.one, .raise(x, Expr(-r))).inline : Expr.raise(x, Expr(r)).inline).", weight: 1)
    }

    /// `e^{-x}-xe^{-x} = (1+x)e^{-x}`: the factor in front is right, and one term in the brackets is not.
    private func bracket(_ old: Expr, _ new: Expr) -> Mistake? {
        guard case .product(let all) = new.unsigned.1, let k = all.firstIndex(where: { $0.terms.count > 1 }), all.filter({ $0.terms.count > 1 }).count == 1 else { return nil }
        let front = Expr.times(all.enumerated().filter { $0.offset != k }.map(\.element)), size = new.unsigned.isNegative ? old.negated : old
        guard !new.isPolynomialLike, let right = algebra.form(.quotient(size, front)), let own = algebra.form(all[k]), right.isPolynomial, own.isPolynomial else { return nil }
        return coefficients(right.top, own.top, all[k], in: all[k], " in the brackets")
    }

    private func factoring(_ a: Fraction, _ b: Fraction, _ new: Expr) -> Mistake {
        let right = algebra.expr(a), written = algebra.expr(b)
        // (x-1)(x-6): the numbers have the right product and the wrong sum.
        if case .product(let all) = new, all.count == 2, let x = right.mainVariable {
            let atom = algebra.atom(.variable(x)), c = a.top.coefficients(in: atom), d = b.top.coefficients(in: atom)
            if c.count == 3, d.count == 3, c[2].isOne, d[2].isOne, let c0 = c[0].constant, let c1 = c[1].constant, let d0 = d[0].constant, let d1 = d[1].constant {
                func n(_ value: Rational) -> String { "$\(algebra.number(value).latex)$" }
                if c1.isZero, d1.isZero { return Mistake(.factoring, "Multiply out to check: \(new.inline) is \(written.inline).", weight: 3) }
                if c0 == d0, !c0.isZero { return Mistake(.factoring, "The two numbers multiply to \(n(c0)), but they have to add up to \(n(c1)), not \(n(d1)).", weight: 3) }
                if c0 == -d1, c1 == -d0 { return Mistake(.factoring, "The two numbers have to multiply to \(n(c0)) and add up to \(n(c1)), not the other way round.", weight: 4) }
                if c1 == d1 { return Mistake(.factoring, "The two numbers add up to \(n(c1)), but they have to multiply to \(n(c0)), not \(n(d0)).", weight: 3) }
            }
        }
        if new.isNegatedSum { return Mistake(.minusNotDistributed, "The minus in front of the brackets changes every sign inside: \(new.inline) is \(written.inline).", weight: 4) }
        return Mistake(.factoring, new.size(limit: 40) < 40 && written.size(limit: 40) < 40 ? "Multiply out to check: \(new.inline) is \(written.inline)." : "Multiply out to check: this does not give back the line above.", weight: 1)
    }

    /// `x^{2}+6x+5 = (x+3)^{2}+5`: the square already brings a number with it.
    private func square(_ right: Poly, _ new: Expr) -> Mistake? {
        guard new.terms.count > 1, let square = new.squareTerm, let whole = algebra.form(square.term), let inside = algebra.form(square.base), whole.isPolynomial, inside.isPolynomial else { return nil }
        let rest = new.terms.filter { $0 != square.term }, names = square.base.variables.filter { name in !rest.contains { $0.depends(on: name) } }.sorted()
        /// Of `x` and `b` in `(x+\frac{b}{2})^{2}`, only `x` is squared in the line above.
        func isSquared(_ name: String) -> Bool { [right, whole.top].allSatisfy { $0.degree(in: algebra.atom(.variable(name))) == 2 } }
        guard let name = names.first(where: isSquared), let other = algebra.form(.add(rest)), other.isPolynomial else { return nil }
        let x = algebra.atom(.variable(name)), c = right.coefficients(in: x), d = whole.top.coefficients(in: x)
        guard c[2] == d[2], !d[0].isZero else { return nil }
        func text(_ p: Poly) -> String { algebra.expr(p).inline }
        guard c[1] == d[1] else {
            return Mistake(.completingSquare, "\(square.term.inline) brings the middle term \(text(d[1].multiplied(by: Monomial(atom: x)))), but \(text(c[1].multiplied(by: Monomial(atom: x)))) is needed.", weight: 4)
        }
        let size = d[0].leading.value.isNegative ? -d[0] : d[0], isAdded = !d[0].leading.value.isNegative
        let start = "\(square.term.inline) already contains \(text(d[0]))"
        if other.top == c[0] - d[0] { return nil }
        if other.top == c[0] { return Mistake(.completingSquare, "\(start), so \(text(size)) has to be \(isAdded ? "subtracted" : "added") again.", weight: 5) }
        if other.top == c[0] + d[0] { return Mistake(.completingSquare, "\(start), so \(text(size)) has to be \(isAdded ? "subtracted, not added" : "added, not subtracted").", weight: 5) }
        // The factor in front counts for the square of the number as well.
        let inner = inside.top.coefficients(in: x)[0]
        if !d[2].isOne, let single = try? Poly.times(inner, inner), other.top == c[0] - single, let front = d[2].constant { return Mistake(.completingSquare, "The factor \(algebra.number(front).inline) multiplies \(text(single)) as well: \(start).", weight: 5) }
        return Mistake(.completingSquare, "\(start). Together with the rest this has to give \(text(c[0])).", weight: 3)
    }

    /// `x^{2}+6x+5` with a completed square: that says more than a comparison of the parts.
    func completedSquare(_ old: Expr, _ new: Expr) -> Mistake? {
        guard let a = algebra.form(old), a.isPolynomial, !old.isProductOfSums, !keepsSquare(old, new) else { return nil }
        return square(a.top, new)
    }

    /// `(x-3)^{2}-4 = (x-3)^{2}-2`: nobody completes a square here.
    private func keepsSquare(_ old: Expr, _ new: Expr) -> Bool { new.squareTerm.map { old.terms.contains($0.term) } ?? false }

    /// `4x^{2}-9 = (4x-9)(4x+9)`: the roots of both squares belong in the brackets.
    func squares(_ old: Expr, _ new: Expr) -> (Mistake, right: Expr)? {
        let minus = old.terms.filter(\.unsigned.isNegative)
        guard old.terms.count == 2, minus.count == 1, let plus = old.terms.first(where: { !$0.unsigned.isNegative }), case .product(let all) = new, all.count == 2, let half = Rational(1, 2) else { return nil }
        let forms = [plus, minus[0].unsigned.1, all[0], all[1]].compactMap(algebra.form)
        guard forms.count == 4, forms.allSatisfy(\.isPolynomial) else { return nil }
        let a = (forms[2].top + forms[3].top).scaled(by: half), b = (forms[2].top - forms[3].top).scaled(by: half)
        for (square, root) in [(forms[0].top, a), (forms[1].top, b)] where (try? Poly.times(root, root)) != square {
            guard root.terms.count == 1, let right = squareRoot(square), let own = algebra.form(right), let ratio = (try? algebra.divide(Fraction(root), own))?.constant ?? (root == square || root == -square ? .one : nil) else { return nil }
            let shown = algebra.expr(root).unsigned.1
            // (4x-3)(x+3) has different numbers in front of the x: these are no a and b.
            guard all.allSatisfy({ $0.terms.contains { algebra.form($0.unsigned.1).map { $0.top == root || $0.top == -root } == true } }) else { return nil }
            guard !ratio.magnitude.isOne || shown != right, let first = squareRoot(forms[0].top) ?? (a.terms.count > 1 ? algebra.expr(a) : nil), let second = squareRoot(forms[1].top) ?? (b.terms.count > 1 ? algebra.expr(b) : nil) else { return nil }
            let signs = b.leading.value.isNegative ? [second.negated, second] : [second, second.negated]
            return (Mistake(.factoring, "$a^{2}-b^{2}=(a-b)(a+b)$: \(algebra.expr(square).inline) is the square of \(right.inline), not of \(shown.inline).", weight: 6), .product(signs.map { first + $0 }))
        }
        return nil
    }

    /// `3y^{2}` for `9y^{4}`
    private func squareRoot(_ square: Poly) -> Expr? {
        guard square.terms.count == 1, let (monomial, c) = square.terms.first, !c.isNegative, monomial.powers.allSatisfy({ $0.power % 2 == 0 }) else { return nil }
        return algebra.form(.multiply([.sqrt(Expr(c))] + monomial.powers.map { .raise(algebra.expr(Poly(Monomial(atom: $0.atom), .one)), Expr($0.power / 2)) })).map(algebra.expr)
    }

    /// `(a+b)^{3} = a^{3}+3ab+b^{3}`: the outer terms are right, the ones between are not.
    private func binomial(_ old: Expr, _ gap: Poly) -> Mistake? {
        guard case .power(.sum(let all), let n) = old, all.count == 2, let n = n.int, n == 2 || n == 3, !gap.isZero, let p = algebra.form(all[0]), let q = algebra.form(all[1]), let outer = try? [algebra.power(p, n), algebra.power(q, n)] else { return nil }
        guard outer.allSatisfy({ $0.isPolynomial && $0.top.terms.keys.allSatisfy { gap.terms[$0] == nil } }) else { return nil }
        let sign = all[1].unsigned.isNegative ? "-" : "+"
        let rule = n == 2 ? "(a\(sign)b)^{2}=a^{2}\(sign)2ab+b^{2}" : "(a\(sign)b)^{3}=a^{3}\(sign)3a^{2}b+3ab^{2}\(sign)b^{3}"
        return Mistake(.crossTerm, "$\(rule)$. Check the \(n == 2 ? "middle term" : "terms in the middle").", weight: 3)
    }

    /// `x^{2}(x-3)-4(x+3)`: one of the brackets has a wrong sign.
    private func grouping(_ gap: Poly, _ new: Expr) -> Mistake? {
        guard new.terms.count > 1 else { return nil }
        for term in new.terms where term.isProductOfSums {
            guard let f = algebra.form(term), f.isPolynomial, !gap.isZero else { continue }
            let part = gap.scaled(by: Rational(-1, 2)!)
            guard part.terms.allSatisfy({ f.top.terms[$0.key] == $0.value }) else { continue }
            return Mistake(.factoring, "Multiply out to check: \(term.inline) is \(algebra.expr(f).inline). Look at the signs.", weight: 4)
        }
        return nil
    }

    /// `\frac{x^{2}-x-6}{x^{2}-9} = \frac{x-2}{x-3}`: a factor was cancelled, but the others are wrong.
    private func cancelling(_ old: Expr, _ new: Expr, _ right: Fraction) -> Mistake? {
        guard case .quotient(let p, let q) = old.unsigned.1, case .quotient(let r, let s) = new.unsigned.1, p.terms.count > 1, q.terms.count > 1, let a = algebra.form(p), let b = algebra.form(q), let c = algebra.form(r), let d = algebra.form(s), [a, b, c, d].allSatisfy(\.isPolynomial) else { return nil }
        guard degree(b.top) > degree(right.bottom), degree(c.top) == degree(right.top), degree(d.top) == degree(right.bottom) else { return nil }
        return Mistake(.factoring, "Check the factors before you cancel: multiplied out, they have to give \(p.inline) and \(q.inline).", weight: 3)
    }

    private func degree(_ p: Poly) -> Int { p.terms.keys.map { $0.powers.reduce(0) { $0 + $1.power } }.max() ?? 0 }

    /// `\frac{5x+1}{(x-1)(x+2)} = \frac{3}{x-1}+\frac{2}{x+2}`: the parts do not give the whole.
    private func parts(_ a: Fraction, _ b: Fraction, _ old: Expr, _ new: Expr) -> Mistake? {
        guard new.terms.count > 1, old.terms.count == 1, !a.isPolynomial, new.terms.contains(where: { if case .quotient = $0.unsigned.1 { return true } else { return false } }) else { return nil }
        guard let bottom = algebra.form(.quotient(.one, old.unsigned.1.lowerPart))?.bottom, let scale = bottom.divided(by: b.bottom), let top = try? Poly.times(b.top, scale), let right = bottom.divided(by: a.bottom).flatMap({ try? Poly.times(a.top, $0) }) else {
            return Mistake(.factoring, "Put the parts over one denominator to check: they do not give the fraction above.", weight: 2)
        }
        guard top.terms.count <= 6, right.terms.count <= 6 else { return nil }
        return Mistake(.factoring, "Put the parts over one denominator to check: the numerator is \(algebra.expr(top).inline), not \(algebra.expr(right).inline).", weight: 3)
    }

    /// Compares two polynomials term by term. A term is only quoted if it stands on the line.
    private func coefficients(_ a: Poly, _ b: Poly, _ new: Expr, in line: Expr, _ place: String, from terms: [Expr] = []) -> Mistake? {
        let gap = a - b
        guard gap.terms.count <= 1 || a == -b else { return nil }
        if a == -b, a.terms.count == 1, let (monomial, value) = a.terms.first { return Mistake(.wrongSign, "Check the sign of \(algebra.expr(Poly(monomial, value.magnitude)).inline)\(place).", weight: 2) }
        if a == -b, !a.isZero { return Mistake(.wrongSign, "Every sign is turned around here. Check the minus signs.", weight: 2) }
        guard let monomial = gap.terms.keys.first else { return nil }
        let right = a.terms[monomial] ?? .zero, wrong = b.terms[monomial] ?? .zero
        func term(_ value: Rational) -> Expr { algebra.expr(Poly(monomial, value)) }
        // 3x-2x-x-1 for 3x-2x+x-1
        let own = line.terms.compactMap { term in algebra.form(term).flatMap { $0.isPolynomial && $0.top.terms.count == 1 ? $0.top.terms[monomial] : nil } }
        if own.count > 1 {
            let turned = own.filter { right - wrong == $0 * -2 }
            if turned.count == 1 { return Mistake(.wrongSign, "Check the sign of $\(turned[0].isNegative ? "" : "+")\(term(turned[0]).latex)$\(place).", weight: 2) }
            let name = monomial.isOne ? "The numbers" : "The terms with \(term(.one).inline)"
            return Mistake(.coefficient, "\(name)\(place) have to give \(term(right).inline) together, and here they give \(term(wrong).inline).", weight: 2)
        }
        let isRead = wrong.isZero || line.terms.contains { algebra.form($0) == Fraction(Poly(monomial, wrong)) }
        guard isRead else {
            let whole = algebra.expr(b)
            return whole.size(limit: 40) < 40 ? Mistake(.notEqual, "Worked out, \(place.isEmpty ? "this line" : "what stands" + place) is \(whole.inline). That does not fit the line above.", weight: 2) : nil
        }
        // 4x^{2}-12x+9-4x^{2}+9: there the 9+9 belongs together.
        let sources = terms.filter { algebra.form($0)?.top.terms[monomial] != nil }
        if sources.count > 1, sources.count < 5, sources.allSatisfy({ algebra.form($0)?.top.terms.count == 1 && $0.factors.count < 4 }) {
            return Mistake(.unlikeTerms, "\(Expr.sum(sources).inline) is \(term(right).inline), not \(term(wrong).inline).", weight: 2)
        }
        if wrong.isZero { return Mistake(.missingTerm, "The term \(term(right).inline)\(place) is missing.", weight: 2) }
        if right.isZero { return Mistake(.extraTerm, "The term \(term(wrong).inline)\(place) should not be there.", weight: 2) }
        if right == -wrong { return Mistake(.wrongSign, "Check the sign of \(term(right.magnitude).inline)\(place).", weight: 2) }
        if monomial.isOne { return Mistake(.coefficient, "The number \(term(wrong).inline)\(place) should be \(term(right).inline).", weight: 2) }
        return Mistake(.coefficient, "The term \(term(wrong).inline)\(place) should be \(term(right).inline).", weight: 2)
    }

    private static let usualValues: [Double] = [2, 3, 1, 0, 4, 5, 0.5, -1, 10, 20, 50, 100, 0.1]

    /// `\ln(x-50)` starts where one of its numbers is.
    private func near(_ old: Expr, _ new: Expr) -> [Double] {
        let numbers = old.writtenNumbers.union(new.writtenNumbers).map(\.magnitude.double).filter { $0 < 1e7 }.sorted()
        return numbers.flatMap { n -> [Double] in [n + 1, n + 0.5, n - 1] }
    }

    /// `\cos^{4}x-\sin^{4}x = \sin 2x`: right with the other function.
    private func otherFunction(_ old: Expr, _ new: Expr) -> Mistake? {
        for (a, b, names) in [(MathFunction.sin, MathFunction.cos, "Sine and cosine"), (.tan, .cot, "Tangent and cotangent")] {
            let turned = new.map { node -> Expr in
                guard case .function(let name, let u) = node, name == a || name == b else { return node }
                return .function(name == a ? b : a, u)
            }
            if turned != new, Compare.values(old, turned) == .equal { return Mistake(.trigIdentity, "\(names) are mixed up here.", weight: 0) }
        }
        return nil
    }

    /// An example that shows the difference.
    private func values(_ old: Expr, _ new: Expr) -> Mistake? {
        if let mistake = otherFunction(old, new) { return mistake }
        let names = old.variables.union(new.variables).sorted()
        guard !names.isEmpty, names.count <= 3 || names.count <= 5 && names.allSatisfy({ $0.utf8.count == 1 }), !old.contains(where: { if case .apply = $0 { return true } else { return false } }) else { return nil }
        for value in Self.usualValues + (names.count == 1 ? near(old, new) : []) {
            var env = Env()
            for (i, name) in names.enumerated() { env.push(name, Lanes(value + Double(i))) }
            let p = old.lanes(&env), q = new.lanes(&env)
            guard p.v[0].isFinite, q.v[0].isFinite, abs(p.v[0]) < 1e5, abs(q.v[0]) < 1e5, abs(p.v[0] - q.v[0]) > 1e-3 * max(1, abs(p.v[0])) else { continue }
            let all = names.enumerated().map { "$\($1)=\(Self.text(value + Double($0)))$" }
            let at = (all.count > 1 ? [all.dropLast().joined(separator: ", ")] : []) + all.suffix(1)
            return Mistake(.notEqual, "Not equal. Try \(at.joined(separator: " and ")): the value before is $\(Self.text(p.v[0]))$, and here it is $\(Self.text(q.v[0]))$.", weight: 0)
        }
        return nil
    }
}

extension Expr {
    /// The most digits behind a point.
    var decimalPlaces: Int {
        if case .decimal(_, let places) = self { return places }
        return children.map(\.decimalPlaces).max() ?? 0
    }
}

extension Expr {
    /// `-(x^{2}+4x-3)`
    fileprivate var isNegatedSum: Bool { if case .negative(.sum) = self { return true } else { return false } }
    /// Numerator and denominator; `x` is `\frac{x}{1}`.
    fileprivate var upperPart: Expr { if case .quotient(let a, _) = self { return a } else { return self } }
    fileprivate var lowerPart: Expr { inOneFraction.bottom }

    /// `\frac{x}{y}:\frac{x^{2}}{y^{3}}` as `xy^{3}` over `yx^{2}`, with nothing cancelled.
    var inOneFraction: (top: Expr, bottom: Expr) {
        func times(_ all: [Expr]) -> Expr { .times(all.filter { !$0.isOne }) }
        switch self {
        case .negative(let a):
            let parts = a.inOneFraction
            return (parts.top.negated, parts.bottom)
        case .quotient(let a, let b):
            let (p, q) = a.inOneFraction, (r, s) = b.inOneFraction
            return (times(p.factors + s.factors), times(q.factors + r.factors))
        case .product(let all):
            let parts = all.map(\.inOneFraction)
            return (times(parts.flatMap(\.top.factors)), times(parts.flatMap(\.bottom.factors)))
        default: return (self, .one)
        }
    }
}
