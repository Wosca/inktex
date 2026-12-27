import Foundation

/// Slips in completing the square: `x^{2}+6x+5 = 0` as `(x+3)^{2}+5 = 0`.
extension EquationDiagnosis {
    /// `c(x+p)^{2}`
    private struct Square {
        let factor: Rational, name: String, shift: Rational
        /// Where it stands.
        let side: Int, term: Int
        let written: Expr
        /// What stands inside.
        let base: Expr
        /// The number in front of `x` in there.
        let slope: Rational

        /// The number that it adds to `c\cdot x^{2}+\ldots`
        var added: Rational { factor * shift * shift }
        /// The same as it looks on its own side.
        var shown: Rational { side == 1 ? -added : added }
    }

    func squares(_ search: Search) {
        guard let new = search.open, let old = form(search.left - search.right), old.isPolynomial, let now = form(new.exprs[0] - new.exprs[1]), now.isPolynomial else { return }
        let all = squares(in: new.exprs)
        // Something that was a square before needs no completing.
        let before = squares(in: [search.left, search.right])
        guard !all.isEmpty, Set(all.map(\.name)).count == all.count, before.isEmpty else { return }
        guard let first = all.first, let scale = ratio(old.top, now.top, first.name) else { return }
        var right: [Rational] = []
        for square in all {
            let atom = algebra.atom(.variable(square.name)), c = old.top.coefficients(in: atom), n = now.top.coefficients(in: atom)
            guard c.count == 3, n.count == 3, let b = c[1].constant.map({ $0 * scale }), !b.isZero, let lead = c[2].constant.map({ $0 * scale }), lead == n[2].constant, let should = b.divided(by: Rational(2) * square.factor) else { return }
            right.append(should)
        }
        if !scale.isOne, all.count == 1, let start = firstTerm(first, old.top, new) { return search.note(start.mistake, 3, start.right) }
        let correct = arranged(all, right, old.top.scaled(by: scale), new)
        func note(_ hint: String, _ weight: Int = 9) { search.note(Mistake(.completingSquare, hint, weight: weight), 3, correct) }
        for (square, should) in zip(all, right) where square.shift != should {
            let x = Expr.variable(square.name), half = "Half of the number in front of \(x.inline) belongs in the bracket"
            let middle = algebra.expr(Poly(Monomial(atom: algebra.atom(x), power: 1), Rational(2) * square.factor * square.shift)), needed = algebra.expr(Poly(Monomial(atom: algebra.atom(x), power: 1), Rational(2) * square.factor * should))
            if square.shift == -should { return note("Check the sign in the bracket: multiplied out, \(square.written.inline) has the middle term \(middle.inline), not \(needed.inline).") }
            if square.shift == should * Rational(2), square.factor.isOne { return note("\(half). Multiplied out, \(square.written.inline) has the middle term \(middle.inline), not \(needed.inline).") }
            return note("Multiply \(square.written.inline) out to check: the middle term is \(middle.inline), but \(scale.isOne ? "the line above has" : "it has to be") \(needed.inline).", 8)
        }
        // The brackets are right, so it is about the numbers outside.
        guard let is_ = now.top.terms[.one] ?? Optional(.zero), let was = Optional((old.top.terms[.one] ?? .zero) * scale), now.top - Poly(is_) == old.top.scaled(by: scale) - Poly(was) else { return }
        // 2x^{2}-12x+10 = 0 \to (x-3)^{2} = 9-10
        let kept = (search.left.terms + search.right.terms).filter { $0.variables.isEmpty && !$0.isZero }
        if !scale.isOne, kept.count == 1, let c = kept[0].rational, let share = scale.inverse, is_ == old.top.terms[.one] {
            return note("\(share.top.isOne ? "Multiply" : "Divide") every term by \(algebra.number(share.top.isOne ? scale : share).inline), also \(algebra.number(c.magnitude).inline).")
        }
        let gap = is_ - was, total = all.map(\.added).reduce(.zero, +)
        guard !gap.isZero else { return }
        // On which side the rest stands
        let hasNumber = new.exprs[first.side].terms.contains { $0.variables.isEmpty && !$0.isZero }, isMoved = !new.exprs[1 - first.side].isZero && !hasNumber
        func fix(_ square: Square) -> String {
            let n = algebra.number(square.shown.magnitude).inline, isNegative = square.shown.isNegative, sum = "\(square.written.inline) \(isNegative ? "subtracts" : "adds") \(n)"
            if isMoved { return "\(sum) on this side, so \(isNegative ? "subtract" : "add") \(n) on the other side as well." }
            return "\(sum) that was not there before. \(isNegative ? "Add" : "Subtract") it again to keep the balance."
        }
        for square in all where gap == square.added { return note(fix(square)) }
        if let square = all.first(where: { gap == -$0.added }), let hint = alreadySquare(square.written, search) { return note(hint) }
        if gap == total {
            let numbers = all.map { algebra.number($0.shown.magnitude).inline }
            return note("Every square adds a number: \(numbers.dropLast().joined(separator: ", ")) and \(numbers[numbers.count - 1]). \(isMoved ? "Add them on the other side as well." : "Subtract them again to keep the balance.")")
        }
        if is_ - total == total - was { return note("\(first.written.inline) \(first.shown.isNegative ? "subtracts" : "adds") \(algebra.number(first.shown.magnitude).inline). Check the sign of the number outside the bracket.") }
        guard all.count == 1 || gap == total * Rational(2) else { return note("The numbers do not balance: every square that you complete adds its number, and the other side needs all of them as well.", 7) }
        let n = algebra.number(first.shown.magnitude), p = algebra.number(first.shift.magnitude), taken: Rational = first.added - gap
        if gap == total * Rational(2) {
            return note(isMoved ? (all.count > 1 ? "The squares add numbers on this side" : "\(first.written.inline) \(first.shown.isNegative ? "subtracts" : "adds") \(n.inline) on this side") + ", so do the same on the other side, not the opposite." : "\(first.written.inline) already \(first.shown.isNegative ? "subtracts" : "adds") \(n.inline). \(first.shown.isNegative ? "Add" : "Subtract") it to keep the balance, not once more the other way.")
        }
        let square = first.shift * first.shift, c = algebra.number(first.factor)
        if !first.factor.isOne, taken == square { return note("The \(algebra.number(square).inline) in the bracket is multiplied by the \(c.inline) in front. So balance \(Expr.multiply([c, algebra.number(square)]).inline), not \(algebra.number(square).inline).") }
        if taken.magnitude == first.shift.magnitude || taken.magnitude == (first.shift * Rational(2)).magnitude || taken.magnitude == (first.shift * first.factor * Rational(2)).magnitude {
            return note("Balance the square of the number in the bracket: \(Expr.power(p, .two).inline)\(first.factor.isOne ? "" : " times \(c.inline)"), not \(algebra.number(taken.magnitude).inline).")
        }
        if is_ == -was, isMoved, let t = (search.left.terms + search.right.terms).first(where: { $0.variables.isEmpty && !$0.isZero }) { return note(Self.signHint(t.unsigned.1)) }
        note("The bracket is right, but the numbers do not balance. \(first.written.inline) \(first.shown.isNegative ? "subtracts" : "adds") \(n.inline).", 6)
    }

    private func ratio(_ old: Poly, _ new: Poly, _ name: String) -> Rational? {
        let atom = algebra.atom(.variable(name)), square = Monomial(atom: atom, power: 2)
        guard let a = old.terms[square], let b = new.terms[square] else { return nil }
        return b.divided(by: a)
    }

    /// `x^{2}+1 = 4x^{2}+9` for `(x+1)^{2} = (2x-3)^{2}`: both middle terms are missing.
    func bothSquares(_ search: Search) {
        guard let new = search.open else { return }
        let sides = [search.left, search.right]
        for (side, written) in zip(sides, new.exprs) {
            guard case .power(let base, .number(2)) = side, base.terms.count == 2, let f = form(written) else { return }
            let (a, b) = (Expr.power(base.terms[0], .two), Expr.power(base.terms[1].unsigned.1, .two))
            guard f == form(a + b) || f == form(a - b) else { return }
        }
        search.note(Mistake(.crossTerm, "Squaring a sum gives a middle term: \(search.left.inline) is \(tidy(search.left).inline).", weight: 7), 3, Chain(tidy(search.left), new.relations[0], tidy(search.right)))
    }

    private func squares(in sides: [Expr]) -> [Square] {
        sides.enumerated().flatMap { side, e in
            e.terms.enumerated().compactMap { term, t -> Square? in
                let (isNegative, size) = t.unsigned
                guard let k = size.factors.firstIndex(where: { if case .power(let u, let n) = $0 { return n.int == 2 && u.terms.count > 1 } else { return false } }), case .power(let base, _) = size.factors[k],
                      let front = form(.times(size.factors.enumerated().filter { $0.offset != k }.map(\.element)))?.constant, let x = base.variables.first, base.variables.count == 1,
                      let c = form(base)?.top.coefficients(in: algebra.atom(.variable(x))).map(\.constant), form(base)?.isPolynomial == true, c.count == 2, let b = c[0], let a = c[1], let shift = b.divided(by: a) else { return nil }
                let factor = front * a * a * (isNegative != (side == 1) ? Rational(-1) : .one)
                return Square(factor: factor, name: x, shift: shift, side: side, term: term, written: t, base: base, slope: a)
            }
        }
    }

    /// `(4x+5)^{2} = 0` for `4x^{2}+20x+25 = 0`, where the bracket starts with `2x`
    private func firstTerm(_ square: Square, _ old: Poly, _ new: Chain) -> EquationDiagnosis.Found? {
        let x = Expr.variable(square.name), c = old.coefficients(in: algebra.atom(x)).map(\.constant)
        guard c.count == 3, let lead = c[2], let b = c[1], let root = lead.root(2), !root.isOne, square.factor == square.slope * square.slope, square.slope != root, let shift = b.divided(by: Rational(2) * lead), shift != square.shift else { return nil }
        func term(_ n: Rational) -> String { algebra.expr(Poly(Monomial(atom: algebra.atom(x), power: 2), n)).inline }
        let right = Square(factor: lead, name: square.name, shift: square.shift, side: square.side, term: square.term, written: square.written, base: square.base, slope: root)
        return Found(mistake: Mistake(.completingSquare, "Check the first term: \(square.written.inline) starts with \(term(square.factor)), but the line above has \(term(lead)).", weight: 9), right: arranged([right], [shift], old, new))
    }

    /// The line with the right brackets, and the right number where the student has one.
    private func arranged(_ all: [Square], _ shifts: [Rational], _ old: Poly, _ new: Chain) -> Chain? {
        var sides = new.exprs.map(\.terms), rest = old
        for (square, shift) in zip(all, shifts) {
            let x = Expr.variable(square.name), sign: Rational = square.side == 1 ? Rational(-1) : .one, c = square.factor * sign
            // 3x-2 is written like the bracket 3x-4 that was there.
            let a = square.slope, bracket = Expr.power(algebra.expr((Poly(atom: algebra.atom(x)) + Poly(shift)).scaled(by: a)), .two)
            if square.shift != shift, let c = c.divided(by: a * a) { sides[square.side][square.term] = c.isOne ? bracket : c == Rational(-1) ? .negative(bracket) : .multiply([algebra.number(c), bracket]) }
            guard let whole = form(sides[square.side][square.term])?.top else { return nil }
            rest = rest - whole.scaled(by: sign)
        }
        guard rest.constant != nil || !rest.terms.isEmpty else { return nil }
        // Terms with other letters stay where they are.
        let home = all[0].side, away = 1 - home, sign: Rational = home == 1 ? Rational(-1) : .one
        for (side, terms) in sides.enumerated() {
            for (k, term) in terms.enumerated() where !term.variables.isEmpty && !all.contains(where: { $0.side == side && $0.term == k }) {
                guard let f = form(term)?.top else { return nil }
                rest = rest - f.scaled(by: side == 1 ? Rational(-1) : .one)
            }
        }
        guard let number = rest.constant else { return nil }
        for side in [0, 1] { sides[side].removeAll { $0.variables.isEmpty } }
        if new.exprs[away].isZero { sides[home] += number.isZero ? [] : [algebra.number(number * sign)] } else if !number.isZero { sides[away].append(algebra.number(-number * sign)) }
        return Chain(.total(sides[0]), new.relations[0], .total(sides[1]))
    }
}
