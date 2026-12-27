import Foundation

/// Slips in completing the square with letters: `x^{2}+2ax = b` as `(x+a)^{2} = b`.
extension EquationDiagnosis {
    /// `c(kx+p)^{2}` with a letter in p
    private struct LetteredSquare {
        let written: Expr, base: Expr, name: Expr, side: Int
        /// `2ckp` and `cp^{2}` in left minus right
        let middle: Fraction, added: Fraction
        /// p, and what it should be
        let shift: Fraction, wanted: Fraction
        /// Coefficients of 1 and x in the old line, brought to the same `x^{2}`
        let old: [Fraction]
        let scale: Fraction
        /// `(x+p)^{2}` with nothing in front
        let isPlain: Bool
    }

    func letteredSquares(_ search: Search) {
        guard let new = search.open, let old = form(search.left - search.right), let now = form(new.exprs[0] - new.exprs[1]), old.atoms.isSubset(of: now.atoms) else { return }
        let before = (search.left.terms + search.right.terms).map(\.unsigned.1)
        let all = new.exprs.enumerated().flatMap { side, e in e.terms.filter { !before.contains($0.unsigned.1) }.compactMap { letteredSquare($0, side, old, now) } }
        guard let first = all.first else { return }
        let correct = balanced(all, new, old)
        func note(_ hint: String, _ weight: Int = 9) { search.note(Mistake(.completingSquare, hint, weight: weight), 3, correct) }
        func shown(_ f: Fraction, _ square: LetteredSquare) -> (isNegative: Bool, Expr) { algebra.expr(square.side == 1 ? -f : f).unsigned }
        for square in all where square.shift != square.wanted {
            let middle = Expr.multiply([algebra.expr(square.side == 1 ? -square.middle : square.middle), square.name]), needed = Expr.multiply([algebra.expr(square.side == 1 ? -square.old[1] : square.old[1]), square.name])
            let hint = "multiplied out, \(square.written.inline) has the middle term \(tidy(middle).inline), not \(tidy(needed).inline)."
            if square.shift == -square.wanted { return note("Check the sign in the bracket: \(hint)") }
            return note(square.isPlain && square.middle == (try? algebra.add(square.old[1], square.old[1])) ? "Half of what stands in front of \(square.name.inline) belongs in the bracket: \(hint)" : "Check the bracket: \(hint)", 8)
        }
        guard let rest = parts(now, first.name)?[0], let gap = try? algebra.subtract(rest, first.old[0]), !gap.isZero, let total = try? all.map(\.added).reduce(Fraction(Poly()), algebra.add) else { return }
        // 2x^{2}+4ax = b \to (x+a)^{2} = b+a^{2}
        let kept = (search.left.terms + search.right.terms).filter { !$0.depends(on: first.name.name ?? "") && !$0.isZero }
        if all.count == 1, kept.count == 1, let share = first.scale.constant?.inverse, share.isInteger, !share.isOne, rest == parts(old, first.name)?[0] { return note("Divide every term by \(algebra.number(share).inline), also \(kept[0].unsigned.1.inline).") }
        let isMoved = !new.exprs[1 - first.side].isZero, (isNegative, size) = shown(first.added, first)
        let sum = "\(first.written.inline) \(isNegative ? "subtracts" : "adds") \(size.inline)"
        if let square = all.first(where: { $0.added == -gap }), let hint = alreadySquare(square.written, search) { return note(hint) }
        if let square = all.first(where: { $0.added == gap }) {
            let (isNegative, size) = shown(square.added, square), sum = "\(square.written.inline) \(isNegative ? "subtracts" : "adds") \(size.inline)"
            return note(isMoved ? "\(sum) on this side, so \(isNegative ? "subtract" : "add") \(size.inline) on the other side as well." : "\(sum) that was not there before. \(isNegative ? "Add" : "Subtract") it again to keep the balance.")
        }
        if gap == total {
            let sizes = all.map { shown($0.added, $0).1.inline }
            return note("Every square adds something: \(sizes.dropLast().joined(separator: ", ")) and \(sizes[sizes.count - 1]). \(isMoved ? "Add them on the other side as well." : "Subtract them again to keep the balance.")")
        }
        if gap == (try? algebra.add(total, total)) {
            return note(isMoved ? "\(all.count > 1 ? "The squares add something" : sum) on this side, so do the same on the other side, not the opposite." : "\(sum). \(isNegative ? "Add" : "Subtract") it to keep the balance, not once more the other way.")
        }
        guard all.count == 1, let taken = try? algebra.subtract(first.added, gap), case let (_, wrong) = shown(taken, first), wrong.terms.count == 1, !taken.isZero, taken.atoms.isSubset(of: first.added.atoms), let square = try? algebra.multiply(first.shift, first.shift) else { return }
        let inside = algebra.expr(first.shift).unsigned.1
        if taken == square || taken == -square, taken != first.added, taken != -first.added { return note("The \(algebra.expr(square).inline) from the bracket is multiplied by what stands in front. So balance \(size.inline), not \(wrong.inline).") }
        note("Balance the square of what stands in the bracket: \(Expr.power(inside, .two).inline), not \(wrong.inline).")
    }

    /// `(x+a)^{2} = b+a^{2}` for `x^{2}+2ax+a^{2} = b`: nothing was added.
    func alreadySquare(_ square: Expr, _ search: Search) -> String? {
        let terms = tidy(square).terms.compactMap { form($0) }
        for side in [search.left, search.right] {
            let whole = side.terms.filter { t in form(t).map(terms.contains) == true }
            if whole.count == terms.count { return "\(Expr.sum(whole).inline) already is \(square.inline), so nothing has to be added on the other side." }
        }
        return nil
    }

    /// The coefficients of 1, x and `x^{2}`
    private func parts(_ f: Fraction, _ x: Expr) -> [Fraction]? {
        let atom = algebra.atom(x)
        guard f.top.degree(in: atom) == 2, f.bottom.degree(in: atom) == 0 else { return nil }
        let all = f.top.coefficients(in: atom).compactMap { try? Fraction($0, f.bottom) }
        return all.count == 3 ? all : nil
    }

    private func letteredSquare(_ term: Expr, _ side: Int, _ old: Fraction, _ now: Fraction) -> LetteredSquare? {
        let (isNegative, size) = term.unsigned
        guard let k = size.factors.firstIndex(where: { if case .power(let u, .number(2)) = $0 { return u.terms.count > 1 } else { return false } }), case .power(let base, _) = size.factors[k], base.variables.count > 1,
              let front = form(.times(size.factors.enumerated().filter { $0.offset != k }.map(\.element))), let u = form(base) else { return nil }
        for name in base.variables.sorted().map(Expr.variable) {
            let atom = algebra.atom(name)
            guard u.top.degree(in: atom) == 1, u.bottom.degree(in: atom) == 0, front.top.degree(in: atom) == 0, let was = parts(old, name), let is_ = parts(now, name), !was[1].isZero,
                  case let inner = u.top.coefficients(in: atom).compactMap({ try? Fraction($0, u.bottom) }), inner.count == 2, let c = Optional(isNegative != (side == 1) ? -front : front),
                  let scale = try? algebra.divide(is_[2], was[2]), let half = try? algebra.multiply(c, inner[1]), let middle = try? algebra.multiply(half, algebra.add(inner[0], inner[0])), middle == is_[1],
                  let needed = try? algebra.multiply(was[1], scale), let rest = try? algebra.multiply(was[0], scale), let wanted = try? algebra.divide(needed, algebra.add(half, half)), let added = try? algebra.multiply(c, algebra.multiply(inner[0], inner[0])) else { continue }
            return .init(written: size, base: base, name: name, side: side, middle: middle, added: added, shift: inner[0], wanted: wanted, old: [rest, needed], scale: scale, isPlain: is_[2].constant?.isOne == true && inner[1].constant?.isOne == true)
        }
        return nil
    }

    /// The line with the right brackets, and what is left on the other side.
    private func balanced(_ all: [LetteredSquare], _ new: Chain, _ old: Fraction) -> Chain? {
        let home = all[0].side
        var side = new.exprs[home]
        for square in all where square.side == home && square.shift != square.wanted {
            let base = Expr.sum(square.base.terms.filter { $0.depends(on: square.name.name ?? "") } + [algebra.expr(square.wanted)])
            side = side.map { $0 == square.base ? base : $0 }
        }
        if new.exprs[1 - home].isZero { side = .sum(side.terms.filter { $0.contains { if case .power(let u, .number(2)) = $0 { return u.terms.count > 1 } else { return false } } }) }
        guard let a = form(side), let whole = try? algebra.multiply(old, all[0].scale), let rest = try? algebra.subtract(a, home == 1 ? -whole : whole) else { return nil }
        if new.exprs[1 - home].isZero {
            let shown = Expr.sum(side.terms + (rest.isZero ? [] : algebra.neat(algebra.expr(-rest)).terms))
            return home == 0 ? Chain(shown, new.relations[0], .zero) : Chain(.zero, new.relations[0], shown)
        }
        let other = algebra.neat(algebra.expr(rest))
        return home == 0 ? Chain(side, new.relations[0], other) : Chain(other, new.relations[0], side)
    }
}
