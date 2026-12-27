import Foundation

/// Slips in a step that changes both sides as a whole: squaring, taking the root of a square that was not written as one, dividing.
extension EquationDiagnosis {
    private func hasLetterRoot(_ e: Expr) -> Bool { e.contains { if case .root(let u, _) = $0 { return !u.variables.isEmpty } else { return false } } }

    /// `T^{2} = 4\pi^{2}\frac{g}{l}` for `T = 2\pi\sqrt{\frac{l}{g}}`: one side was squared the right way, and the other one was not. `\frac{T^{2}}{4\pi^{2}} = \frac{g}{l}` is the same slip after a division.
    func squaredSides(_ search: Search) {
        guard let new = search.open?.exprs, new.count == 2, search.relation == .equal, case let old = [search.left, search.right], old.contains(where: hasLetterRoot), !(old + new).contains(where: \.hasPlusMinus) else { return }
        var index = 2
        for e in old { e.visit { if case .root(let u, let n) = $0, !u.variables.isEmpty, let n = n.int, n > 2, n < 5 { index = n } } }
        let powers = old.map { form(.power($0, Expr(index))) }, isSquare = index == 2
        for (i, j) in [(0, 0), (1, 1), (0, 1), (1, 0)] {
            guard !old[i].variables.isEmpty, isSquare || !old[1 - i].variables.isEmpty, let whole = powers[i], !whole.isZero, let now = form(new[j]), let other = powers[1 - i], let factor = try? algebra.divide(now, whole), algebra.expr(factor).variables.isDisjoint(with: old[i].variables), let right = try? algebra.multiply(other, factor), let written = form(new[1 - j]), written != right else { continue }
            let was = old[1 - i], isPlain = factor.constant?.isOne == true, shown = algebra.neat(algebra.expr(right)), correct = j == 0 ? Chain(new[0], .equal, shown) : Chain(shown, .equal, new[1])
            if isPlain, isSquare, written == form(was) { return search.note(notSquared(was), 3, correct) }
            if right.constant == nil, let product = try? algebra.multiply(written, right), product.constant?.isOne == true {
                return search.note(Mistake(.invertedWrongFraction, "This side is upside down: it has to be \(shown.inline).", weight: 7), 3, correct)
            }
            if let found = worked(shown, new[1 - j])?.mistake, found.weight > 5, found.kind != .fractionScaling { return search.note(found, 3, correct) }
            guard isPlain else {
                if let (mistake, whole) = squaredFactor(old[i], now, index), written == other { return search.note(mistake, 3, j == 0 ? Chain(whole, .equal, new[1]) : Chain(new[0], .equal, whole)) }
                guard shown.terms.count == 1, new[1 - j].terms.count == 1, shown.variables == new[1 - j].variables else { continue }
                let (here, there) = j == 0 ? ("left", "right") : ("right", "left")
                return search.note(Mistake(.arithmetic, "With \(new[j].inline) on the \(here), it has to be \(shown.inline) on the \(there), not \(new[1 - j].inline).", weight: 5), 3, correct)
            }
            let hint = was.name == nil ? "\(isSquare ? "Square the whole side" : "Raise the whole side to the power $\(index)$"): $\\left(\(was.latex)\\right)^{\(index)}$ is \(shown.inline)." : "Both sides are \(isSquare ? "squared" : "raised to the power $\(index)$"), so it is \(shown.inline) on this side, not \(new[1 - j].inline)."
            return search.note(Mistake(.powerOfProduct, hint, weight: 6), 3, correct)
        }
    }

    /// `2x` for `2\sqrt{x}`: only the root was squared, and the factor in front of it was not.
    private func squaredFactor(_ side: Expr, _ now: Fraction, _ index: Int) -> (Mistake, Expr)? {
        var found: (Mistake, Expr)?
        side.visit {
            guard found == nil, case .root(let u, Expr(index)) = $0, let c = form(.quotient(side, $0)), !c.isZero, c.constant?.isOne != true, let undone = form(.multiply([algebra.expr(c), u])), undone == now, let whole = form(.power(side, Expr(index))) else { return }
            let shown = algebra.neat(algebra.expr(whole))
            found = (Self.squaredFactor(algebra.neat(algebra.expr(c)), side, shown, index), shown)
        }
        return found
    }

    /// Says that the factor `c` in front of a root needs the power as well.
    static func squaredFactor(_ c: Expr, _ side: Expr, _ whole: Expr, _ index: Int) -> Mistake {
        let below = c.rational.flatMap { $0.inverse }.flatMap { $0.isInteger ? Expr($0) : nil }
        let part = below.map { "the denominator \($0.inline)" } ?? "the factor \(c.inline)", other = below.map { "multiply by \($0.inline)" } ?? "divide by \(c.inline)"
        let start = index == 2 ? "Square \(part) as well" : "Raise \(part) to the power $\(index)$ as well"
        return Mistake(.powerOfProduct, "\(start): \(Expr.power(side, Expr(index)).inline) is \(whole.inline). Or \(other) first.", weight: 7)
    }

    private func notSquared(_ side: Expr) -> Mistake { Mistake(.oneSided, "Only one side is squared here. Square both sides, also \(side.inline).", weight: 8) }

    /// `x-5 = \pm 3` for `(x-4)^{2} = 9`
    func rootedSides(_ search: Search) {
        guard let new = search.open?.exprs, new.count == 2, search.relation == .equal, new[1].hasPlusMinus, !new[0].variables.isEmpty else { return }
        for (square, other) in [(search.left, search.right), (search.right, search.left)] {
            guard case .power(let u, .two) = square, other.variables.isEmpty, u.variables == new[0].variables, let base = form(u), let now = form(new[0]), base != now, base != -now, form(.power(new[1].branch(1), .two)) == form(other) else { continue }
            if let c = factor(from: new[0], to: u), let turned = c.inverse, c.isInteger || turned.isInteger {
                let n = Expr(c.isInteger ? c.magnitude : turned.magnitude), (verb, done) = c.isInteger ? ("Divide", "divided") : ("Multiply", "multiplied")
                let hint = "\(new[0].inline) is \(u.inline) \(done) by \(n.inline). \(verb) the other side by \(n.inline) as well."
                return search.note(Mistake(.oneSided, hint, weight: 7), 3, Chain(new[0], .equal, tidy(c.isInteger ? .quotient(new[1], n) : .multiply([n, new[1]]))))
            }
            return search.note(Mistake(.wrongInverse, "The square belongs to all of \(u.inline). So \(u.inline) stands on this side, not \(new[0].inline).", weight: 7), 3, Chain(u, .equal, new[1]))
        }
    }

    /// `T = 4\pi^{2}\frac{l}{g}` for `T = 2\pi\sqrt{\frac{l}{g}}`
    func squaredOne(_ left: Expr, _ old: Expr, _ new: Expr) -> Found? {
        guard hasLetterRoot(old), !old.hasPlusMinus, !hasLetterRoot(new), form(.power(old, 2)) == form(new) else { return nil }
        return Found(mistake: notSquared(left), right: Chain(.power(left, 2), .equal, new))
    }

    /// `x+y = 9` for `x^{2}+2xy+y^{2} = 9`, which is `(x+y)^{2} = 9`
    func hiddenSquare(_ left: Expr, _ right: Expr, _ target: Target) -> Found? {
        guard left.terms.count > 2, left.terms.count < 7, right.terms.count < 3, let whole = form(left), case .relation(let new) = target, new.isEquation, new.exprs.count == 2 else { return nil }
        for u in new.exprs where u.terms.count == 2 && !u.variables.isEmpty && !u.hasPlusMinus {
            let turned = Expr.total([u.terms[0], u.terms[1].negated])
            for (base, isSame) in [(u, true), (turned, false)] where form(.power(base, 2)) == whole {
                let start = "\(left.inline) is \(Expr.power(base, 2).inline)"
                if isSame, let found = explain(Chain(.power(base, 2), .equal, right), target), found.mistake.weight > 5 { return Found(mistake: Mistake(found.mistake.kind, start + ". " + found.mistake.hint, weight: found.mistake.weight), right: found.right) }
                if !isSame, new.exprs[1].isZero && right.isZero || form(.power(new.exprs[1].branch(1), 2)) == form(right) {
                    return Found(mistake: Mistake(.wrongSign, start + ". Check the sign in the bracket.", weight: 7), right: Chain(base, .equal, new.exprs[1]))
                }
            }
        }
        return nil
    }

    /// `x+2 = 0` for `4x+8 = 4`, and `\frac{x^{2}}{4}+\frac{y^{2}}{9} = 1` for `4x^{2}+9y^{2} = 36`
    func dividedSides(_ search: Search) {
        guard let new = search.open?.exprs, new.count == 2, search.relation == .equal else { return }
        for (old, other, now, rest) in [(search.left, search.right, new[0], new[1]), (search.right, search.left, new[1], new[0])] {
            guard let c = other.rational, !c.isZero, !c.isOne, !old.variables.isEmpty, let value = rest.rational else { continue }
            let isLeft = old == search.left
            func line(_ side: Expr) -> Chain { isLeft ? Chain(side, .equal, .one) : Chain(.one, .equal, side) }
            if value.isZero, factor(from: now, to: old) == c { return search.note(Mistake(.arithmetic, "\(other.inline) divided by \(other.inline) is $1$, not $0$.", weight: 7), 3, line(now)) }
            // Only terms that were turned over: \frac{x^{2}}{4} for \frac{4x^{2}}{36}
            guard value.isOne, old.terms.count > 1, now.terms.count == old.terms.count, let f = form(old), let g = form(now), f.isPolynomial, g.isPolynomial, Set(f.top.terms.keys) == Set(g.top.terms.keys) else { continue }
            let wrong = old.terms.filter { t in form(t).map { t in t.top.terms.count == 1 && t.top.leading.value.divided(by: c) == g.top.terms[t.top.leading.key] } != true }
            guard wrong.allSatisfy({ t in form(t).map { t in t.top.leading.value.magnitude != .one && t.top.leading.value.inverse == g.top.terms[t.top.leading.key] } ?? false }), let t = wrong.first, let a = form(t), let wrong = g.top.terms[a.top.leading.key] else { continue }
            let whole = Expr.quotient(t.unsigned.1, other)
            return search.note(Mistake(.partOfSideDivided, "Divide every term by \(other.inline): \(whole.inline) is \(tidy(whole).inline), not \(algebra.expr(Poly(a.top.leading.key, wrong.magnitude)).inline).", weight: 7), 3, line(.total(old.terms.map { tidy(.quotient($0, other)) })))
        }
    }

    /// `x = \frac{c}{a-b}` for `ax+bx = c`: one half of the fraction is right.
    func wrongFraction(_ search: Search) {
        guard let name = search.name, search.values.count == 1, case .quotient(let above, let below) = search.values[0], !above.depends(on: name), !below.depends(on: name), below.terms.count > 1, let path = Isolation(search.left, search.right, for: name, algebra), let last = path.steps.last,
              let right = path.rights.last.flatMap(form), right.bottom.terms.count > 1, let n = form(above), let d = form(below), n.isPolynomial, d.isPolynomial else { return }
        let (p, q) = (Fraction(right.top), Fraction(right.bottom)), x = Expr.variable(name)
        for (top, bottom) in [(p, q), (-p, -q)] {
            let inner = Self.plusFirst(algebra.expr(bottom).terms), correct = Chain(x, .equal, .quotient(n == top ? above : algebra.expr(top), d == bottom ? below : inner))
            if n == top, d != bottom, d != -bottom {
                // \frac{1}{c} = \frac{1}{a}+\frac{1}{b}
                if case .quotient(let one, let c) = last.before, c.depends(on: name) {
                    guard one.isOne, path.steps.count == 1, path.start.terms.count > 1 else { return }
                    return search.note(Mistake(.addedFractions, "Put \(path.start.inline) over one denominator again: the numerator is \(inner.inline), not \(below.inline).", weight: 7), 0, correct)
                }
                let both = [search.left, search.right].first { $0.terms.filter { $0.depends(on: name) }.count > 1 }.map { Expr.sum($0.terms.filter { $0.depends(on: name) }) }
                let isBeside = [search.left, search.right].filter { $0.depends(on: name) }.count > 1, isPlain = path.steps.count == 1 && !isBeside
                let start = !isBeside && both != nil ? "Take \(x.inline) out: \(both!.inline) is \(Expr.multiply([inner, x]).inline)" : "\(isPlain ? "" : "With all terms with \(x.inline) on one side, ")\(last.after.inline) is multiplied by \(inner.inline)"
                return search.note(Mistake(.wrongInverse, "\(start). So divide by \(inner.inline), not by \(below.inline).", weight: 7), 0, correct)
            }
            guard d == bottom, n != top, n != -top else { continue }
            let isMultiple = (try? algebra.divide(n, top))?.constant != nil
            if let best = search.best?.mistake, best.weight > 5, best.kind != .fractionScaling, !isMultiple { return }
            let turned = top.top.terms.filter { n.top.terms[$0.key] == -$0.value }
            if !isMultiple, turned.count == 1, let t = turned.first, n.top.terms.count == top.top.terms.count, top.top.terms.allSatisfy({ n.top.terms[$0.key]?.magnitude == $0.value.magnitude }) {
                return search.note(Mistake(.wrongSign, "The denominator is right. Check the sign of \(algebra.expr(Poly(t.key, t.value.magnitude)).inline) in the numerator.", weight: 6), 3, correct)
            }
            return search.note(Mistake(.arithmetic, isMultiple ? "The denominator is right, but \(algebra.expr(top).inline) belongs above it, not \(above.inline)." : "The denominator is right. Check the numerator.", weight: isMultiple ? 7 : 5), isMultiple ? 0 : 4, correct)
        }
    }

    /// `x = \frac{b}{a}-1` for `ax = b+x`: nothing explains it, but the letter stands in two terms that have to be put together first.
    func collected(_ search: Search) -> Found? {
        guard search.relation == .equal, let name = search.name, search.values.count == 1, case let x = Expr.variable(name), search.left.variables.union(search.right.variables).count > 1 else { return nil }
        let all = search.left.terms + search.right.terms.map(\.negated), mine = all.filter { $0.depends(on: name) }, others = all.filter { !$0.depends(on: name) }
        let shares = mine.compactMap { form(.quotient($0, x)).map(algebra.expr) }
        guard mine.count > 1, !others.isEmpty, shares.count == mine.count, shares.allSatisfy({ !$0.depends(on: name) }), let sum = form(.total(shares)), !sum.isZero, sum.constant == nil else { return nil }
        let inner = Self.plusFirst(algebra.expr(sum).terms), shown = Expr.sum(mine)
        return Found(mistake: Mistake(.wrongInverse, "Bring all terms with \(x.inline) to one side and take \(x.inline) out: \(shown.inline) is \(Expr.multiply([inner, x]).inline).", weight: 4), right: Chain(x, .equal, tidy(.quotient(.total(others.map(\.negated)), inner))))
    }

    /// `\sin\alpha = \frac{n_{1}\sin\beta}{n_{2}}` for `n_{1}\sin\alpha = n_{2}\sin\beta`: all factors are there, but one or two of them on the wrong side of the fraction bar.
    func turnedFactors(_ search: Search) {
        typealias Factors = (front: Rational, powers: [Int: Int])
        func factors(_ e: Expr) -> Factors? {
            guard let f = form(e), let (above, c) = f.top.terms.first, let (below, d) = f.bottom.terms.first, f.top.terms.count == 1, f.bottom.terms.count == 1, let front = c.divided(by: d) else { return nil }
            return (front, Dictionary(above.powers.map { ($0.atom, $0.power) } + below.powers.map { ($0.atom, -$0.power) }, uniquingKeysWith: +))
        }
        guard search.relation == .equal, let new = search.open?.exprs ?? search.name.map({ [.variable($0)] + search.values }), new.count == 2, let u = factors(new[0]), let v = factors(new[1]), u.front.isOne, u.powers.count == 1, let (x, n) = u.powers.first, n > 0,
              let left = factors(search.left), let right = factors(search.right) else { return }
        // The side that has more of u, or has it above the line, and the other one
        let isLeft = left.powers[x] ?? 0 > right.powers[x] ?? 0, (own, other) = isLeft ? (left, right) : (right, left), (ownSide, otherSide) = isLeft ? (search.left, search.right) : (search.right, search.left)
        let correct = other.powers.merging(own.powers.mapValues(-)) { $0 + $1 }.filter { $0.key != x && $0.value != 0 }
        guard (own.powers[x] ?? 0) - (other.powers[x] ?? 0) == n, other.front.divided(by: own.front) == v.front else { return }
        // Then u stands beside the other factors of its own side.
        let isPlain = own.powers[x] == n, turned = correct.keys.filter { v.powers[$0] == -correct[$0]! }.sorted()
        guard correct.count == v.powers.count, !turned.isEmpty, turned.count < 3 || turned.count == correct.count, correct.allSatisfy({ v.powers[$0.key].map(abs) == abs($0.value) }) else { return }
        let line = Chain(new[0], .equal, tidy(.quotient(.multiply([new[0], otherSide]), ownSide)))
        if turned.count > 2 { return search.note(Mistake(.invertedWrongFraction, "This side is upside down: check which factors belong in the denominator.", weight: 7), 0, line) }
        let hints = turned.map { atom -> String in
            let f = algebra.expr(Poly(Monomial(atom: atom, power: abs(correct[atom]!)), .one)).inline
            guard isPlain, let power = own.powers[atom], other.powers[atom] == nil else { return "\(f) \(isPlain && own.powers[atom] == nil ? "stays" : "belongs") in the \(correct[atom]! > 0 ? "numerator" : "denominator")." }
            return "\(new[0].inline) is \(power > 0 ? "multiplied" : "divided") by \(f), so \(power > 0 ? "divide" : "multiply") both sides by \(f)."
        }
        search.note(Mistake(.wrongInverse, (hints.filter { $0.contains("both sides") } + hints.filter { !$0.contains("both sides") }).joined(separator: " "), weight: 7), 0, line)
    }

    /// `s = \frac{v-u^{2}}{2a}` for `v^{2} = u^{2}+2as`
    func lostPower(_ search: Search) {
        guard let name = search.name, search.values.count == 1, let value = form(search.values[0].branch(1)), let path = Isolation(search.left, search.right, for: name, algebra), let right = path.rights.last?.branch(1), right.size(limit: 40) < 40 else { return }
        var powers: [Expr] = []
        right.visit { if case .power(let u, let n) = $0, u.name != nil, n.int ?? 0 > 1, !powers.contains($0) { powers.append($0) } }
        for case .power(let u, let n) in powers.prefix(5) where form(right.replacing(part: .power(u, n), with: u)) == value {
            return search.note(Mistake(.missingTerm, "It is \(Expr.power(u, n).inline), not \(u.inline): the power got lost.", weight: 7), 0, Chain(.variable(name), .equal, answer(path, search)))
        }
    }
}
