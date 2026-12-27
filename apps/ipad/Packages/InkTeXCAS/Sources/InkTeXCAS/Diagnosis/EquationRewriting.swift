import Foundation

/// Slips on the way to one letter, and in working out what a right step leaves to be calculated.
extension EquationDiagnosis {
    // MARK: On the way to a letter

    func isolate(_ search: Search) {
        if let name = search.name {
            if let path = Isolation(search.left, search.right, for: name, algebra) { follow(path, name, search) }
        } else if let new = search.open {
            let names = new.variables.intersection(search.left.variables.union(search.right.variables)).sorted()
            for name in names.prefix(5) where budget.check() {
                if let path = Isolation(search.left, search.right, for: name, algebra) { follow(path, name, search) }
            }
        }
    }

    /// The value of the letter in a formula, written like the one that the student has.
    func answer(_ path: Isolation, _ search: Search) -> Expr {
        let all = path.rights, right = all[all.count - 1], isFree = right.hasPlusMinus && !right.variables.isEmpty && !search.values.contains(where: \.hasPlusMinus)
        let value = isFree ? right.branch(1) : right
        // 10^{x+1} and not 10\cdot 2^{x}\cdot 5^{x}
        if case .power(let base, let n) = value, base.variables.isEmpty, n.terms.count > 1, !n.variables.isEmpty { return value }
        guard search.values.count == 1, !value.variables.isEmpty || value.hasLogarithm else { return algebra.solved(value) }
        // \frac{F-32}{1.8} rather than \frac{5}{9}(F-32)
        if value.hasDecimals, value.terms.count == 1, case let (short, plain) = (value.neat, algebra.solved(value)), !plain.hasDecimals, short.hasDecimals, short.size(limit: 40) <= plain.size(limit: 40) { return short }
        return resigned(search.values[0], as: value) ?? mended(value, like: search.values[0], isFormula: true) ?? algebra.solved(value)
    }

    /// Makes one slip after the other and goes on right from there, to see whether it ends in the line that was written.
    private func follow(_ path: Isolation, _ name: String, _ search: Search) {
        let rights = path.rights, lefts = path.lefts, count = path.steps.count
        func line(_ j: Int, from k: Int = 0, after mistake: Mistake? = nil) -> Chain? {
            guard let new = search.open else {
                return Chain(.variable(name), search.relation, turned(rights[count], search, after: mistake) ?? answer(path, search))
            }
            if rights[j].hasPlusMinus {
                if factor(from: lefts[j], to: new.exprs[0]) == .one { return Chain([new.sides[0], Side(algebra.neat(rights[j]))], new.relations) }
                return rights[k].hasPlusMinus ? nil : Chain(lefts[k], new.relations[0], algebra.neat(rights[k]))
            }
            // 2x = -1 for 4x = -1, not 4x = -2
            if k > 0, mistake?.kind == .signOnMoving, let i = (k - 1...j).last(where: { form(rights[$0]) == form(new.exprs[1]) }), let found = shaped((lefts[i], rights[i]), search, after: mistake) { return found }
            return shaped((lefts[j], rights[j]), search, after: mistake)
        }
        // t = \frac{\ln 0.8}{0.1}: everything up to \ln 0.8 was right.
        let reached = search.values.count != 1 ? nil : (0..<count).last { j in rights[j].hasLogarithm && search.values[0].contains { form($0) == form(rights[j]) } }
        for (k, step) in path.steps.enumerated() where k >= reached ?? 0 {
            for (wrong, mistake) in step.slips(rights[k]) {
                // 2 is both the root and the half of 4.
                guard mistake.weight + 3 > search.score, budget.check(), !covers(rights[k + 1], [wrong]) else { continue }
                var value = wrong
                for j in (k + 1)...count {
                    if let likeness = fits(lefts[j], value, search, isLast: j == count) {
                        if likeness == 1, isUndone(lefts[j], value, mistake, search) { break }
                        // x-10 = 3 for \frac{x-2}{5} = 3: the 2 has not moved at all.
                        if likeness == 0, mistake.kind == .signOnMoving, k > 0, case .quotient = path.steps[0].before, let new = search.open?.exprs, new.contains(where: { $0.depends(on: name) && $0.terms.contains { !$0.depends(on: name) } }), new.allSatisfy({ !$0.isZero }), !new.contains(where: { $0.terms.contains { mistake.hint == Self.signHint($0.unsigned.1) } }) { break }
                        let whole = squared(step, rights[k], mistake, search), isApart = whole.map { !$0.isShared } ?? false
                        // ax-cx = b from ax+b = cx is about the sign of b, not about the order of ax and cx.
                        let isTurned = mistake.kind == .wrongSign && search.open?.exprs[0].depends(on: name) == false
                        // y = 10-6 for 6+4y = 10 has the right sign.
                        let isElsewhere = mistake.kind == .signOnMoving && search.values.first.map { $0.variables.isEmpty && $0.contains { $0.terms.count > 1 } && !$0.hasPlusMinus } == true && !rights[count].hasPlusMinus && resigned(search.values[0], as: rights[count]) == nil
                        // -3x = -9 \to 3x = -9
                        var shown = placed(mistake, search)
                        // 3(x-2)^{2} = 27 \to (3x-6)^{2} = 27
                        if mistake.kind == .rootOfProduct, let new = search.open, case .power(let base, _) = new.exprs[0], case .power(let u, _) = step.after, let c = factor(from: u, to: base), form(new.exprs[1]) == form(rights[k]) {
                            let slip = Mistake(.powerOfProduct, "The power belongs to \(u.inline) only, not to the \(algebra.number(c).inline) in front.", weight: 8)
                            search.note(slip, 3, Chain(step.after, search.relation, algebra.neat(rights[k + 1])))
                            break
                        }
                        if mistake.kind == .wrongSign, let m = search.open?.exprs[0], form(m) == form(step.before.negated) { shown.hint = "If \(step.before.inline) becomes \(m.inline), the other side changes its sign as well." }
                        search.note(shown, (likeness == 0 ? -3 : likeness) - (isApart ? 1 : 0) - (isTurned ? 2 : 0) - (isElsewhere ? 3 : 0), isApart ? line(j, from: k + 1) : whole?.line ?? line(j, from: k + 1, after: mistake))
                        break
                    }
                    if j < count { value = path.steps[j].undo(value) }
                }
            }
        }
        guard search.open == nil else { return }
        // x = (y+3)^{2} for y = \sqrt{x-3}
        for k in 0..<max(0, count - 1) where search.score < 6 && budget.check() {
            var value = path.steps[k].undo(path.steps[k + 1].undo(rights[k]))
            guard !covers(rights[k + 2], [value]) else { continue }
            let mistake = Mistake(.wrongInverse, "Work from the outside in: \(Self.equation(lefts[k + 1], algebra.neat(rights[k + 1]))) comes first, then the next step.", weight: 5)
            for j in (k + 2)...count {
                if let likeness = fits(lefts[j], value, search, isLast: j == count) { search.note(mistake, likeness == 0 ? -3 : likeness, line(j, from: k + 1, after: mistake)); break }
                if j < count { value = path.steps[j].undo(value) }
            }
        }
        let right = rights[count]
        if search.values.count == 1, let mistake = needless(search.values[0], path) { search.note(mistake, 2, line(count)) }
        wrongDivisor(path, right, search)
        // x+3 = \pm 5 \to x = \pm 2
        if right.hasPlusMinus {
            let (a, b) = (right.branch(1), right.branch(-1))
            if let k = rights.firstIndex(where: \.hasPlusMinus), k < count, !isSame(a, b.negated), !covers(right, search.values),
               [a, b].contains(where: { covers(.multiply([.plusMinus, $0]), search.values) }) {
                search.note(Mistake(.missingPlusMinus, "The $\\pm$ belongs to \(algebra.neat(rights[k].branch(1)).inline) alone. Start from $\(lefts[k].latex)=\\pm \(algebra.neat(rights[k].branch(1)).latex)$ and work out both cases.", weight: 7), 2, line(count))
            }
        }
        // Everything is right up to the calculation at the end.
        guard search.score < 5 else { return }
        if right.hasPlusMinus, isSame(right.branch(1), right.branch(-1).negated) {
            // x^{2} = 2 \to x = \pm 1.5
            let all = search.values.flatMap { $0.hasPlusMinus ? [$0.branch(1), $0.branch(-1)] : [$0] }
            if all.count == 2, isSame(all[0], all[1].negated), let found = worked(tidy(right.branch(1)), all[0].unsigned.1, isAnswer: true) { return search.note(found.mistake, 1, line(count)) }
        }
        guard search.values.count == 1 else { return }
        defer { if search.score < 3, !right.variables.isEmpty { search.note(putBack(name, search), 1, line(count)) } }
        let value = search.values[0], branches = right.hasPlusMinus ? [right.branch(1), right.branch(-1)] : [right]
        guard !value.hasPlusMinus else { return }
        for branch in branches {
            guard count > 0 || !branch.variables.isEmpty, let found = worked(branch, value, isAnswer: value.variables.isEmpty), found.mistake.kind != .unlikeTerms || value.variables.isEmpty else { continue }
            search.note(found.mistake, 1, line(count) ?? found.right.map { Chain(.variable(name), search.relation, $0) })
        }
    }

    /// `9x = 144` for `3x = 144` after `3\sqrt{x} = 12`
    /// - Returns: `isShared` if the factor is still there. In `\frac{m}{k} = \frac{T^{2}}{2\pi}` it was taken away first.
    private func squared(_ step: Isolation.Step, _ right: Expr, _ mistake: Mistake, _ search: Search) -> (line: Chain?, isShared: Bool)? {
        guard mistake.kind == .powerOfProduct, let new = search.open else { return nil }
        for case .root(let u, let n) in step.before.unsigned.1.factors where step.before.unsigned.1.factors.count > 1 {
            let inside = form(u)
            return (shaped((tidy(.power(step.before, n)), .power(right, n)), search), !new.exprs.contains { form($0) == inside })
        }
        return nil
    }

    /// `2a+3b = 12 \to b = \frac{12-2a}{2}`
    private func wrongDivisor(_ path: Isolation, _ right: Expr, _ search: Search) {
        guard !right.variables.isEmpty, search.values.count == 1, let last = path.steps.last, last.before.unsigned.1.factors.count == 2, let c = last.before.unsigned.1.factors[0].int, let ratio = factor(from: search.values[0], to: right),
              case let used = ratio * Rational(last.before.unsigned.isNegative ? -c : c), used.isInteger, used > .one, used != Rational(c) else { return }
        search.note(Mistake(.wrongInverse, "\(last.after.inline) is multiplied by $\(c)$, so divide by $\(c)$, not by $\(algebra.number(used).latex)$.", weight: 6), 2, Chain(last.after, search.relation, algebra.solved(right)))
    }

    /// What the first side comes to with the value that was written.
    private func putBack(_ name: String, _ search: Search) -> Mistake {
        let (left, other) = search.right.depends(on: name) ? (search.right, search.left) : (search.left, search.right), side = left.replacing(name, with: search.values[0])
        // The letters of a formula stand for positive sizes: \sqrt{l^{2}} is l.
        guard let f = form(side), case let result = algebra.expr(f).map({ if case .function(.abs, let u) = $0, u.terms.count == 1, !u.variables.isEmpty { return u } else { return $0 } }), !other.depends(on: name), result.size(limit: 30) < 26, !result.isUndefined else { return Mistake(.differentSolution, "This does not follow from the line above.", weight: 1) }
        return Mistake(.differentSolution, "Put $\(name)=\(search.values[0].latex)$ into \(left.inline) to check: it gives \(result.inline), not \(other.inline).", weight: 2)
    }

    private func fits(_ left: Expr, _ value: Expr, _ search: Search, isLast: Bool) -> Int? {
        guard let new = search.open else { return isLast && covers(value, search.values) ? 2 : nil }
        guard value.hasPlusMinus || new.exprs[1].hasPlusMinus else { return matches(left, value, search) }
        // x = \pm\frac{4}{3} as 3x = \pm 4
        guard let k = factor(from: left, to: new.exprs[0]) else { return nil }
        return covers(k.isOne ? value : .multiply([Expr(k), value]), [new.exprs[1]]) ? k.isOne ? 3 : 0 : nil
    }

    /// Whether all values are among the two branches of an expression with `\pm`.
    func covers(_ wrong: Expr, _ values: [Expr]) -> Bool {
        func branches(_ e: Expr) -> [Expr] { e.hasPlusMinus ? [e.branch(1), e.branch(-1)] : [e] }
        let all = branches(wrong), written = values.flatMap(branches)
        return !written.isEmpty && written.allSatisfy { value in all.contains { isSame($0, value) } }
    }

    func isSame(_ a: Expr, _ b: Expr) -> Bool {
        let result = Compare.values(a, b)
        return result == .equal || result == .equalAfterRounding && b.hasDecimals || result == .equalInPart && !b.variables.isEmpty
    }

    // MARK: Working out

    /// The value of a letter that stands alone already.
    func calculated(_ old: Expr, _ new: Expr, isApproximate: Bool) -> (mistake: Mistake, relation: Relation?, right: Expr)? {
        guard old.hasPlusMinus == new.hasPlusMinus, Compare.values(old, new, rough: algebra.rough, isApproximate: isApproximate) != .tooCoarse else { return nil }
        if let (mistake, right) = turnedSign(old, new) { return (mistake, nil, right) }
        let found = worked(old, new)
        // \frac{-2+8}{6} for \frac{-2+\sqrt{16}}{6}: nothing else has changed, so this is no other exercise.
        let part = Locator(algebra: algebra, budget: budget).part(old, new), isInside = part.new != new && part.new.unsigned.1.children.isEmpty && part.old.variables.isEmpty
        var mistake = found?.mistake
        // The other sign of a root may be the other solution.
        let isBranch = isSame(part.old, part.new.negated) && (part.old.rational != nil || part.old.contains { if case .root = $0 { return true } else { return false } })
        if isInside, !isBranch, let weight = mistake?.weight, weight < 3 { mistake?.weight = 3 }
        guard let mistake, !old.hasPlusMinus || mistake.weight >= 3 else { return nil }
        let shape = Shape(algebra: algebra, budget: budget), result = shape.repaired(old, new) ?? shape.of(found?.right ?? old, like: new, after: old)
        return (mistake, result?.isExact == false ? .approximately : nil, result?.expr ?? found?.right ?? algebra.neat(old))
    }

    /// `\frac{-2+\sqrt{16}}{6}` as `\frac{2+4}{6}`: worked out rightly, but one number has another sign.
    private func turnedSign(_ old: Expr, _ new: Expr) -> (Mistake, Expr)? {
        if case .quotient(let a, let b) = old, case .quotient(let p, let q) = new, isSame(b, q) { return turnedSign(a, p).map { ($0, .quotient($1, q)) } }
        var terms = new.terms
        let all = old.terms, wrong = zip(all, terms).enumerated().filter { !isSame($0.element.0, $0.element.1) }.map(\.offset)
        guard all.count == terms.count, all != terms, wrong.count == 1, let k = wrong.first, all[k].rational != nil, isSame(all[k], terms[k].negated), all.indices.contains(where: { $0 != k && all[$0] != terms[$0] }) else { return nil }
        terms[k] = all[k]
        return (Mistake(.wrongSign, "Check the sign of \(all[k].inline).", weight: 4), .sum(terms))
    }

    /// What went wrong between two forms of one side. The end result of the exercise is not given away.
    func worked(_ old: Expr, _ new: Expr, isAnswer: Bool = false) -> Diagnosis? {
        guard form(old) != form(new) || form(old) == nil else { return nil }
        if let mistake = lostLetter(old, new) { return Diagnosis(mistake: mistake) }
        if let c = factor(from: old, to: new), let top = form(old)?.top, top.terms.count == 1, abs(top.content.double) == 1, !new.variables.isEmpty, c.isInteger, !c.isNegative {
            return Diagnosis(mistake: Mistake(.coefficient, "The factor \(algebra.number(c).inline) does not come from the line above: it is just \(tidy(old).inline).", weight: 4))
        }
        var found = ExpressionDiagnosis(algebra: algebra, budget: budget).explain(old, new)
        if found.map({ $0.mistake.weight < 3 }) ?? true, !old.children.isEmpty, let mistake = Difference(algebra: algebra).describe(old, new), mistake.weight > found?.mistake.weight ?? Int.min { found = Diagnosis(mistake: mistake) }
        guard isAnswer, var result = found, let value = form(old)?.constant else { return found }
        let answer = "\(algebra.number(value).inline)", close = new.hasDecimals ? algebra.shown(old, like: new).flatMap { $0.isExact ? nil : $0.expr.inline } : nil
        let plain = "Check \(old.inline): it is \(close.map { "about \($0), " } ?? "")not \(new.inline)."
        if result.mistake.hint.contains(answer) && old.inline != answer || result.mistake.weight < 3 { result.mistake.hint = result.mistake.kind == .wrongSign ? "Check the sign of \(old.inline)." : plain }
        return old.children.isEmpty ? nil : result
    }

    /// Equations that follow in one move, not worked out yet.
    func moves(_ left: Expr, _ right: Expr) -> [(Expr, Expr)] {
        var result = [(left, right)]
        for (here, there, isLeft) in [(left, right, true), (right, left, false)] {
            func note(_ a: Expr, _ b: Expr) { result.append(isLeft ? (a, b) : (b, a)) }
            let terms = here.terms
            if terms.count > 1 {
                for i in terms.indices where !terms[i].isZero { note(.total(terms.indices.filter { $0 != i }.map { terms[$0] }), .add(there.terms + [terms[i].negated])) }
            }
            if case .quotient(let a, let b) = here { note(a, .multiply([b, there])) }
            if case .product(let all) = here, let c = all.first, c.rational != nil { note(.times(Array(all.dropFirst())), .divide(there, c)) }
        }
        let terms = left.terms + right.terms
        // \frac{x-1}{2} = \frac{x+3}{4} \to 4(x-1) = 2(x+3)
        if case .quotient(let a, let b) = left.unsigned.1, case .quotient(let c, let d) = right.unsigned.1 {
            let cross = Expr.multiply([a, d])
            result.append((left.unsigned.isNegative != right.unsigned.isNegative ? .negative(cross) : cross, .multiply([c, b])))
        }
        // Without denominators
        if let m = commonDenominator(terms) {
            func cleared(_ e: Expr) -> Expr {
                .add(e.terms.map { term in
                    let (isNegative, size) = term.unsigned
                    // \frac{2}{3}(x-6) times 6 is 4(x-6).
                    if case .product(let all) = size, all[0].rational != nil, all.contains(where: { $0.terms.count > 1 }) { return tidy(.multiply([m, isNegative ? all[0].negated : all[0]])) * .times(Array(all.dropFirst())) }
                    guard case .quotient(let a, let b) = size else { return tidy(.multiply([m, term])) }
                    let product = Expr.multiply([a, tidy(.quotient(m, b))])
                    return isNegative ? .negative(product) : product
                })
            }
            result.append((cleared(left), cleared(right)))
        }
        // \ln(x-1)+\ln(x+1) = \ln 8 \to (x-1)(x+1) = 8, \sqrt{x+5} = x-1 \to x+5 = (x-1)^{2}
        if let (a, b) = withoutLogarithms(left, right) ?? squared(left, right) ?? squared(right, left).map({ ($1, $0) }) {
            result.append((a, b))
            let (p, q) = a.inOneFraction, (r, s) = b.inOneFraction
            if !q.isOne || !s.isOne { result.append((.multiply([p, s]), .multiply([r, q]))) }
        }
        // Letters on one side, numbers on the other, or everything on one side
        func part(_ e: Expr, isKnown: Bool) -> [Expr] { e.terms.filter { $0.variables.isEmpty == isKnown && !$0.isZero } }
        if terms.contains(where: \.variables.isEmpty) || !part(right, isKnown: false).isEmpty, terms.contains(where: { !$0.variables.isEmpty }) {
            let (a, b) = (Expr.add(part(left, isKnown: false) + part(right, isKnown: false).map(\.negated)), Expr.add(part(right, isKnown: true) + part(left, isKnown: true).map(\.negated)))
            result += [(a, b), (Expr.add(part(right, isKnown: false) + part(left, isKnown: false).map(\.negated)), Expr.add(part(left, isKnown: true) + part(right, isKnown: true).map(\.negated)))]
            if !right.isZero { result += [(.add(left.terms + right.terms.map(\.negated)), .zero), (.add(right.terms + left.terms.map(\.negated)), .zero)] }
        }
        return result
    }

    /// `x+5 = (x-1)^{2}` for `\sqrt{x+5} = x-1`
    func squared(_ root: Expr, _ other: Expr) -> (Expr, Expr)? {
        guard case .root(let u, let n) = root, n.int == 2, !u.variables.isEmpty else { return nil }
        return (u, .power(other, n))
    }

    /// One side is what it should be, so the slip is in the other.
    func rewriting(_ search: Search) {
        guard let new = search.open else { return slipsInside(search) }
        let (m, s) = (new.exprs[0], new.exprs[1])
        var all = moves(search.left, search.right)
        for name in new.variables.sorted().prefix(3) {
            guard let path = Isolation(search.left, search.right, for: name, algebra) else { continue }
            all += zip(path.lefts, path.rights).dropFirst().filter { !$0.1.hasPlusMinus }
        }
        guard let p = form(m), let q = form(s) else { return slipsInside(search) }
        let slips = Slips(algebra: algebra, budget: budget)
        if let a = OpenedSquares(search.left, algebra), let b = OpenedSquares(search.right, algebra), a.results.contains(where: { form($0) == p }), b.results.contains(where: { form($0) == q }) {
            search.note(a.mistake, 3, Chain(tidy(search.left), new.relations[0], tidy(search.right)))
        }
        // -x(x-7)-3(x-7) = 0 says the same as x(x-7)+3(x-7) = 0, but nobody turns the signs around to find (x-7)(x+3) = 0.
        func isNegative(_ f: Fraction) -> Bool { !f.isZero && f.isPolynomial && f.top.leading.value.isNegative }
        let own = form(search.left - search.right).map(isNegative)
        for (k, (a, b)) in all.enumerated() {
            if k > 0, search.right.isZero, q.isZero, search.left.variables.count == 1, own == isNegative(p), let f = form(a - b), isNegative(f) != own { continue }
            for isTurned in [false, true] where budget.check() {
                let (l, r) = isTurned ? (b, a) : (a, b)
                guard let f = form(l), let g = form(r) else { continue }
                let isSame = k == 0 && !isTurned
                if let left = slips.everyBracket(l, atLeast: 1), let right = slips.everyBracket(r, atLeast: 1), form(left.wrong) == p, form(right.wrong) == q { search.note(left.mistake, 3, Chain(tidy(l), new.relations[0], tidy(r))) }
                if g == q, f != p, !g.isZero || k == 0 || r.isZero { compare(l, m, s, isSame, search, isLeft: true) }
                if f == p, g != q, !f.isZero || k == 0 || l.isZero { compare(r, s, m, isSame, search, isLeft: false) }
            }
        }
        slipsInside(search)
    }

    /// `side` should have become `written`; `other` is right.
    private func compare(_ side: Expr, _ written: Expr, _ other: Expr, _ isSame: Bool, _ search: Search, isLeft: Bool) {
        guard let new = search.open else { return }
        let relation = new.relations[0]
        func line(_ e: Expr) -> Chain? { chain(shaped(e, like: written)) }
        func chain(_ e: Expr) -> Chain? {
            let shown = Side(e), chain = isLeft ? Chain([shown, new.sides[1]], [relation]) : Chain([new.sides[0], shown], [relation])
            return chain.exprs == [search.left, search.right] ? nil : chain
        }
        // x^{2}+6x = -5 \to x^{2}+6x+9 = -5
        if let gap = try? algebra.subtract(form(written) ?? .zero, form(side) ?? .zero), written.terms.count > side.terms.count, !side.isZero, let t = written.terms.first(where: { form($0) == gap }), t.variables.isEmpty, !side.terms.contains(t), isSame || ![search.left, search.right].contains(where: { $0.contains { $0.terms.contains(t) } }) {
            let sum = isLeft ? Chain([new.sides[0], Side(algebra.neat(other + t))], [relation]) : Chain([Side(algebra.neat(other + t)), new.sides[1]], [relation])
            search.note(Mistake(.oneSided, "\(t.unsigned.1.inline) is \(t.unsigned.isNegative ? "subtracted" : "added") on one side only. Do the same on the other side.", weight: 6), 3, sum)
        }
        // A plain number or term that came along as it was
        if let (mistake, right) = oneTerm(side, written, from: side.isZero ? [] : search.left.terms + search.right.terms, isInPlace: isSame || side.terms.count == 1 && (search.left.terms + search.right.terms).contains(side)) { search.note(mistake, isSame ? 3 : 2, right.flatMap(chain) ?? line(side)) }
        if let (mistake, right) = takenOut(side, written) { search.note(mistake, isSame ? 3 : 2, right.flatMap(chain)) }
        let slips = Slips(algebra: algebra, budget: budget), hasBrackets = written.terms.contains { $0.unsigned.1.factors.contains { $0.terms.count > 1 } }
        for turnsSigns in [true, false] where !hasBrackets {
            if let found = slips.everyBracket(side, turnsSigns: turnsSigns), form(found.wrong) == form(written), !slips.isAnotherSum(found.wrong, than: written) { search.note(found.mistake, isSame ? 3 : 2, line(side)) }
        }
        guard written.variables.isSubset(of: side.variables), var found = worked(side, written, isAnswer: other.name != nil && written.variables.isEmpty) else { return }
        if found.mistake.kind == .notEqual, found.mistake.hint.hasPrefix("Not equal. ") {
            guard isSame else { return }
            found.mistake.hint = "The \(isLeft ? "left" : "right") side has changed its value. " + found.mistake.hint.dropFirst("Not equal. ".count)
        }
        // 1-2\sin^{2}x rather than \cos 2x, which is what the student got rid of
        func waves(_ e: Expr) -> Set<Expr> {
            var all: Set<Expr> = []
            e.visit { if case .function = $0 { all.insert($0) } }
            return all
        }
        let identity = side.hasTrigonometry && !waves(shaped(side, like: written)).isSubset(of: waves(written)) ? found.right.map(withOneNumber).flatMap(line) : nil
        found.mistake.hint = found.mistake.hint.replacingOccurrences(of: "Worked out, this line is", with: "Worked out, the \(isLeft ? "left" : "right") side is")
        search.note(found.mistake, found.mistake.weight < 3 ? isSame ? 2 : 1 : isSame ? 3 : 2, identity ?? line(side) ?? found.right.flatMap(line) ?? resigned(written, as: side).flatMap(chain))
    }

    /// `3\sin x-2+2\sin^{2}x` for `3\sin x-1-1+2\sin^{2}x`
    private func withOneNumber(_ e: Expr) -> Expr {
        let numbers = e.terms.compactMap(\.rational)
        guard numbers.count > 1, let k = e.terms.firstIndex(where: { $0.rational != nil }) else { return e }
        return .total(e.terms.enumerated().compactMap { $0.offset == k ? Expr(numbers.reduce(.zero, +)) : $0.element.rational == nil ? $0.element : nil })
    }

    /// A rule that is wrong, applied to some part of the line above.
    private func slipsInside(_ search: Search) {
        let slips = Slips(algebra: algebra, budget: budget), brackets: Set<MistakeKind> = [.partialDistribution, .minusNotDistributed, .crossTerm, .powerOfSum]
        func hasBrackets(_ e: Expr) -> Bool { e.contains { node in if case .product(let all) = node { return all.contains { $0.terms.count > 1 } } else if case .power(let base, _) = node { return base.terms.count > 1 } else { return false } } }
        let isOpened = search.open.map { !$0.exprs.contains(where: hasBrackets) } ?? true
        for (side, other, isLeft) in [(search.left, search.right, true), (search.right, search.left, false)] where !side.children.isEmpty {
            slips.visit(side) { wrong, correct, mistake in
                if mistake.isLiteral, search.open?.exprs.contains(where: { wrong.looksLike($0, algebra) }) != true { return }
                // Brackets that are gone were multiplied out, so that is where to look first.
                let bonus = brackets.contains(mistake.kind) && isOpened ? 2 : 0
                guard mistake.weight + bonus + 3 > search.score, !search.isGuess, budget.check(), wrong != side else { return }
                let (l, r) = isLeft ? (wrong, other) : (other, wrong)
                guard let likeness = matches(l, r, search) else { return }
                let pair = mistake.kind == .functionIsNotFactor ? nil : correct.map { isLeft ? ($0, other) : (other, $0) }
                search.note(mistake, bonus + (search.open == nil ? 0 : likeness == 0 ? -2 : likeness), pair.flatMap { shaped($0, search) })
            }
        }
    }

    // MARK: The last resort

    /// `x^{2}-5x+6 = 0` as `(x-1)(x-6) = 0`
    func factoring(_ left: Expr, _ right: Expr, _ target: Target) -> Found? {
        guard case .relation(let new) = target, new.sides.count == 2, new.right?.expr.isZero == true, let product = new.left?.expr, shaped(product, like: product) != algebra.neat(product) || product.factors.count > 1,
              let f = form(left - right), f.isPolynomial, var mistake = Difference(algebra: algebra).describe(algebra.expr(f), product) else { return nil }
        // Two of three terms come out right.
        if product.isProductOfSums, let g = form(product), g.top.terms.count > 2, f.top.terms.filter({ g.top.terms[$0.key] == $0.value }).count > 1 { mistake.weight = max(mistake.weight, 3) }
        return Found(mistake: mistake, right: algebra.factored(f).map { Chain($0, new.relations[0], .zero) })
    }

    /// The right step with a wrong number: `2x = 8` instead of `2x = 9`.
    func arithmetic(_ left: Expr, _ right: Expr, _ target: Target) -> Found? {
        guard case .relation(let new) = target, new.sides.count == 2, let l = new.left?.expr, let r = new.right?.expr, let f = form(left - right), let g = form(l - r), f.isPolynomial, g.isPolynomial else { return nil }
        // Every way to give the new left side its right partner
        guard let lead = g.top.terms.filter({ !$0.key.isOne }).max(by: { Monomial.precedes($0.key, $1.key) }), let source = f.top.terms[lead.key], let scale = lead.value.divided(by: source) else { return nil }
        let should = f.top.scaled(by: scale), gap = should - g.top
        guard gap.terms.count == 1, let (monomial, off) = gap.terms.first, let same = form(l) else { return nil }
        // Keep the left side as written, and find what the right one should be.
        guard let correct = try? algebra.subtract(same, Fraction(should)), let written = form(r) else { return nil }
        let chain = Chain(l, new.relations[0], algebra.neat(algebra.expr(correct)))
        if let a = correct.constant, let b = written.constant {
            if a == -b { return Found(mistake: Mistake(.wrongSign, "Check the sign of \(r.inline).", weight: 2), right: chain) }
            if a.isZero, r.children.isEmpty { return Found(mistake: Mistake(.arithmetic, right.isZero ? "The line above has $0$ on the right side, not \(r.inline)." : "With everything on the left side, $0$ is left on the right side, not \(r.inline).", weight: 1), right: chain) }
            return Found(mistake: Mistake(.arithmetic, new.solvedName != nil ? "\(l.inline) is not \(r.inline). Put it into the line above to see that." : r.children.isEmpty ? "Check the right side: \(r.inline) does not follow from the line above." : "Check the calculation of \(r.inline).", weight: 1), right: chain)
        }
        let term = algebra.expr(Poly(monomial, off.magnitude))
        return Found(mistake: Mistake(.coefficient, "Check the \(monomial.isOne ? "numbers" : "terms with \(algebra.expr(Poly(monomial)).inline)"). They are off by \(term.inline).", weight: 1), right: chain)
    }
}
