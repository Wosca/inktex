import Foundation

/// Explains why an equation or inequality does not follow from the one above.
struct EquationDiagnosis {
    let algebra: Algebra
    let solver: Solver
    let budget: Budget
    /// Whether the line above is divided by a letter already. Once is enough.
    var isScaled = false

    /// What the student wrote, in a form that is quick to compare with.
    enum Target {
        case relation(Chain)
        /// `x = 2, x = 3`, `x = \pm 2`
        case values(String, [Expr])
        /// `x-2 = 0 \text{ or } x+3 = 0`
        case cases([Chain])

        /// `x = 3` as a list of one value
        var asValues: Target {
            if case .relation(let chain) = self, let name = chain.solvedName, let value = chain.right?.expr { return .values(name, [value]) }
            return self
        }
    }

    private func sides(_ target: Target) -> [Expr] { if case .relation(let new) = target { return new.exprs } else { return [] } }

    struct Found {
        var mistake: Mistake
        /// The same step done right.
        var right: Chain?
        /// The right line where one equation is not enough: `x-2 = 0 \text{ or } x+3 = 0`
        var written: String?

        var latex: String? { written ?? right?.latex }
    }

    /// A wrong equation, the right one, and the slip between them.
    typealias Report = (_ left: Expr, _ right: Expr, _ correct: (Expr, Expr)?, _ mistake: Mistake) -> Void

    func explain(_ old: Chain, _ target: Target) -> Found? {
        guard old.sides.count == 2, let left = old.left?.expr, let right = old.right?.expr, let relation = old.relations.first else { return nil }
        // "= 5" goes on with the line above and is no equation yet.
        if case .relation(let new) = target, new.exprs.count < 2 { return nil }
        // Nothing can be said about something divided by 0, or about \infty as a number.
        guard ![left, right].contains(where: { e in e.countsWithInfinity || e.contains { if case .quotient(_, let d) = $0 { return d.isZero } else { return false } } }) else { return nil }
        // The list d = 1, 2, 3 also has parts with one side only.
        if case .cases(let all) = target { return old.isEquation && all.allSatisfy({ $0.exprs.count > 1 }) ? split(left, right, all) : nil }
        if case .relation(let new) = target, new.exprs.count < 2 || new.isEquation && isCase(left, right, new) { return nil }
        let search = Search(left, right, relation, target, algebra)
        if relation == .equal, let f = form(left - right), let rest = f.constant, !rest.isZero, let x = search.name, left.depends(on: x) || right.depends(on: x) {
            return Found(mistake: Mistake(.noSolution, "The terms with \(Expr.variable(x).inline) cancel out, and what is left is never true. So there is no solution.", weight: 9), written: "\\text{no solution}")
        }
        // y = 5-3 \to y = 8 is a calculation.
        if let name = search.name, left.name == name, !right.depends(on: name), search.values.count == 1 {
            var isApproximate = false
            if case .relation(let new) = target { isApproximate = new.relations == [.approximately] }
            if let found = calculated(right, search.values[0], isApproximate: isApproximate) { return Found(mistake: found.mistake, right: Chain(left, found.relation ?? relation, found.right)) }
            if !right.hasPlusMinus, !search.values[0].hasPlusMinus { return nil }
        }
        if relation.claimsEquality {
            if let found = separateSigns(old, target) { return found }
            impossible(search)
            solutions(search)
            isolate(search)
            squares(search)
            letteredSquares(search)
            rootedSides(search)
            dividedSides(search)
            wrongFraction(search)
            turnedFactors(search)
            lostPower(search)
            turnedSigns(search)
            turnedSide(search)
            unevenFactors(search)
            tangent(search)
            openedBars(search)
            untouchedSide(search)
            keptNumber(search)
            bothSquares(search)
        }
        if search.score < (search.open == nil ? 5 : 9) {
            if isFactored(search) { if let slip = factoring(left, right, target), slip.mistake.weight >= 3 { search.note(slip.mistake, 3, slip.right) } } else {
                steps(left, right, search) { report(search, $0, $1, $2, $3) }
                steps(right, left, search) { report(search, $1, $0, $2.map { ($0.1, $0.0) }, $3) }
                // a(x-b) = c(x+d) \to ax-cx = ab-cd
                let (l, r) = (multipliedOut(left), multipliedOut(right))
                if search.open != nil, l != left || r != right {
                    moving(l, r, nil) { if matches($0, $1, search) ?? 0 > 1 { report(search, $0, $1, $2, $3) } }
                    moving(r, l, nil) { if matches($1, $0, search) ?? 0 > 1 { report(search, $1, $0, $2.map { ($0.1, $0.0) }, $3) } }
                }
            }
            rewriting(search)
            copiedFactor(search)
            oneSign(search)
        }
        if search.best.map({ $0.mistake.weight > 5 }) != true { squaredSides(search) }
        // The formula solved for its letter says more than a line on the way.
        if let name = search.name, let found = search.best, left.variables.union(right.variables).count > 1, found.right?.solvedName != name || found.right?.exprs[1].depends(on: name) == true, let path = Isolation(left, right, for: name, algebra) { search.put(Chain(.variable(name), relation, answer(path, search))) }
        if relation == .equal, search.best.map({ $0.mistake.weight >= 5 }) != true, let found = hiddenSquare(left, right, target) ?? hiddenSquare(right, left, target) { return found }
        if search.best.map({ $0.mistake.weight >= 3 }) != true, let slip = factoring(left, right, target) ?? arithmetic(left, right, target) { search.note(slip.mistake, 0, slip.right) }
        if search.best.map({ $0.mistake.weight >= 5 }) != true, let found = lettered(left, right, relation, target) { return found }
        if search.best.map({ $0.mistake.weight >= 3 }) != true, let found = secondStep(left, right, relation, target) { return found }
        if let found = crossed(search) { return found }
        if search.best.map({ $0.mistake.weight < 3 }) != false, let found = collected(search) { return found }
        // y = 1 for 4-2y = 4: there is no fraction that could be cancelled.
        if search.best?.mistake.kind == .illegalCancel, !(left + right).contains(where: { if case .quotient = $0 { return true } else { return false } }), case .values = target.asValues { return nil }
        // 2^{x} = 2^{5} and x = 10: there is no logarithm to be seen.
        if case .power(let base, let u) = left, case .power(base, let v) = right, base.variables.isEmpty, let best = search.best, [.arithmetic, .logBase].contains(best.mistake.kind) {
            return Found(mistake: Mistake(.differentSolution, "Both sides are powers of \(base.inline), so the exponents \(u.inline) and \(v.inline) have to be equal.", weight: max(5, best.mistake.weight)), right: best.right)
        }
        return search.best.map { balanced(settled($0, search), search) }
    }

    /// `x = \frac{ab}{c+b}` for `\frac{x}{x+a} = \frac{b}{c}`: the slip comes after `cx = b(x+a)`, which is not on the page.
    private func crossed(_ search: Search) -> Found? {
        guard search.relation == .equal, let name = search.name, search.best.map({ $0.mistake.weight < 6 || $0.mistake.kind == .unlikeTerms }) != false,
              case .quotient(let a, let b) = search.left, case .quotient(let c, let d) = search.right, [a, b, c, d].filter({ $0.depends(on: name) }).count > 1 else { return nil }
        let line = Chain(.multiply([d, a]), .equal, .multiply([b, c]))
        guard budget.check(), var found = explain(line, .values(name, search.values)), found.mistake.weight > 5 else { return nil }
        found.mistake.hint = "Multiplied crosswise, the line is $\(line.latex)$. " + found.mistake.hint
        return found
    }

    /// `\sin 2x = \frac{1}{2}` instead of `\frac{1}{2}\sin 2x = \frac{1}{4}` below `\sin x\cos x = \frac{1}{4}`: the side with the letters stays as it was written.
    private func balanced(_ found: Found, _ search: Search) -> Found {
        guard found.mistake.kind == .trigIdentity, found.written == nil, let new = search.open?.exprs, new.count == 2, let right = found.right, right.isEquation, right.exprs.count == 2 else { return found }
        for (i, j) in [(0, 1), (1, 0)] where new[i] != right.exprs[i] && !new[i].variables.isEmpty && new[j].rational != nil && new[j] == right.exprs[j] {
            guard let factor = form(.quotient(right.exprs[i], new[i]))?.constant, !factor.isZero, !factor.isOne else { continue }
            var sides = new
            sides[j] = tidy(.quotient(new[j], Expr(factor)))
            return Found(mistake: found.mistake, right: Chain(sides[0], .equal, sides[1]))
        }
        return found
    }

    /// `-6x-4y = -10` for `3x-2y = 5` or `4x-6 = 10x-2` for `2x-3 = 5x+1`: every term stands where it was and is multiplied by the same number, but one of them has lost its sign.
    private func multipliedSign(_ old: [Expr], _ new: [Expr]) -> Found? {
        func isLinear(_ t: Expr) -> Bool { t.variables.count < 2 && !t.contains { if case .power = $0 { return true } else { return false } } }
        guard new.count == 2, old[0].terms.count > 1, old[0].variables.count > 1 || old[1].terms.count > 1, !old[1].isZero, old.allSatisfy({ $0.terms.allSatisfy(isLinear) }) else { return nil }
        var all: [(term: Expr, factor: Rational)] = []
        for (a, b) in zip(old, new) where !a.isZero || !b.isZero {
            guard a.terms.count == b.terms.count else { return nil }
            for t in a.terms {
                guard let factor = b.terms.lazyCompactMap({ form(.quotient($0, t))?.constant }).first else { return nil }
                all.append((t, factor))
            }
        }
        guard let k = all.map(\.factor).first(where: { k in all.filter { $0.factor == k }.count == all.count - 1 }), !k.magnitude.isOne, let off = all.first(where: { $0.factor != k }), off.factor == -k, let part = k.inverse else { return nil }
        let isDivided = !k.isInteger && part.isInteger, by = Expr(isDivided ? part : k)
        func times(_ e: Expr) -> Expr { algebra.neat(.multiply([Expr(k), e])) }
        let mistake = Mistake(.wrongSign, "\(isDivided ? "Divide" : "Multiply") every term by \(by.inline), with its sign: \(off.term.inline) becomes \(times(off.term).inline).", weight: 8)
        return Found(mistake: mistake, right: Chain(.total(old[0].terms.map(times)), .equal, .total(old[1].terms.map(times))))
    }

    /// `cxy+dy = ax-b` for `y = \frac{ax+b}{cx+d}`: `b` still stands beside `ax`, so it never moved. In `5y-3x = -2` for `3x+2 = 5y`, it was `3x`.
    private func settled(_ found: Found, _ search: Search) -> Found {
        if search.relation == .equal, [.signOnMoving, .wrongSign].contains(found.mistake.kind), let new = search.open?.exprs, let better = multipliedSign([search.left, search.right], new) { return better }
        guard found.mistake.kind == .signOnMoving, let new = search.open?.exprs else { return found }
        func has(_ side: Expr, _ t: Expr) -> Bool { side.terms.contains { form($0) == form(t) } }
        for (side, other) in [(search.left, search.right), (search.right, search.left)] {
            let all = { if case .quotient(let above, _) = side { return above.terms } else { return side.terms } }()
            for t in all where all.count > 1 && found.mistake.hint == Self.signHint(t.unsigned.1) {
                let beside = all.filter { $0 != t }
                let stays = [(new[0], new[1]), (new[1], new[0])].contains { here, there in
                    has(here, t.negated) && (beside.contains { has(here, $0) } || beside.allSatisfy { has(there, $0.negated) } && other.terms.contains { has(there, $0) })
                }
                guard stays else { continue }
                var found = found
                found.mistake.hint = "\(t.inline) stays on its side, so it keeps its sign."
                return found
            }
        }
        return found
    }

    /// Two steps at once with the slip in the second one: `x^{2}-2x+3 = 0` for `\sqrt{2x+3} = x`, `2x = x+6` for `4^{x} = 2^{x+3}`.
    private func secondStep(_ left: Expr, _ right: Expr, _ relation: Relation, _ target: Target) -> Found? {
        guard relation == .equal, budget.check() else { return nil }
        if let (base, a, b) = equalExponents(left, right) {
            guard case .relation(let new) = target, new.exprs.contains(where: { form($0) == form(a) || form($0) == form(b) }) else { return nil }
            return Found(mistake: Mistake(.wrongInverse, "Both sides are powers of \(base.inline), so the exponents are equal. Compare them with the line above.", weight: 5), right: Chain(a, .equal, b))
        }
        guard let (a, b) = withoutLogarithms(left, right) ?? squared(left, right) ?? squared(right, left).map({ ($1, $0) }) else { return nil }
        return explain(Chain(a, .equal, b), target).flatMap { $0.mistake.weight >= 5 ? $0 : nil }
    }

    /// `2x = x+3` for `4^{x} = 2^{x+3}`
    func equalExponents(_ left: Expr, _ right: Expr) -> (base: Expr, Expr, Expr)? {
        func parts(_ e: Expr) -> (base: Int, exponent: Expr)? {
            guard case .power(let base, let u) = e, !u.variables.isEmpty, let value = base.int, value > 1 else { return nil }
            for n in stride(from: 6, to: 1, by: -1) { if let root = Rational(value).root(n)?.int { return (root, .multiply([Expr(n), u])) } }
            return (value, u)
        }
        if case .power(.constant(.e), let u) = left, case .power(.constant(.e), let v) = right { return (.e, u, v) }
        guard let p = parts(left), let q = parts(right), p.base == q.base else { return nil }
        return (Expr(p.base), tidy(p.exponent), tidy(q.exponent))
    }

    /// `\frac{x^{2}}{9}+\frac{y^{2}}{4} = 36` for `4x^{2}+9y^{2} = 36`
    private func untouchedSide(_ search: Search) {
        guard let new = search.open?.exprs, new.count == 2, !search.left.hasFraction, !search.right.hasFraction else { return }
        for (old, now, other, same) in [(search.left, new[0], search.right, new[1]), (search.right, new[1], search.left, new[0])] where other == same && !other.isZero && now.hasFraction && old.terms.count > 1 {
            guard let c = form(.quotient(old, now))?.constant, c.isInteger, c > .one else { continue }
            func over(_ e: Expr) -> Expr { algebra.neat(.quotient(e, Expr(c))) }
            search.note(Mistake(.oneSided, "Only one side was divided by \(Expr(c).inline). Divide both sides.", weight: 8), 3, old == search.left ? Chain(now, search.relation, over(other)) : Chain(over(other), search.relation, now))
        }
    }

    /// `(x-3)(x-4) = 12` for `x^{2}-7x+12 = 0`: the product has the 12 in it.
    private func keptNumber(_ search: Search) {
        guard let new = search.open?.exprs, new.count == 2, let x = new[0].mainVariable, new[0].isProductOfSums, new[0].terms.count == 1, let c = new[1].rational, !c.isZero,
              let whole = form(search.left - search.right), whole.isPolynomial, let now = form(new[0]), now == whole || now == -whole, let k = now.top.coefficients(in: algebra.atom(.variable(x))).first?.constant, k.magnitude == c.magnitude else { return }
        search.note(Mistake(.factoring, "Multiplied out, \(new[0].inline) is \(algebra.expr(now).inline). That has the $\(Expr(k).latex)$ in it already, so the other side is $0$.", weight: 8), 3, Chain(new[0], .equal, .zero))
    }

    /// `(x-3)(x+2) = 0` for `x^{2}+x = 6`: `x` never moved, so it is the factors that are wrong. In `(x+5)(x-2) = 0` for `x^{2} = 3x+10`, it was `3x`.
    private func isFactored(_ search: Search) -> Bool {
        guard search.left.terms.count > 1 || !search.right.isZero, let new = search.open, new.exprs[1].isZero, new.exprs[0].terms.count == 1 else { return false }
        guard !search.right.isZero else { return true }
        guard new.exprs[0].isProductOfSums, form(search.left - search.right) != nil, let now = form(new.exprs[0]) else { return false }
        return !search.right.terms.contains { t in form(search.left - search.right + t + t).map { $0 == now || $0 == -now } ?? true }
    }

    /// `\sin x = 0` after `\sin x\cos x = 0` is one of two cases.
    private func isCase(_ left: Expr, _ right: Expr, _ new: Chain) -> Bool {
        [(left, right), (right, left)].contains { product, value in value.isZero && product.factors.count > 1 && product.factors.contains { !$0.variables.isEmpty && Self.ratio($0, .zero, new.exprs[0], new.exprs[1]) != nil } }
    }

    /// Takes an equation with a slip in it as an explanation if it says the same as the line that was written.
    private func report(_ search: Search, _ l: Expr, _ r: Expr, _ correct: (Expr, Expr)?, _ mistake: Mistake) {
        guard mistake.weight + 3 > search.score, !search.isGuess, budget.check(), !(l == search.left && r == search.right), var likeness = matches(l, r, search) else { return }
        // 2\sin x\cos x+\sin x = 0 for \sin 2x = \sin x: the term stands there, whatever became of the others.
        if likeness == 0, let t = mistake.moved, hasMoved(t, search) { likeness = 2 }
        // Two terms at once have to give exactly the line that was written.
        let isBoth = mistake.kind == .signOnMoving && mistake.moved == nil && !r.isZero
        if isBoth, let new = search.open?.exprs, form(l) != form(new[0]) || form(r) != form(new[1]) { return }
        // 0 divided by \cos x is still 0.
        if let correct, let a = form(l), let b = form(r), a == form(correct.0), b == form(correct.1) { return }
        // If nothing was moved, nothing can have gone wrong while moving it.
        if likeness == 0, search.open != nil, [.signOnMoving, .oneSided, .wrongInverse].contains(mistake.kind) { return }
        if likeness == 1, isUndone(l, r, mistake, search) { return }
        if mistake.kind == .oneSided, let new = search.open, isPutTogether(new.exprs[0], l) || isPutTogether(new.exprs[1], r) { return }
        func line(_ correct: (Expr, Expr)) -> Chain? {
            guard let new = search.open?.exprs else { return shaped(correct, search, after: mistake) }
            if mistake.kind == .crossMultiplication { return Chain(correct.0, search.relation, correct.1) }
            // 3x = 15, not 7x = 35 for 7x = 1: both sides are wrong
            if isBoth, withSigns(new[0], new[1], search, correct) == nil { return Chain(algebra.neat(correct.0), search.relation, algebra.neat(correct.1)) }
            return shaped(correct, search, after: mistake)
        }
        search.note(placed(mistake, search), search.open == nil ? 0 : likeness == 0 ? -3 : likeness, correct.flatMap(line))
    }

    /// `4x+12 = 10` for `4x+6 = 10` is twice `2x+6 = 5`, but nobody divided by 2 and multiplied by it again.
    func isUndone(_ l: Expr, _ r: Expr, _ mistake: Mistake, _ search: Search) -> Bool {
        guard [.oneSided, .partOfSideDivided].contains(mistake.kind), let new = search.open?.exprs, let ratio = Self.ratio(l, r, new[0], new[1]) else { return false }
        return abs(abs(ratio) - 1) > 1e-6
    }

    /// `\frac{2}{2x}` below `\frac{1}{x}+\frac{1}{x}` has the value of one of them, but both went into it.
    private func isPutTogether(_ written: Expr, _ rest: Expr) -> Bool {
        guard case .quotient(let p, let q) = written.unsigned.1, case .quotient(let a, let b) = rest.unsigned.1, form(written) == form(rest) else { return false }
        return form(p) != form(a) && form(q) != form(b)
    }

    /// Whether a term stands on the other side now, with any sign.
    private func hasMoved(_ t: Expr, _ search: Search) -> Bool {
        guard let new = search.open?.exprs, new[0].hasTrigonometry || new[1].hasTrigonometry, let size = form(t.unsigned.1) else { return false }
        func has(_ e: Expr) -> Bool { multipliedOut(e).terms.contains { form($0.unsigned.1) == size } }
        return has(search.left) && has(new[1]) && !has(new[0]) || has(search.right) && has(new[0]) && !has(new[1])
    }

    /// Says that a term stays where it is if it never moved.
    func placed(_ mistake: Mistake, _ search: Search) -> Mistake {
        guard var t = mistake.moved else { return mistake }
        var mistake = mistake
        // ax^{2}-bx = 0 \to ax = -b: ax^{2} is still on the left, so it was bx that moved.
        if search.right.isZero, search.left.terms.count == 2, let new = search.open?.exprs, let k = search.left.terms.firstIndex(of: t), case let other = search.left.terms[1 - k],
           let a = form(.quotient(t, new[0])), a == form(.quotient(other, new[1])) { (t, mistake) = (other, Self.moved(other, weight: mistake.weight)) }
        switch hasStayed(t, search) {
        case true?: mistake.hint = "\(t.inline) stays on its side, so it keeps its sign."
        case nil: mistake.hint = Self.unsure(t)
        default: break
        }
        return mistake
    }

    static func equation(_ a: Expr, _ b: Expr) -> String { "$\(a.latex)=\(b.latex)$" }

    // MARK: Matching

    /// How well an equation fits what was written, from 0 to 3, or `nil` if it says something else.
    func matches(_ l: Expr, _ r: Expr, _ search: Search) -> Int? {
        guard let new = search.open else { return holds(l, r, search.name ?? "", search.values) ? 0 : nil }
        // 2x = \pm 10 is as good as 2x = 10.
        let isOpen = new.exprs[1].hasPlusMinus && !l.hasPlusMinus && !r.hasPlusMinus
        guard let ratio = Self.ratio(l, r, new.exprs[0], isOpen ? new.exprs[1].branch(1) : new.exprs[1]) ?? (isOpen ? Self.ratio(l, r, new.exprs[0], new.exprs[1].branch(-1)) : nil) else { return nil }
        if search.relation.isInequality, (ratio > 0 ? search.relation : search.relation.flipped) != new.relations[0] { return nil }
        return isOpen && form(l) == form(new.exprs[0]) ? 3 : search.likeness(l, r)
    }

    /// Whether values solve an equation that is not true for everything.
    private func holds(_ l: Expr, _ r: Expr, _ name: String, _ values: [Expr]) -> Bool {
        guard !values.isEmpty, l.depends(on: name) || r.depends(on: name) else { return false }
        for value in values {
            for sign in value.hasPlusMinus ? [1, -1] : [1] {
                let v = value.withSign(sign), (a, b) = (l.replacing(name, with: v), r.replacing(name, with: v))
                if a == b { continue }
                let result = Compare.values(a, b)
                guard result == .equal || result == .equalAfterRounding && value.hasDecimals else { return false }
                // 3.17 divided by \sin 40^{\circ} is 4.93: that rounds to 5, but 3.17 is not 5\sin 40^{\circ}.
                if result == .equalAfterRounding, let number = WrittenNumber(v), Solver.holds(l, r, name, number.value, error: number.unit * 0.51) == false { return false }
            }
        }
        // `x = x` fits every value.
        return Compare.values(l, r) != .equal
    }

    /// The constant `c` in `l' - r' = c(l - r)`.
    static func ratio(_ l: Expr, _ r: Expr, _ m: Expr, _ s: Expr) -> Double? {
        let names = [l, r, m, s].variables
        guard !names.isEmpty else { return nil }
        var found: Double?, seen = 0, first: Double?, isVaried = false
        // Logarithms and roots may only have values far out.
        for region in [Env.Region.near, .both, .far] {
            var env = Env.sample(names, in: region)
            let p = l.lanes(&env) + -r.lanes(&env)
            guard !all(p.v .== 0) else { return nil }
            let q = m.lanes(&env) + -s.lanes(&env)
            for i in 0..<8 where p.v[i].isFinite && q.v[i].isFinite && abs(p.v[i]) > p.e[i] * 1e3 + 1e-7 {
                let value = q.v[i] / p.v[i]
                if let first { if abs(p.v[i] - first) > 1e-9 * abs(first) { isVaried = true } } else { first = p.v[i] }
                if let found {
                    guard abs(value - found) <= 1e-8 * abs(found) + 100 * (q.e[i] + abs(value) * p.e[i]) / abs(p.v[i]) else { return nil }
                } else {
                    guard abs(value) > 1e-9 else { return nil }
                    found = value
                }
                seen += 1
            }
            // Without an unknown, as in 4x = 4x+3, every number is a multiple of the other.
            if seen >= 6 { return (isVaried || Compare.values(l, m).isEqual && Compare.values(r, s).isEqual) && found.map(isFocused) == true ? found : nil }
        }
        return nil
        /// Whether it also holds where e^{-2000t} is not almost 0
        func isFocused(_ ratio: Double) -> Bool {
            guard var env = Env.focused(on: [l, r, m, s], names) else { return true }
            let p = l.lanes(&env) + -r.lanes(&env), q = m.lanes(&env) + -s.lanes(&env)
            return !any(Compare.lanes(p * Lanes(ratio), q, relative: 1e-8).differs)
        }
    }

    // MARK: The right line

    /// The right step with the sides arranged as the student did. The side of a term with a wrong sign has to change.
    func shaped(_ correct: (Expr, Expr), _ search: Search, after mistake: Mistake? = nil) -> Chain? {
        let moved = mistake?.moved
        var (l, r) = (algebra.neat(correct.0), algebra.neat(correct.1)), relation = search.relation, result: Chain?
        if let right = search.open?.exprs[1], right.hasPlusMinus, !r.hasPlusMinus { return Chain(l, relation, .product([.plusMinus, r])) }
        if let new = search.open {
            let (m, s) = (new.exprs[0], new.exprs[1])
            func isWhole(_ e: Expr) -> Bool { form(e)?.top.content.isInteger == true }
            func partner(_ mine: Expr, _ side: Expr, _ other: Expr, isTurned: Bool) -> (Expr, Relation)? {
                guard let k = factor(from: side, to: mine), k.isOne || !mine.variables.isEmpty else { return nil }
                // Not 2(x+1) = \frac{4}{3}x for 2x = 3(x+1)
                if !k.isInteger, isWhole(m) && isWhole(s), let whole = form(other)?.top.content, whole.isInteger, !(whole * k).isInteger { return nil }
                let turns = isTurned != k.isNegative
                return (k.isOne ? other : algebra.neat(.multiply([Expr(k), other])), turns ? relation.flipped : relation)
            }
            func fitted(_ found: (Expr, Relation)) -> Chain { Chain([new.sides[0], Side(shaped(found.0, like: s))], [found.1]) }
            // 4x-8-6x+3 = 5 for 4x-2-6x+3 = 5: like terms are not put together yet.
            for (mine, value, side, other) in [(m, correct.0, search.left, (s, correct.1)), (s, correct.1, search.right, (m, correct.0))] where form(other.0) == form(other.1) {
                guard var rest = [value, side].map({ multipliedOut($0).terms }).first(where: { $0.count == mine.terms.count && $0.count > algebra.neat(value).terms.count && $0.allSatisfy { form($0)?.top.terms.count == 1 } && form(.total($0)) == form(value) }) else { continue }
                // In the order of the student: first those with the same letters
                var ordered: [Expr] = []
                for t in mine.terms { ordered.append(rest.remove(at: rest.firstIndex { factor(from: $0, to: t) != nil } ?? 0)) }
                let open = Expr.total(ordered)
                return mine == m ? Chain([Side(open), new.sides[1]], [relation]) : Chain([new.sides[0], Side(open)], [relation])
            }
            // 4n-n = 12, not n = 8-4, where 4 is the right side only by chance; t^{2}g = 2h, not \frac{1}{2}t^{2}g = h
            let isElsewhere = !m.variables.isEmpty && ![l, r].contains { form($0) == form(m) } && (![l, r].contains { form($0) == form(s) } || isWhole(m) && isWhole(s) && ![l, r].allSatisfy(isWhole))
            // cx-ax = b for cx-ax = -b, not ax-cx = -b
            let isBeside = moved.map { t in s.terms.contains { form($0.unsigned.1) == form(t) } && ![l, r].contains { form($0) == form(m) } } ?? false
            if let t = moved, let own = turned(t, m, s, correct) {
                result = Chain(own.0, relation, own.1)
            } else if let own = withSigns(m, s, search, correct) {
                // 2x-3x = -5-2 for 2x+3x = -5-2
                result = Chain(own.0, relation, own.1)
            } else if isElsewhere || isBeside, let found = partner(m, l, r, isTurned: false) ?? partner(m, r, l, isTurned: true), isWhole(found.0) || isBeside {
                result = fitted(found)
            } else if let first = form(m), let second = form(s), !m.isZero, !s.isZero, form(l) == first || form(l) == second || form(r) == first || form(r) == second {
                // One side is there already.
                let isTurned = form(r) == first || form(l) == second && form(l) != first, (a, b) = isTurned ? (correct.1, correct.0) : correct
                result = Chain([form(a) == first ? new.sides[0] : Side(shaped(a, like: m)), form(b) == second ? new.sides[1] : Side(shaped(b, like: s))], [isTurned ? relation.flipped : relation])
            } else if let found = partner(m, l, r, isTurned: false) ?? partner(m, r, l, isTurned: true) {
                result = fitted(found)
            } else if let (other, relation) = partner(s, r, l, isTurned: false) ?? partner(s, l, r, isTurned: true) {
                result = Chain([Side(shaped(other, like: m)), new.sides[1]], [relation])
            } else if r.isZero, s.isZero { l = shaped(correct.0, like: m) }
            else if relation == .equal, let (a, b) = moves(search.left, search.right).first(where: { form($0.0) == form(m) || !s.isZero && form($0.1) == form(s) }) { (l, r) = (algebra.neat(a), algebra.neat(b)) }
        } else if let name = search.name {
            func solved(_ value: Expr) -> Expr { turned(value, search, after: mistake) ?? algebra.solved(value) }
            if r.name == name { (l, r, relation) = (r, solved(correct.0), relation.flipped) } else if l.name == name { r = solved(correct.1) }
        }
        let chain = result ?? Chain(l, relation, r)
        return chain.exprs == [search.left, search.right] ? nil : chain
    }

    /// `x = 5\cdot 3+2` for `x = 5\cdot 3-2` if the 2 was moved without its sign, not only `x = 17`.
    func turned(_ value: Expr, _ search: Search, after mistake: Mistake?) -> Expr? {
        guard mistake?.kind == .signOnMoving, search.values.count == 1, value.variables.isEmpty, search.values[0].contains(where: { $0.terms.count > 1 }) else { return nil }
        return resigned(search.values[0], as: value)
    }

    /// The student's own line, with the other sign in front of the term that was moved.
    private func turned(_ t: Expr, _ m: Expr, _ s: Expr, _ correct: (Expr, Expr)) -> (Expr, Expr)? {
        guard let size = form(t.unsigned.1) else { return nil }
        func turned(_ e: Expr) -> Expr? {
            let terms = e.terms
            guard let i = terms.firstIndex(where: { form($0.unsigned.1) == size }), !terms.dropFirst(i + 1).contains(where: { form($0.unsigned.1) == size }) else { return nil }
            let all = terms.indices.map { $0 == i ? terms[$0].negated : terms[$0] }
            return all[0].unsigned.isNegative && !terms[0].unsigned.isNegative ? Self.plusFirst(all) : .total(all)
        }
        for (a, b) in [(m, turned(s)), (turned(m), s)] {
            if let a, let b, Self.ratio(correct.0, correct.1, a, b) != nil { return (a, b) }
        }
        return nil
    }

    /// The student's own value with another sign in front of it or of one term: `\frac{\ln 2}{\ln 3-\ln 2}` for `\frac{\ln 2}{\ln 3+\ln 2}`.
    func resigned(_ new: Expr, as value: Expr) -> Expr? {
        guard new.terms.count > 1 || !new.children.isEmpty, new.size(limit: 40) < 40, !new.hasPlusMinus, !value.hasPlusMinus else { return nil }
        func turned(_ all: [Expr]) -> Expr { all[0].unsigned.isNegative ? Self.plusFirst(all) : .total(all) }
        if isSame(new.negated, value) {
            let (isNegative, size) = new.unsigned
            if case .quotient(let p, let q) = size, !isNegative, q.unsigned.isNegative { return .quotient(p, q.unsigned.1) }
            if case .quotient(let p, let q) = size, !isNegative, p.terms.count > 1 || q.terms.count > 1 { return p.terms.count > 1 ? .quotient(turned(p.terms.map(\.negated)), q) : .quotient(p, turned(q.terms.map(\.negated))) }
            return new.terms.count > 1 ? turned(new.terms.map(\.negated)) : new.negated
        }
        var result: Expr?
        func walk(_ e: Expr, _ rebuild: (Expr) -> Expr) {
            if case .sum(let all) = e {
                // (x-2)^{2} rather than (2-x)^{2}
                for i in all.indices.reversed() where result == nil && budget.check() {
                    let whole = rebuild(turned(all.indices.map { $0 == i ? all[$0].negated : all[$0] }))
                    if isSame(whole, value) { result = whole }
                }
            }
            let children = e.children
            for i in children.indices where result == nil && !children[i].children.isEmpty {
                walk(children[i]) { changed in
                    var all = children
                    all[i] = changed
                    return rebuild(e.with(all))
                }
            }
        }
        walk(new) { $0 }
        return result
    }

    /// The student's own line where only signs are wrong in it: one side is right, and the other has the right terms.
    private func withSigns(_ m: Expr, _ s: Expr, _ search: Search, _ correct: (Expr, Expr)) -> (Expr, Expr)? {
        func like(_ e: Expr, _ written: Expr) -> (Expr, Int)? {
            var rest = e.terms, result: [Expr] = [], changes = 0
            if rest.count > written.terms.count { rest = algebra.neat(e).terms }
            // 3x-2x+2 for 3x-2x-2, not x+2
            if rest.count < written.terms.count {
                guard let own = mended(e, like: written), zip(own.terms, written.terms).allSatisfy({ form($0.0.unsigned.1) == form($0.1.unsigned.1) }) else { return nil }
                return (own, 1)
            }
            guard rest.count == written.terms.count else { return nil }
            for t in written.terms {
                guard let i = rest.firstIndex(where: { form($0.unsigned.1) == form(t.unsigned.1) }) else { return nil }
                if rest[i].unsigned.isNegative != t.unsigned.isNegative { changes += 1 }
                result.append(rest.remove(at: i))
            }
            // -x^{2}+5x-6 = 0 keeps its order.
            if s.isZero { return (.total(result), changes) }
            return (result[0].unsigned.isNegative && !written.terms[0].unsigned.isNegative ? Self.plusFirst(result) : .total(result), changes)
        }
        guard m.terms.count > 1 || s.terms.count > 1, !m.isZero else { return nil }
        var best: (Expr, Expr)?, least = Int.max
        if s.isZero {
            if correct.1.isZero, let (own, changes) = like(multipliedOut(correct.0), m), changes > 0 { return (own, s) }
            let all = multipliedOut(search.left - search.right)
            for e in [all, .total(all.terms.map(\.negated))] { if let (own, changes) = like(e, m), changes < least { (best, least) = ((own, s), changes) } }
            return best
        }
        for (a, b) in moves(multipliedOut(search.left), multipliedOut(search.right)) {
            if form(a) == form(m), form(b) != form(s), let (own, changes) = like(b, s), changes < least { (best, least) = ((m, own), changes) }
            if form(b) == form(s), form(a) != form(m), let (own, changes) = like(a, m), changes < least { (best, least) = ((own, s), changes) }
            // 3x-5x = 20+6 for 3x+5x = 20-6
            if form(a) != form(m), form(b) != form(s), let (own, some) = like(a, m), let (other, more) = like(b, s), some + more < least { (best, least) = ((own, other), some + more) }
        }
        return best
    }

    /// What a side should be, written the way the student was going.
    func shaped(_ e: Expr, like new: Expr) -> Expr {
        // \frac{40}{9.81} for \frac{20}{9.81}, not \frac{4000}{981}
        if case .quotient(_, let below) = new, below.rational != nil, below.hasDecimals, e.fractionValue != nil, case let top = tidy(e * below), !top.isFractional { return .quotient(top, below) }
        // \frac{x+1}{3} for x+1-3, not \frac{1}{3}x+\frac{1}{3}, but 2x+4 for \frac{4x+8}{2}
        if case .quotient(let top, let below) = e, let n = below.rational, n.isInteger, !top.variables.isEmpty, !top.isFractional, !new.isFractional, let share = form(top)?.top.content.divided(by: n), share.bottom == n.top { return e }
        return algebra.signed(styled(e, new))
    }

    private func styled(_ e: Expr, _ new: Expr) -> Expr {
        // Term by term, if all the others are right
        let pairs = Array(zip(e.terms, new.terms))
        if pairs.count > 1, e.terms.count == new.terms.count, pairs.filter({ form($0.0) != form($0.1) }).count == 1 { return .sum(pairs.map { form($0.0) == form($0.1) ? $0.1 : algebra.neat($0.0) }) }
        if let mended = mended(e, like: new) { return mended }
        if new.terms.count == 1, !new.variables.isEmpty, let own = resigned(new, as: e), !own.unsigned.isNegative { return own }
        if let power = onePower(e, like: new) { return power }
        // So do brackets if there were some: A(x+2)+B(x-1)
        func isOpen(_ e: Expr) -> Bool { e.terms.contains { $0.unsigned.1.factors.count > 1 && $0.unsigned.1.factors.contains { $0.terms.count > 1 } } }
        if e.terms.count > 1, e.terms.count == new.terms.count, isOpen(e), isOpen(new) { return e }
        // \frac{1}{f}-\frac{1}{g} stays as it is.
        if e.terms.count > 1, e.terms.count == new.terms.count, form(e)?.isPolynomial == false { return .sum(e.terms.map(algebra.neat)) }
        if let opened = opened(e, like: new) { return opened }
        if e.variables.isEmpty, e.logarithms > 0 { return algebra.joined(algebra.neat(e), isWhole: new.numberInLogarithm != nil) }
        guard let result = Shape(algebra: algebra, budget: budget).of(e, like: new), result.isExact else { return algebra.neat(e) }
        // 9-6x rather than -3(2x-3)
        if result.expr.unsigned.isNegative, result.expr.unsigned.1.factors.contains(where: { $0.terms.count > 1 }), !new.unsigned.isNegative { return algebra.neat(e) }
        // 2A rather than \frac{4A}{2}
        if case .quotient(let a, let b) = result.expr, let n = form(b)?.top.content, n.isInteger, !n.isOne, let c = form(a)?.top.content.divided(by: n), c.isInteger { return algebra.neat(e) }
        return result.expr
    }

    /// The student's own side with one term put right: `2(x-1)-x-3` for `2(x-1)-x+3`, `b-\frac{bx}{a}` for `b-\frac{x}{a}`.
    /// In a formula, `isFormula`, a fraction in it is no repair: `\frac{5}{9}(F-32)` is better than `\frac{5}{9}F-\frac{160}{9}`.
    func mended(_ e: Expr, like new: Expr, isFormula: Bool = false) -> Expr? {
        let terms = new.terms
        guard terms.count > 1, terms.count < 7, new.size(limit: 60) < 60, let whole = form(e), let written = form(new), whole != written, let gap = try? algebra.subtract(whole, written) else { return nil }
        /// The term as it should be, and what it is multiplied by.
        let right = terms.map { term -> (Expr, ratio: Fraction)? in
            guard let f = form(term), !f.isZero, let sum = try? algebra.add(f, gap), !sum.isZero, let ratio = try? algebra.divide(sum, f), ratio.top.terms.count == 1, ratio.bottom.terms.count == 1 else { return nil }
            guard ratio.constant.map({ !isFormula || $0.isInteger }) ?? (e.variables.count > 1) else { return nil }
            return (ratio.constant == Rational(-1) ? term.negated : algebra.signed(algebra.expr(sum)), ratio)
        }
        var places = terms.indices.filter { right[$0] != nil }
        // -x^{2}+6x-9 for -x^{2}-6x+9
        if places.isEmpty, whole.isPolynomial, written.isPolynomial {
            for i in terms.indices { for k in terms.indices.suffix(from: i + 1) where form(.multiply([-2, terms[i] + terms[k]])) == gap {
                return .sum(terms.indices.map { [i, k].contains($0) ? terms[$0].negated : terms[$0] })
            } }
        }
        // 11+3 as 11-3, and 2+y+3y as 2+2y+3y
        if places.count > 1 {
            let turned = places.filter { right[$0]!.ratio.constant == Rational(-1) }
            places = turned.isEmpty ? places.filter { !terms[$0].variables.isEmpty && right[$0]!.ratio.constant?.isInteger == true } : turned
        }
        guard places.count == 1 else { return nil }
        let all = terms.enumerated().map { $0.offset == places[0] ? right[$0.offset]!.0 : $0.element }
        // b-a rather than -a+b
        return .total(all[0].unsigned.isNegative && !terms[0].unsigned.isNegative ? all.filter { !$0.unsigned.isNegative } + all.filter(\.unsigned.isNegative) : all)
    }

    /// `2\cdot 2^{2x}` as `2^{2x+1}`, if there is one such power on the page
    private func onePower(_ e: Expr, like new: Expr) -> Expr? {
        guard case .power(let base, let n) = new, base.rational != nil, !n.variables.isEmpty, n.terms.count > 1 else { return nil }
        var count = Rational.one, exponents: [Expr] = [], b: Rational?
        for f in tidy(e).factors {
            if let c = f.rational { count = c } else if case .power(let u, let m) = f, let value = u.rational, b == nil || b == value { (b, exponents) = (value, exponents + [m]) } else { return nil }
        }
        guard let b, b.isInteger, b > .one else { return nil }
        guard let k = (0..<12).first(where: { b.raised(to: $0) == count }) else { return nil }
        return .power(Expr(b), algebra.neat(.sum(exponents + [Expr(k)])))
    }

    func form(_ e: Expr) -> Fraction? { algebra.form(e) }

    /// The number `k` in `b = k\cdot a`.
    func factor(from a: Expr, to b: Expr) -> Rational? {
        guard let p = form(a), let q = form(b), !p.isZero, !q.isZero, p.atoms == q.atoms else { return nil }
        if p == q { return .one }
        return (try? algebra.divide(q, p))?.constant
    }
}

/// The search for the likeliest slip between two lines.
final class Search {
    let left: Expr, right: Expr, relation: Relation
    /// The line that was written, if it is not solved for a letter.
    let open: Chain?
    /// The letter that it is solved for, and what for.
    let name: String?, values: [Expr]
    private(set) var best: EquationDiagnosis.Found?, score = Int.min
    private let algebra: Algebra
    private lazy var pieces: [[Fraction]] = open.map { $0.exprs.map(pieces) } ?? []
    private lazy var forms: [Fraction?] = open.map { $0.exprs.map(algebra.form) } ?? []

    init(_ left: Expr, _ right: Expr, _ relation: Relation, _ target: EquationDiagnosis.Target, _ algebra: Algebra) {
        (self.left, self.right, self.relation, self.algebra) = (left, right, relation, algebra)
        switch target.asValues {
        case .values(let name, let all): (self.name, values, open) = (name, all, nil)
        case .relation(let chain): (self.name, values, open) = (nil, [], chain)
        case .cases: (self.name, values, open) = (nil, [], nil)
        }
    }

    /// `x = 2`, and `x < 2` as well
    var isSolved: Bool { name != nil || open.map { $0.exprs.contains { $0.name != nil } && $0.exprs.contains(where: \.variables.isEmpty) } == true }

    /// Whether one value is given for a quadratic equation: it may solve a changed one by chance.
    private(set) lazy var isGuess: Bool = {
        guard let name, values.count == 1, !values[0].hasPlusMinus, left.variables.union(right.variables) == [name], let f = algebra.form(left - right) else { return false }
        return f.top.coefficients(in: algebra.atom(.variable(name))).dropFirst().filter { !$0.isZero }.count > 1
    }()

    /// `2x+3 = 11` with `2x = 5` below: 2x stands there as before, so nothing was divided by 2.
    private lazy var keepsFront: Bool = open.map { chain in
        chain.exprs.contains { side in
            side.terms.count == 1 && !side.variables.isEmpty && side.unsigned.1.factors.contains { $0.rational != nil } && [left, right].contains { $0.terms.count > 1 && $0.terms.contains(side) }
        }
    } ?? false

    func note(_ mistake: Mistake, _ bonus: Int, _ right: Chain?, written: String? = nil) {
        guard mistake.weight + bonus > score else { return }
        if mistake.kind == .partOfSideDivided || mistake.kind == .wrongSign && mistake.hint.contains("that is divided by"), keepsFront { return }
        (best, score) = (.init(mistake: mistake, right: right.map(arranged), written: written), mistake.weight + bonus)
    }

    /// Another right line for the same slip.
    func put(_ right: Chain) { best?.right = arranged(right) }

    /// `2v_{0}t` instead of `2tv_{0}` if the letters stand in this order in the lines at hand.
    private func arranged(_ chain: Chain) -> Chain {
        let lines = [left, right] + (open?.exprs ?? values), isTurned = relation == .equal && chain.exprs.count == 2 && chain.exprs[0].isZero && open?.exprs.last?.isZero == true
        return Chain((isTurned ? chain.sides.reversed() : chain.sides).map { side in
            guard let side, case let e = side.expr.arranged(like: lines), e != side.expr else { return side }
            return Side(e)
        }, chain.relations)
    }

    /// The terms with brackets multiplied out, but not put together.
    private func pieces(_ e: Expr) -> [Fraction] {
        e.terms.flatMap { term -> [Fraction] in
            guard let f = algebra.form(term) else { return [] }
            return f.isPolynomial ? f.top.terms.map { Fraction(Poly($0.key, $0.value)) } : [f]
        }
    }

    /// 3 if the sides have the same terms as those that were written, 2 once like terms are put together, 1 with a factor or the other way round.
    func likeness(_ l: Expr, _ r: Expr) -> Int {
        func isSame(_ a: [Fraction], _ b: [Fraction]) -> Bool {
            guard a.count == b.count else { return false }
            var rest = b
            for piece in a {
                guard let i = rest.firstIndex(of: piece) else { return false }
                rest.remove(at: i)
            }
            return true
        }
        guard forms.count == 2 else { return 0 }
        if isSame(pieces(l), pieces[0]), isSame(pieces(r), pieces[1]) { return 3 }
        guard let a = algebra.form(l), let b = algebra.form(r), let m = forms[0], let s = forms[1] else { return 0 }
        if a == m, b == s { return 2 }
        func isMultiple(_ a: Fraction, _ m: Fraction, _ b: Fraction, _ s: Fraction) -> Bool {
            guard a.isZero == m.isZero, b.isZero == s.isZero, let k = a.isZero ? try? algebra.divide(s, b) : try? algebra.divide(m, a), k.constant != nil else { return false }
            return a.isZero || b.isZero || (try? algebra.multiply(k, b)) == s
        }
        return isMultiple(a, m, b, s) || isMultiple(a, s, b, m) ? 1 : 0
    }
}
