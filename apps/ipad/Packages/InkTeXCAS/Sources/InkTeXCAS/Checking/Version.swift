import Foundation

/// Whether an equation with other solutions is still the line above, with a slip in it.
extension Judge {
    // MARK: More solutions, or fewer

    /// Whether a right step can bring in solutions here. Otherwise there is a slip.
    func gains(_ old: Chain, _ new: Chain, _ x: String, _ extra: [Root]) -> Bool {
        let (l, r, m, s) = (old.exprs[0], old.exprs[1], new.exprs[0], new.exprs[1])
        // \frac{x}{x-2} = \frac{2}{x-2} \Rightarrow x = 2: the old line has no value there.
        if extra.contains(where: { EquationDiagnosis.undefined($0, x, old.exprs) != nil }) { return true }
        // \sqrt{x+6} = x \Rightarrow x+6 = x^{2}: it is a solution with another sign.
        if extra.allSatisfy({ isTurned(l, r, x, $0.value) }) { return true }
        // \log_{x} 16 = 2 \Rightarrow x^{2} = 16: a base is positive.
        if [(l, r), (r, l)].contains(where: { if case .log(let base, let u) = $0.0 { return base.depends(on: x) && Solver.isMultiple(Chain(.raise(base, $0.1), .equal, u), new) } else { return false } }) { return true }
        // x = 3 \Rightarrow x^{2} = 3x: a factor that can be zero, on both sides.
        guard let f = algebra.form(l - r), let g = algebra.form(m - s), !f.isZero, let ratio = try? algebra.divide(g, f), ratio.isPolynomial else { return false }
        let factor = algebra.expr(ratio)
        return [(m, s), (s, m)].contains { isSame($0.0, factor * l) && isSame($0.1, factor * r) } || [(m, s), (s, m)].contains { isSame($0.0.negated, factor * l) && isSame($0.1.negated, factor * r) }
    }

    /// Whether the two sides are equal once a root, or a whole side, changes its sign.
    func isTurned(_ l: Expr, _ r: Expr, _ x: String, _ value: Double) -> Bool {
        var roots: [Expr] = []
        for side in [l, r] {
            side.visit { e in
                switch e {
                case .root(let u, let n) where u.depends(on: x) && n.int.map({ $0 % 2 == 0 }) == true, .power(let u, let n) where u.depends(on: x) && n.rational.map({ !$0.isInteger }) == true: if !roots.contains(e) { roots.append(e) }
                case .function(.abs, let u) where u.depends(on: x): if !roots.contains(e) { roots.append(e) }
                default: break
                }
            }
        }
        guard roots.count < 5 else { return true }
        func isEqual(_ a: Expr, _ b: Expr) -> Bool { Solver.holds(a, b, x, value) == true }
        if !l.isZero, !r.isZero, isEqual(l, r.negated) { return true }
        for turned in 1..<max(2, 1 << roots.count) where !roots.isEmpty {
            func turn(_ e: Expr) -> Expr { roots.indices.reduce(e) { e, i in turned >> i & 1 == 1 ? e.replacing(part: roots[i], with: .negative(roots[i])) : e } }
            if isEqual(turn(l), turn(r)) { return true }
        }
        return false
    }

    /// Solutions go when a factor is divided away, as in `x^{2} = 5x \to x = 5`. Other terms are a slip. A rounded solution leaves no exact factor.
    func isDivided(_ old: Chain, _ new: Chain) -> Bool {
        guard !new.exprs.contains(where: \.hasDecimals), new.solvedName == nil, let f = algebra.form(old.exprs[0] - old.exprs[1]), let g = algebra.form(new.exprs[0] - new.exprs[1]), !g.isZero, f.isPolynomial, g.isPolynomial, f.atoms == g.atoms, f.atoms.count == 1 else { return true }
        return (try? algebra.divide(f, g))?.isPolynomial ?? true
    }

    /// Whether the same was done to both sides: `x^{2} = 5x \to x = 5`, `x^{2}+2x+1 = 9 \to x+1 = 3`.
    func isDividedCleanly(_ old: Chain, _ new: Chain) -> Bool {
        let (l, r, m, s) = (old.exprs[0], old.exprs[1], new.exprs[0], new.exprs[1])
        if m.isZero || s.isZero || algebra.form(m * r - s * l)?.isZero == true { return true }
        return EquationDiagnosis.ratio(l, r, m ^ 2, s ^ 2) != nil
    }

    // MARK: Versions

    /// `x^{2} = 9` below `x^{2} = 4`: nobody writes a line again only to change one number, so this is the next exercise.
    func isNextExercise(_ new: Claim, _ old: Claim) -> Bool {
        guard let a = old.chain, let b = new.chain, a.isEquation, b.isEquation, a.sides.count == 2, b.sides.count == 2, !isWorkedOut(a, b), zip(a.exprs, b.exprs).allSatisfy({ $0 == $1 || $0.rational != nil && $1.rational != nil || hasSameShape($0, $1) }) else { return false }
        let changed = zip(a.exprs, b.exprs).flatMap { old, new in zip(old.terms, new.terms).filter { $0 != $1 } }
        guard changed.count == 1, case let (was, is_) = changed[0], !was.variables.isEmpty else { return changed.count == 1 }
        // -2x = 6 \to 2x = 6 is a slip, and so is \frac{2}{3}x = 8 \to 2x = 8.
        func hasFraction(_ e: Expr) -> Bool { e.contains { $0.rational?.isInteger == false } }
        return !(a.exprs.allSatisfy { $0.terms.count == 1 } && was == is_.negated) && hasFraction(was) == hasFraction(is_)
    }

    /// `\cos x = \frac{5}{\sqrt{5}\sqrt{10}}`, and below it `\cos x = \frac{1}{2}`: only the number was worked out.
    func isWorkedOut(_ old: Chain, _ new: Chain) -> Bool {
        guard old.sides.count == 2, new.sides.count == 2, old.exprs.count == 2, new.exprs.count == 2, old.exprs[0] == new.exprs[0], !old.exprs[0].variables.isEmpty, old.exprs[1].variables.isEmpty, new.exprs[1].variables.isEmpty, old.exprs[1] != new.exprs[1], !isPlain(old.exprs[1]), let f = algebra.form(old.exprs[1]) else { return false }
        // P(A) = \frac{3}{6} and P(A) = \frac{2}{6} belong to two experiments.
        if case .quotient(let a, let b) = old.exprs[1].unsigned.1, a.int != nil, let below = b.int, case .quotient(_, let new) = new.exprs[1].unsigned.1, new.int ?? 0 >= below { return false }
        return algebra.expr(f) != old.exprs[1]
    }

    /// Whether an equation in one unknown takes up enough of the line above to be a step from it, not the next exercise.
    func isVersion(_ old: Chain, _ new: Chain) -> Bool {
        guard old.sides.count == 2, new.sides.count == 2, !Solver.isMultiple(old, new) else { return false }
        let (l, r, m, s) = (old.exprs[0], old.exprs[1], new.exprs[0], new.exprs[1])
        for (a, b) in [(m, s), (s, m)] {
            for (p, q) in equations.moves(l, r).flatMap({ [$0, ($0.1, $0.0)] }) {
                // One side is what it should be, and the other is made of the same letters.
                guard !a.isZero, isSame(a, p), q.variables == b.variables else { continue }
                if !p.variables.isEmpty && !old.exprs.contains(a) { return true }
                if isWork(q), isAlike(q, b) { return true }
            }
        }
        // (4-x)(3-x)-2 = 0 \to x^{2}+7x+10 = 0
        guard s.isZero, let f = algebra.form(l - r), let g = algebra.form(m), f.isPolynomial, g.isPolynomial, f.atoms == g.atoms, f.atoms.count == 1, !r.isZero || isWork(l) || isWork(m) else { return false }
        if isAlike(l - r, m) { return true }
        // x^{3}-x = 0 \to x^{2}(x-1) = 0 has a factor in common.
        guard l.terms.count > 1, m.factors.count > 1, f.top.leading.key == g.top.leading.key, f.top.leading.value == g.top.leading.value, let ratio = try? algebra.divide(f, g) else { return false }
        return ratio.bottom.leading.key.degree < g.top.leading.key.degree
    }

    /// Whether a formula is of another kind than the one above, so that no slip leads there: about sizes only, with matrices, or with two letters exchanged.
    func isOther(_ old: Claim, _ new: Claim) -> Bool {
        func hasSize(_ claim: Claim) -> Bool { claim.contains { (e: Expr) in if case .function(.abs, _) = e { return true } else { return false } } }
        // D^{\frac{1}{2}}LD^{-\frac{1}{2}}: nobody writes numbers like this.
        func isWrapped(_ e: Expr) -> Bool {
            guard case .product(let all) = e, let first = all.first, let last = all.last, all.count > 2 else { return false }
            func base(_ e: Expr) -> Expr { if case .power(let base, _) = e { return base } else { return e } }
            return base(first) == base(last) && !base(first).variables.isEmpty
        }
        if hasSize(new) && !hasSize(old) || old.contains(where: isWrapped) || new.contains(where: isWrapped) { return true }
        let names = old.variables.sorted()
        guard names.count == 2, new.variables == old.variables, old.exprs.contains(where: { $0.terms.count > 1 }) else { return false }
        func turned(_ e: Expr) -> Expr { e.replacing(names[0], with: .variable("\\varsigma")).replacing(names[1], with: .variable(names[0])).replacing("\\varsigma", with: .variable(names[1])) }
        return old.exprs.map(turned) == new.exprs
    }

    private func isSame(_ a: Expr, _ b: Expr) -> Bool { algebra.form(a).map { $0 == algebra.form(b) } ?? (a == b) }

    /// Whether there are brackets to multiply out or terms to put together.
    private func isWork(_ e: Expr) -> Bool {
        guard let f = algebra.form(e) else { return true }
        return !f.isPolynomial || f.top.terms.count != e.terms.count || e.terms.contains { $0.unsigned.1.factors.contains { $0.terms.count > 1 || { if case .power(let base, _) = $0 { return base.terms.count > 1 } else { return false } }($0) } }
    }

    /// Polynomials that agree in all terms but one, or up to signs.
    private func isAlike(_ a: Expr, _ b: Expr) -> Bool {
        guard let f = algebra.form(a), let g = algebra.form(b), f.isPolynomial, g.isPolynomial, f.atoms == g.atoms else { return false }
        let keys = Set(f.top.terms.keys).union(g.top.terms.keys), same = keys.filter { f.top.terms[$0] == g.top.terms[$0] }, turned = keys.filter { f.top.terms[$0]?.magnitude == g.top.terms[$0]?.magnitude }
        return same.contains { !$0.isOne } && (same.count >= keys.count - 1 || turned.count == keys.count)
    }
}
