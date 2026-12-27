import Foundation

/// `ax^{2}+bx+c = 0` divided by the letter `a`, with a slip on the way. A number that both sides are divided by is found together with the other slips.
extension EquationDiagnosis {
    func lettered(_ left: Expr, _ right: Expr, _ relation: Relation, _ target: Target) -> Found? {
        guard !isScaled, case .relation(let new) = target, new.isEquation, relation == .equal, new.exprs.count == 2, case let names = left.variables.union(right.variables), names.count > 1, names.isSuperset(of: new.variables), !left.usesCalculus, !right.usesCalculus,
              let old = form(left - right), let now = form(new.exprs[0] - new.exprs[1]), !old.isZero, !now.isZero else { return nil }
        for x in ["x", "y", "z", "t"] + names.sorted() where names.contains(x) && now.top.coefficients(in: algebra.atom(.variable(x))).count > 1 && budget.check() {
            guard let a = front(old, x), let b = front(now, x), a.degree == b.degree, a.degree > 0, let quotient = form(.quotient(a.front, b.front)), quotient.constant == nil, case let (isTurned, q) = algebra.expr(quotient).unsigned, !q.depends(on: x), Self.isLikelyFactor(q) else { continue }
            func divided(_ t: Expr) -> Expr { t.isZero ? t : algebra.neat(.quotient(t, q)) }
            var below: Expr?
            if case .quotient(let p, let q) = q, p.isOne { below = q }
            // Only what was a factor before can have been divided by, and only what was below can have been multiplied by.
            func isFactor(_ q: Expr, _ whole: Poly?) -> Bool { form(q)?.isPolynomial == true && whole.flatMap { form(.quotient(algebra.expr($0), q)) }?.isPolynomial == true }
            guard below.map({ isFactor($0, old.bottom) }) ?? (isFactor(q, form(a.front)?.top) || right == q) else { continue }
            let verb = below == nil ? "divide" : "multiplie", all = below ?? q
            let (l, r) = (left.terms, right.terms), whole = Chain(.total(l.map(divided)), relation, .total(r.map(divided)))
            func says(_ l: Expr, _ r: Expr) -> Bool { Self.ratio(l, r, new.exprs[0], new.exprs[1]).map { abs(abs($0) - 1) < 1e-9 } == true }
            func found(_ mistake: Mistake) -> Found { Found(mistake: mistake, right: whole) }
            // amx = k for a = -\frac{k}{mx}
            if !right.isZero, says(whole.exprs[0], whole.exprs[1].negated) {
                return found(Mistake(.wrongSign, "\(below == nil ? "Dividing" : "Multiplying") by \(all.inline) does not change the sign: the minus is still there.", weight: 6))
            }
            guard !isTurned else { continue }
            if !right.isZero, says(whole.exprs[0], right) || says(left, whole.exprs[1]) { return found(Mistake(.oneSided, "Only one side was \(verb)d by \(all.inline). \(below == nil ? "Divide" : "Multiply") both sides.", weight: 7)) }
            for (side, terms) in [l, r].enumerated() {
                for (i, t) in terms.enumerated() where !t.isZero && terms.count + (side == 0 ? r : l).filter({ !$0.isZero }).count > 1 {
                    let part = Expr.total(terms.enumerated().map { $0.offset == i ? $0.element : divided($0.element) })
                    if side == 0 ? says(part, whole.exprs[1]) : says(whole.exprs[0], part) { return found(Mistake(below == nil ? .partOfSideDivided : .clearedOneTerm, "\(below == nil ? "Divide" : "Multiply") every term by \(all.inline), also \(t.unsigned.1.inline).", weight: 7)) }
                }
            }
            var inner = self
            inner.isScaled = true
            if var slip = inner.explain(whole, target), slip.mistake.weight >= 3 {
                slip.mistake.hint = slip.mistake.hint.replacingOccurrences(of: "The line above has", with: "After \(below == nil ? "dividing" : "multiplying") by \(all.inline), the line has")
                return slip
            }
        }
        return nil
    }

    /// Nobody divides by `\frac{\sin\theta}{\theta}`: there `\sin\theta` was taken as `\theta`. For a quotient of letters, the page may know what they are.
    private static func isLikelyFactor(_ q: Expr) -> Bool {
        var inside: Set<String> = []
        let outside = q.map { node -> Expr in
            guard case .function(_, let u) = node else { return node }
            inside.formUnion(u.variables)
            return .one
        }.variables
        guard inside.isDisjoint(with: outside) else { return false }
        if case .quotient(let a, let b) = q { return a.variables.isEmpty || b.variables.isEmpty }
        return true
    }

    /// What stands in front of the highest power of a letter.
    private func front(_ f: Fraction, _ x: String) -> (front: Expr, degree: Int)? {
        let all = f.top.coefficients(in: algebra.atom(.variable(x)))
        guard let last = all.last, !last.isZero, f.bottom.coefficients(in: algebra.atom(.variable(x))).count < 2 else { return nil }
        return (.quotient(algebra.expr(last), algebra.expr(f.bottom)), all.count - 1)
    }
}
