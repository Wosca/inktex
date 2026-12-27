import Foundation

/// Putting the bounds in: `[F(x)]_{a}^{b} = F(b)-F(a)`, and what goes wrong there.
struct BoundsDiagnosis {
    private let algebra: Algebra
    private let budget: Budget
    /// The factor in front of the brackets.
    private let front: Expr
    private let body: Expr, x: String
    private let upper: End, lower: End
    /// Whether the antiderivative stands on the page, rather than only the integral.
    private let isWritten: Bool

    /// The antiderivative at one of the bounds, term by term.
    private struct End {
        var point: Expr
        var parts: [Expr]
        var value: Expr
    }

    init?(_ old: Expr, algebra: Algebra, budget: Budget) {
        let factors = old.unsigned.1.factors, inner = factors.filter(\.hasBounds)
        guard inner.count == 1, !factors.contains(where: { $0 != inner[0] && $0.usesCalculus }) else { return nil }
        switch inner[0] {
        case .evaluated(let a, let x, let from?, let to):
            guard !a.usesCalculus, let upper = Self.end(a, x, to, from, algebra), let lower = Self.end(a, x, from, to, algebra) else { return nil }
            (body, self.x, self.upper, self.lower, isWritten) = (a, x, upper, lower, true)
        case .integral(let a, let x, let from?, let to?):
            guard let f = a.antiderivative(by: x, algebra).map({ algebra.written($0, by: x) }), let upper = Self.end(f, x, to, from, algebra), let lower = Self.end(f, x, from, to, algebra) else { return nil }
            (body, self.x, self.upper, self.lower, isWritten) = (f, x, upper, lower, false)
        default: return nil
        }
        (self.algebra, self.budget) = (algebra, budget)
        let rest = Expr.times(factors.filter { $0 != inner[0] })
        front = old.unsigned.isNegative ? rest.isOne ? .minusOne : .negative(rest) : rest
    }

    private static func end(_ f: Expr, _ x: String, _ point: Expr, _ other: Expr, _ algebra: Algebra) -> End? {
        func value(_ e: Expr) -> Expr? {
            let direct = e.replacing(x, with: point)
            if !point.isInfinite {
                if direct.isUndefined { return nil }
                guard direct.variables.isEmpty else { return point.variables.isEmpty ? direct.neat : direct }
                if let f = algebra.form(direct) { return algebra.expr(f) }
                // x\ln x at 0
                return direct.number().isNaN ? e.exactLimit(by: x, to: point, side: other.number() > point.number() ? 1 : -1, algebra).flatMap { $0.isInfinite ? nil : $0 } : direct
            }
            guard direct.variables.isEmpty else { return nil }
            var env = Env()
            let limit = Expr.evaluated(e, by: x, from: nil, to: point).lanes(&env).v[0]
            return limit.isFinite ? Solver.written(limit) : nil
        }
        let parts = f.terms.compactMap(value), whole = Expr.add(parts)
        guard parts.count == f.terms.count, parts.count < 8 else { return nil }
        return End(point: point, parts: parts, value: whole.variables.isEmpty ? algebra.form(whole).map(algebra.expr) ?? whole : whole)
    }

    private func isSame(_ a: Expr, _ b: Expr) -> Bool { a == b || budget.check() && Compare.values(a, b).isEqual }

    func explain(_ new: Expr) -> Diagnosis? {
        guard !new.usesCalculus, !new.hasMatrix, !new.contains(where: { if case .series = $0 { return true } else { return false } }) else { return nil }
        // \int_{0}^{2}x^{2}\,dx = \frac{8}{3}+C
        let known = [body, front, upper.point, lower.point].variables, constants = new.terms.filter { $0.name.map { Expr.isConstantOfIntegration($0) && !known.contains($0) } == true }
        if constants.count == 1, new.terms.count > 1 {
            let rest = Expr.total(new.terms.filter { $0 != constants[0] })
            return Diagnosis(mistake: Mistake(.missingConstant, "With bounds there is no $+\\,\(constants[0].latex)$: it cancels in $F(b)-F(a)$.", weight: 6), right: isSame(rest, .multiply([front, upper.value - lower.value])) ? rest : nil)
        }
        // 2(8-1) for 2[x^{3}]_{1}^{2}: only the brackets matter.
        var written = new, isInside = front.isOne
        if !isInside, let sum = new.unsigned.1.factors.first(where: { $0.terms.count > 1 }), isSame(new.replacing(part: sum, with: .one), front) { (written, isInside) = (sum, true) }
        let k = isInside ? Expr.one : front
        func scaled(_ e: Expr) -> Expr { k.isOne ? e : k == .minusOne ? e.negated : algebra.form(.multiply([k, e])).map(algebra.expr) ?? .multiply([k, e]) }
        let p = scaled(upper.value), q = scaled(lower.value), tops = upper.parts.map(scaled), bottoms = lower.parts.map(scaled)
        guard isWritten || written.terms.count > 1, let mistake = mistake(written, p, q, tops, bottoms) else { return nil }
        let isLong = written.terms.reduce(0) { $0 + $1.unsigned.1.terms.count } > 2 && bottoms.count > 1
        let difference = isLong ? Expr.sum([.total(tops), .negative(.total(bottoms))]) : Expr.sum([p, .negative(q)])
        let isNumber = written.terms.count == 1
        let whole = isInside && !front.isOne ? Expr.multiply([front, difference]) : difference
        if isNumber, whole.variables.isEmpty { return Diagnosis(mistake: mistake, right: algebra.form(whole).map(algebra.expr)) }
        // 1-0 for 0-1
        let isSpelledOut = written.terms.count > 1 && written.terms.contains(where: \.isZero)
        let right = q.isZero && !isSpelledOut ? isInside && !front.isOne ? .multiply([front, p]) : p : whole
        return Diagnosis(mistake: mistake, correction: right.latex, right: right)
    }

    private func mistake(_ written: Expr, _ p: Expr, _ q: Expr, _ tops: [Expr], _ bottoms: [Expr]) -> Mistake? {
        let terms = written.terms, hasBrackets = terms.contains { $0.unsigned.1.terms.count > 1 }, sum = Expr.add([p, q]), place = "$\(x)=\(lower.point.latex)$"
        guard !isSame(written, .add([p, q.negated])) else { return nil }
        let isNegative = q.variables.isEmpty && q.unsigned.isNegative
        // 8-4-1-2 for (8-4)-(1-2)
        if bottoms.count > 1, bottoms.dropFirst().contains(where: { !$0.isZero }), !hasBrackets, terms.count > tops.count, isSame(written, .add([p, bottoms[0].negated] + bottoms.dropFirst())) {
            return Mistake(.wrongSign, "The minus sign belongs to the whole value at the lower bound. Put \(Expr.total(bottoms).inline) in brackets before you subtract it.", weight: 6)
        }
        if !q.isZero {
            let isAdded = isSame(written, sum), isSwapped = isSame(written, .add([q, p.negated]))
            if isSwapped, !(isAdded && (terms.count > 1 ? isSame(terms[0], p) : p.isZero)) { return Mistake(.boundsSwapped, "The upper bound comes first: $F(b)-F(a)$.", weight: 5) }
            if isAdded {
                return isNegative ? Mistake(.wrongSign, "The value at the lower bound is negative: for \(place) it is \(q.inline). Subtracting it means adding \(q.negated.inline).", weight: 6)
                    : Mistake(.wrongSign, "Subtract the value at the lower bound: $F(b)-F(a)$.", weight: 5)
            }
            if isSame(written, p) { return Mistake(.integral, "The value at the lower bound \(lower.point.inline) has to be subtracted. It is not $0$ here.", weight: 5) }
        }
        // 0-1 for 1-0
        if q.isZero, terms.count > 1, isSame(terms[0], .zero), isSame(written, p.negated) { return Mistake(.boundsSwapped, "The upper bound comes first: $F(b)-F(a)$.", weight: 6) }
        // One of the two values is right.
        guard terms.count > 1 else { return isWritten && q.isZero ? slip(terms, upper, p, tops, false) : nil }
        for i in 1..<terms.count {
            let first = Array(terms[..<i]), last = terms[i...].map(\.negated)
            let isTop = isSame(.total(first), p), isBottom = isSame(.total(last), q)
            guard isTop != isBottom else { continue }
            // -(1-2) is one term.
            let own = (isTop ? last : first).flatMap(\.terms)
            return isWritten ? slip(own, isTop ? lower : upper, isTop ? q : p, isTop ? bottoms : tops, isTop) : nil
        }
        // 1+\frac{1}{3} for [x-\frac{x^{3}}{3}]_{0}^{1}: nothing comes from the lower bound.
        guard isWritten, q.isZero, terms.count == tops.count else { return nil }
        // 9-27 for 9-\frac{27}{3} lacks a division.
        let isUndivided = zip(terms, tops).contains { own, right in !right.isZero && algebra.form(.quotient(own, right))?.constant.map { $0.isInteger && !$0.isNegative && !$0.isOne } == true }
        return isUndivided ? nil : slip(terms, upper, p, tops, false)
    }

    /// The terms of one end next to what they should be.
    private func slip(_ own: [Expr], _ end: End, _ value: Expr, _ parts: [Expr], _ isLower: Bool) -> Mistake? {
        let place = "$\(x)=\(end.point.latex)$"
        if own.count == parts.count, own.count > 1, body.terms.count == own.count {
            let wrong = own.indices.filter { !isSame(own[$0], parts[$0]) }
            if wrong.count == 1 { return Mistake(.substitution, "For \(place) the term \(body.terms[wrong[0]].inline) is \(parts[wrong[0]].inline), not \(own[wrong[0]].inline).", weight: 5) }
        }
        let total = Expr.total(own)
        guard front.isOne, total.size(limit: 20) < 20, body.size(limit: 40) < 40 else { return nil }
        return Mistake(.substitution, "Check the \(isLower ? "lower" : "upper") bound: for \(place), \(body.inline) is \(value.inline), not \(total.inline).", weight: 5)
    }
}
