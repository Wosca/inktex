import Foundation

/// The terms of a numerator were cancelled one by one until only numbers were left: `\frac{4x+8}{x+2} = 4+8`.
struct CancelledTerms {
    let algebra: Algebra

    /// How a number on the student's line comes from its term in the numerator.
    private enum Way { case divided, untouched, cancelled(Expr) }

    func explain(_ old: Expr, _ new: Expr) -> Diagnosis? {
        // \frac{x(x+3)}{x^{2}} = 1+3: one x is gone first.
        if case .quotient(let a, let b) = old.unsigned.1, a.terms.count == 1, a.factors.contains(where: { $0.terms.count > 1 }), b.terms.count == 1, new.variables.isEmpty, new.terms.count > 1, let short = algebra.form(old).map(algebra.expr), case .quotient(let top, _) = short.unsigned.1, top.terms.count > 1, var found = explain(short, new) {
            found.mistake.hint = "After cancelling, this is \(short.inline). " + found.mistake.hint
            return found
        }
        guard case .quotient(let a, let b) = old.unsigned.1, new.variables.isEmpty, !old.variables.isEmpty, a.terms.count > 1, a.terms.count == new.terms.count, a.terms.count < 5 else { return nil }
        let tops = old.unsigned.isNegative ? a.terms.map(\.negated) : a.terms, written = new.terms
        var ways: [Way] = []
        for (top, number) in zip(tops, written) {
            guard let way = way(from: top, over: b, to: number) else { return nil }
            ways.append(way)
        }
        guard let i = ways.firstIndex(where: { if case .divided = $0 { return false } else { return true } }) else { return nil }
        func found(_ hint: String, _ right: Expr?) -> Diagnosis { Diagnosis(mistake: Mistake(.illegalCancel, hint, weight: 7), right: right) }
        guard b.terms.count == 1 else {
            guard let short = algebra.form(old), let below = algebra.form(b), short.bottom.terms.count < below.top.terms.count || short.isPolynomial else {
                let part = ways.compactMap { way -> Expr? in if case .cancelled(let part) = way, !part.variables.isEmpty { return part } else { return nil } }.first
                return part.map { found("Only factors cancel, not terms: \($0.unsigned.1.inline) is part of a sum.", nil) }
            }
            return found("A fraction cannot be divided term by term. Factorise \(a.inline) first, then cancel the common factor.", algebra.expr(short))
        }
        func over(_ top: Expr) -> Expr { algebra.form(.quotient(top, b)).map(algebra.expr) ?? .quotient(top, b) }
        let top = tops[i].unsigned.1, right = Expr.total(tops.map(over))
        if case .untouched = ways[i] { return found("Dividing by \(b.inline) changes every term of the numerator: \(top.inline) has to be divided as well.", right) }
        return found("Check \(Expr.quotient(top, b).inline): it is \(over(top).inline), not \(written[i].unsigned.1.inline).", right)
    }

    private func way(from top: Expr, over b: Expr, to number: Expr) -> Way? {
        guard let value = algebra.form(number), !value.isZero else { return nil }
        if algebra.form(.quotient(top, b)) == value { return .divided }
        let isSum = b.terms.count > 1
        // \frac{4x-8}{x-2} = 4-4: the sign got lost as well.
        func fits(_ e: Expr) -> Bool { algebra.form(e) == value || isSum && algebra.form(e.negated) == value }
        if fits(top) { return .untouched }
        return (isSum ? b.terms : b.factors).first { !$0.isOne && fits(.quotient(top, $0)) }.map(Way.cancelled)
    }
}
