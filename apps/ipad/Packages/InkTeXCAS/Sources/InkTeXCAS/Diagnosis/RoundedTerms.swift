import Foundation

extension Calculation {
    /// `\frac{2x+5}{6} = 0.33x+0.38`: the one factor that was not rounded from the right value, if all the others fit.
    func roundedTerm(_ old: Expr, _ new: Expr) -> Diagnosis? {
        guard !new.variables.isEmpty, new.hasDecimals, let a = algebra.form(old), let b = algebra.form(new), a.isPolynomial, b.isPolynomial, a.top.terms.count < 7 else { return nil }
        var terms = new.terms, hint: String?, isRounded = false
        guard terms.count == b.top.terms.count, Set(a.top.terms.keys) == Set(b.top.terms.keys) else { return nil }
        for (i, term) in terms.enumerated() {
            guard let form = algebra.form(term), let (monomial, written) = form.top.terms.first, let exact = a.top.terms[monomial] else { return nil }
            if exact == written { continue }
            guard exact.isNegative == written.isNegative, exact.decimalPlaces.map({ $0 > 1 }) ?? true, let number = decimal(in: term), WrittenNumber(number)?.exact == written.magnitude else { return nil }
            guard case let size = exact.magnitude.double, let right = Rounding.rounded(size, like: number), !right.isZero else { return nil }
            // Cut off or rounded
            if right == number || written.magnitude < exact.magnitude && size - written.magnitude.double < pow(10, -Double(number.decimalPlaces)) {
                isRounded = true
                continue
            }
            guard hint == nil else { return nil }
            let shown = Difference.text(size, number.decimalPlaces + 1), isExact = exact.magnitude.decimalPlaces.map { $0 <= number.decimalPlaces + 1 } ?? false
            let place = monomial.isOne ? "The number on its own" : "The factor of \(algebra.expr(Poly(monomial)).inline)"
            hint = "\(place) is \(isExact ? "" : "about ")$\(exact.isNegative ? "-" : "")\(shown)$, not \((written.isNegative ? number.negated : number).inline)."
            // 0.06x^{2} and not 0.1x^{2}
            if let places = exact.magnitude.decimalPlaces, places <= max(old.decimalPlaces, number.decimalPlaces) + 1 {
                terms[i] = term.replacing(part: number, with: .decimal(exact.magnitude, places: places))
            } else {
                (terms[i], isRounded) = (term.replacing(part: number, with: right), true)
            }
        }
        return hint.map { Diagnosis(mistake: Mistake(.coefficient, $0, weight: 3), correction: (isRounded ? "\\approx " : "") + Expr.total(terms).latex) }
    }

    /// `0.33` in `-0.33x`
    private func decimal(in term: Expr) -> Expr? {
        let all = term.unsigned.1.factors.filter(\.hasDecimals)
        return all.count == 1 && WrittenNumber(all[0]) != nil ? all[0] : nil
    }
}
