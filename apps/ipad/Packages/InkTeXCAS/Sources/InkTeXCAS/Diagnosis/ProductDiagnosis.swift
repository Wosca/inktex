import Foundation

/// Brackets that were multiplied out: `3x(2x-4) = 6x^{2}-12`, `(x^{2}+1)(x-3) = x^{2}-3x^{2}+x-3`.
struct ProductDiagnosis {
    let algebra: Algebra

    /// One product has the right number in front and the wrong letters.
    func letters(_ old: Expr, _ new: Expr) -> Mistake? {
        guard new.terms.count > 1, let p = algebra.form(old), let q = algebra.form(new), p.isPolynomial, q.isPolynomial, case let gap = p.top - q.top, gap.terms.count == 2 else { return nil }
        let written = new.openedTerms.compactMap { algebra.form($0) }
        for term in old.terms.filter({ $0.unsigned.1.factors.count > 1 && $0.unsigned.1.factors.contains { $0.terms.count > 1 } }).flatMap(\.openedTerms) {
            guard let f = algebra.form(term), f.isPolynomial, f.top.terms.count == 1, let (m, c) = f.top.terms.first, case let other = f.top - gap, other.terms.count == 1, let (n, d) = other.terms.first, c == d, m != n, written.contains(Fraction(other)) else { continue }
            let isExponent = Set(m.powers.map(\.atom)) == Set(n.powers.map(\.atom))
            // 2a\cdot b, not 2ab
            let factors = term.unsigned.1.factors, shown = "$\(term.unsigned.isNegative ? "-" : "")\(Expr.times(Array(factors.dropLast())).latex)\\cdot \(factors.last!.latex)$"
            return Mistake(isExponent ? .multipliedExponents : .partialDistribution, "Check the \(isExponent ? "exponent" : "letters"): \(shown) is \(algebra.expr(f).inline), not \(algebra.expr(Fraction(other)).inline).", weight: 5)
        }
        return nil
    }

    /// Which products are needed, if nothing says what went wrong: `(a+b)(c+d) = ab+cd`. This does not prove that something is wrong.
    func pairs(_ old: Expr, _ new: Expr) -> Mistake? {
        let factors = old.unsigned.1.factors, sums = factors.filter { $0.terms.count > 1 }, single = factors.filter { $0.terms.count == 1 }
        guard !new.isProductOfSums, !new.isFractional, !new.variables.isEmpty, algebra.form(new)?.isPolynomial == true, (1...2).contains(sums.count), sums.count == 1 || single.isEmpty, sums.allSatisfy({ $0.terms.count < 4 }), old.size(limit: 30) < 24, single.allSatisfy({ !$0.isFractional }) else { return nil }
        let isMinus = old.unsigned.isNegative, front = isMinus ? Expr.times(single).negated : Expr.times(single)
        func list(_ all: [Expr]) -> String { all.dropLast().map(\.inline).joined(separator: ", ") + " and " + all.last!.inline }
        if sums.count == 1 {
            guard !single.isEmpty, sums[0].variables.count + front.variables.count > 0 else { return nil }
            return Mistake(.partialDistribution, "Multiply every term in the brackets by \(front.inline), one after the other: \(list(sums[0].terms)).", weight: 1)
        }
        let (a, b) = (sums[0].terms, sums[1].terms)
        guard a.count == 2 else { return Mistake(.crossTerm, "Multiply each term in the first brackets with each term in the second. That gives $\(a.count)\\cdot \(b.count)$ products.", weight: 1) }
        return Mistake(.crossTerm, "Multiply each term with each term: \(a[0].inline) times \(list(b)), then \(a[1].inline) times \(list(b)).", weight: 1)
    }
}
