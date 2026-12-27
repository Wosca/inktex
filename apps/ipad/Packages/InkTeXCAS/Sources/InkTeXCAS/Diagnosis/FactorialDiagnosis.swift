import Foundation

/// A quotient of factorials that was not cancelled right: `\frac{(n+2)!}{n!} = n+2`.
struct FactorialDiagnosis {
    let algebra: Algebra

    /// Writes the larger factorial out as far as the smaller one. Also what is left then.
    func explain(_ old: Expr) -> (mistake: Mistake, right: Expr)? {
        guard case .quotient(let top, let bottom) = old.unsigned.1, let n = Self.inside(top), let m = Self.inside(bottom), let gap = algebra.form(n - m)?.constant?.int, (1...4).contains(abs(gap)) else { return nil }
        let (large, small) = gap > 0 ? (n, m) : (m, n)
        let factors = (0..<abs(gap)).map { i in algebra.form(large - Expr(i)).map(algebra.expr) ?? large - Expr(i) }
        let rest = Expr.function(.factorial, small)
        let product = Expr.product(factors + [rest]).latex.replacingOccurrences(of: "\\right)" + rest.latex, with: "\\right)\\cdot " + rest.latex)
        func others(_ e: Expr) -> [Expr] { e.factors.filter { if case .function(.factorial, _) = $0 { return false } else { return true } } }
        let right = Expr.divide(.times(others(top) + (gap > 0 ? factors : [])), .times(others(bottom) + (gap > 0 ? [] : factors)))
        let mistake = Mistake(.counting, "\(Expr.function(.factorial, large).inline) is $\(product)$, so \(Expr.times(factors).inline) is left \(gap > 0 ? "above" : "below") when \(rest.inline) cancels.", weight: 5)
        return (mistake, old.unsigned.isNegative ? .negative(right) : right)
    }

    /// `n+2` in `(n+2)!`, if that is the only factorial.
    private static func inside(_ e: Expr) -> Expr? {
        let found = e.factors.compactMap { factor -> Expr? in if case .function(.factorial, let n) = factor { return n } else { return nil } }
        return found.count == 1 ? found[0] : nil
    }
}
