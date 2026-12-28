import Foundation

/// Slips with the rules for determinants: `\det(2A) = 2\det A`, `\det(A+B) = \det A+\det B`.
struct DeterminantRules {
    let algebra: Algebra

    /// The rule that was broken if the determinant of `inner` is given as `wrong`.
    func explain(_ inner: Expr, _ wrong: Fraction) -> Mistake? {
        func size(_ e: Expr) -> Fraction? { if case .scalar(let value)? = try? algebra.value(.determinant(e)) { return value } else { return nil } }
        func gives(_ value: @autoclosure () throws -> Fraction) -> Bool { (try? value()) == wrong }
        func mistake(_ hint: String) -> Mistake { Mistake(.determinant, hint, weight: 8) }
        switch inner {
        case .negative(let a):
            guard let d = size(a), gives(-d), case .matrix(let rows)? = try? algebra.value(a) else { return nil }
            return mistake("Each of the $\(rows.count)$ rows changes its sign, so the determinant changes its sign $\(rows.count)$ times.")
        case .product(let all) where all.contains { !$0.hasMatrix }:
            let matrices = Expr.product(all.filter(\.hasMatrix)), factor = Expr.product(all.filter { !$0.hasMatrix })
            guard let d = size(matrices.factors.count == 1 ? matrices.factors[0] : matrices), let c = algebra.form(factor), gives(try algebra.multiply(c, d)), case .matrix(let rows)? = try? algebra.value(inner) else { return nil }
            return mistake("$\\det(cA)=c^{\(rows.count)}\\det A$: each of the $\(rows.count)$ rows brings the factor with it.")
        case .product(let all):
            let sizes = all.compactMap(size)
            guard sizes.count == all.count, gives(try sizes.dropFirst().reduce(sizes[0], algebra.add)) else { return nil }
            return mistake("$\\det(AB)=\\det A\\cdot\\det B$: multiply the two, do not add them.")
        case .sum(let all):
            guard let sizes = try? all.map({ term -> Fraction in
                guard let d = size(term.unsigned.1) else { throw AlgebraFailure.unsupported }
                return term.unsigned.isNegative ? -d : d
            }), gives(try sizes.dropFirst().reduce(sizes[0], algebra.add)) else { return nil }
            return mistake("The determinant of a sum is not the sum of the determinants. Work out the sum first.")
        case .power(let a, let n):
            guard let n = n.int, let d = size(a) else { return nil }
            if n < 0 { return gives(-d) || gives(d) ? mistake("$\\det A^{-1}=\\frac{1}{\\det A}$.") : nil }
            return gives(try algebra.multiply(Fraction(Rational(n)), d)) ? mistake("$\\det A^{\(n)}=(\\det A)^{\(n)}$: a power, not $\(n)$ times as much.") : nil
        case .transpose(let a): return size(a).map { gives(-$0) } == true ? mistake("$\\det A^{T}=\\det A$, with the same sign.") : nil
        default: return nil
        }
    }
}
