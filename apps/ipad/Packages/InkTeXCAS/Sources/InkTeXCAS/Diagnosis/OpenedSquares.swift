import Foundation

/// `(x-1)^{2}+(x+3)^{2}` as `x^{2}+1+x^{2}+9`: every square is opened without its middle term.
struct OpenedSquares {
    /// `x^{2}+1` and `x^{2}-1` for `(x-1)^{2}`
    let results: [Expr]
    let count: Int
    let mistake: Mistake

    init?(_ e: Expr, _ algebra: Algebra) {
        func bases(_ e: Expr) -> [Expr] {
            if case .power(.sum(let terms), 2) = e { return terms.count == 2 ? [.sum(terms)] : [] }
            return e.children.flatMap(bases)
        }
        let found = bases(e)
        guard let first = found.first else { return nil }
        func opened(keepsSign: Bool) -> Expr {
            e.map { part in
                guard case .power(.sum(let terms), 2) = part, terms.count == 2 else { return part }
                return .sum(terms.map { term in
                    let (isNegative, size) = term.unsigned, square = Expr.power(size, 2)
                    return isNegative && keepsSign ? .negative(square) : square
                })
            }
        }
        let square = Expr.power(first, 2), right = algebra.form(square).map(algebra.expr) ?? square
        (count, results) = (found.count, [opened(keepsSign: false), opened(keepsSign: true)])
        mistake = Mistake(.powerOfSum, "A squared bracket also has a middle term: \(square.inline) is \(right.inline).", weight: 7)
    }
}
