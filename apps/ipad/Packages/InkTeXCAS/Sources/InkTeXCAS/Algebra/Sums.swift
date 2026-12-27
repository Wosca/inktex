import Foundation

/// Sums in closed form: `\sum_{k=1}^{n}k^{2} = \frac{n(n+1)(2n+1)}{6}`, `\sum_{k=0}^{\infty}q^{k} = \frac{1}{1-q}`
extension Algebra {
    func sum(_ a: Expr, _ k: String, from: Expr, to: Expr) throws -> Fraction {
        if to == .infinity { return try a.terms.reduce(.zero) { try add($0, try endless($1, k, from)) } }
        let start = try fraction(from), end = try fraction(to)
        if let first = start.constant?.int, let last = end.constant?.int, last - first < 60 {
            guard last > first else { return last == first ? try fraction(a.replacing(k, with: from)) : .zero }
            return try (first...last).reduce(.zero) { try add($0, try fraction(a.replacing(k, with: Expr($1)))) }
        }
        return try a.terms.reduce(.zero) { result, term in
            let body = try fraction(term), n = atom(.variable(k))
            if !body.bottom.atoms.contains(where: { atoms[$0].depends(on: k) }), !body.top.atoms.contains(where: { $0 != n && atoms[$0].depends(on: k) }) {
                let below = try subtract(start, .one)
                return try body.top.coefficients(in: n).enumerated().reduce(result) { sum, part in
                    let (p, c) = part
                    if c.isZero { return sum }
                    let value = try subtract(try powers(p, upTo: end), try powers(p, upTo: below))
                    return try add(sum, try multiply(try Fraction(c, body.bottom), value))
                }
            }
            let ratio = try ratio(term, body, k)
            let value = try divide(try subtract(try fraction(term.replacing(k, with: to + .one)), try fraction(term.replacing(k, with: from))), try subtract(ratio, .one))
            return try add(result, value)
        }
    }

    /// `1^{p}+2^{p}+\cdots+n^{p}`
    private func powers(_ p: Int, upTo n: Fraction) throws -> Fraction {
        func number(_ value: Int) -> Fraction { Fraction(Rational(value)) }
        let next = try add(n, .one), half = try divide(try multiply(n, next), number(2))
        switch p {
        case 0: return n
        case 1: return half
        case 2: return try divide(try multiply(half, try add(n, next)), number(3))
        case 3: return try multiply(half, half)
        default: throw AlgebraFailure.unsupported
        }
    }

    /// The ratio of `c\cdot q^{k}`: every term divided by the one before.
    private func ratio(_ term: Expr, _ body: Fraction, _ k: String) throws -> Fraction {
        let result = try divide(try fraction(term.replacing(k, with: .variable(k) + .one)), body)
        guard !result.atoms.contains(where: { atoms[$0].depends(on: k) }), result != .one else { throw AlgebraFailure.unsupported }
        return result
    }

    private func endless(_ term: Expr, _ k: String, _ from: Expr) throws -> Fraction {
        let ratio = try ratio(term, try fraction(term), k)
        if ratio.atoms.allSatisfy(isConstant), !(abs(expr(ratio).number()) < 1) { throw AlgebraFailure.unsupported }
        return try divide(try fraction(term.replacing(k, with: from)), try subtract(.one, ratio))
    }
}
