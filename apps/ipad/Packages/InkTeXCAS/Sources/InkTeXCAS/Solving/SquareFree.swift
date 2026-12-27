import Foundation

/// Polynomials with rational coefficients, constant first.
extension Solver {
    /// The same roots, but each of them only once: `x^{2}-5x+6` for `(x-2)^{3}(x-3)`. Approximation finds equal roots only roughly.
    static func squareFree(_ c: [Rational]) -> [Rational] {
        guard c.count > 3, c.last?.isZero == false else { return c }
        var (a, b) = (c, slope(c))
        while b.count > 1 { (a, b) = (b, divided(a, by: b).rest) }
        // A number is left: nothing is shared.
        return b.isEmpty && a.count > 1 ? divided(c, by: a).quotient : c
    }

    private static func slope(_ c: [Rational]) -> [Rational] { c.enumerated().dropFirst().map { Rational($0.offset) * $0.element } }

    private static func divided(_ a: [Rational], by b: [Rational]) -> (quotient: [Rational], rest: [Rational]) {
        var rest = a, quotient = Array(repeating: Rational.zero, count: max(a.count - b.count + 1, 0))
        while rest.count >= b.count, let top = rest.last, let factor = top.divided(by: b[b.count - 1]) {
            let shift = rest.count - b.count
            quotient[shift] = factor
            for i in b.indices { rest[shift + i] = rest[shift + i] - factor * b[i] }
            rest.removeLast()
        }
        while rest.last?.isZero == true { rest.removeLast() }
        return (quotient, rest)
    }
}
