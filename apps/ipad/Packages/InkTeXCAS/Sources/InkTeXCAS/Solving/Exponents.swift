import Foundation

/// Equations with the unknown in an exponent, whose other numbers are no plain fractions.
extension Solver {
    /// `e^{4x} = 2e^{7}`, `1.01^{t} = 3`, `2000\cdot 1.01^{t} = 500\cdot 1.02^{t}`: two terms are equal where their logarithms are, which leaves an equation between the exponents.
    /// - Returns: What has to be zero, or nothing if the terms have the same sign, so that they never add up to zero. `nil` for sums of another kind.
    func exponents(_ sum: [Expr], _ x: String) -> (rest: Expr?, isNatural: Bool)? {
        let open = sum.filter { $0.depends(on: x) }, fixed = sum.filter { !$0.depends(on: x) }
        guard open.count == 1 && !fixed.isEmpty || open.count == 2 && fixed.isEmpty else { return nil }
        var logarithms: [Expr] = [], numbers: [Expr] = [], isNatural = true
        /// Splits a term into its number and the logarithms of its powers.
        func split(_ e: Expr, _ sign: Int) -> Expr? {
            guard e.depends(on: x) else { return e }
            switch e {
            case .negative(let a): return split(a, sign).map(Expr.negative)
            case .product(let all):
                let parts = all.compactMap { split($0, sign) }
                return parts.count == all.count ? .times(parts) : nil
            case .quotient(let a, let b): return split(a, sign).flatMap { a in split(b, -sign).map { a / $0 } }
            case .power(let base, let u) where base.variables.isEmpty && base.number() > 0:
                if base != .e { isNatural = false }
                logarithms.append(.multiply([Expr(sign), u, base == .e ? .one : .function(.ln, base)]))
                return .one
            // \left(e^{x}\right)^{4}
            case .power(.power(let base, let u), let n) where !n.depends(on: x): return split(.power(base, .multiply([u, n])), sign)
            default: return nil
            }
        }
        for (i, term) in open.enumerated() {
            guard let number = split(term, i == 0 ? 1 : -1) else { return nil }
            numbers.append(number)
        }
        if !fixed.isEmpty { numbers.append(.total(fixed)) }
        let ratio = -numbers[0].number() / numbers[1].number()
        guard ratio.isFinite, ratio > 0 else { return ratio < 0 || ratio.isInfinite ? (nil, isNatural) : nil }
        return (.total(logarithms + [.function(.ln, .negative(numbers[0]) / numbers[1])]), isNatural)
    }
}
