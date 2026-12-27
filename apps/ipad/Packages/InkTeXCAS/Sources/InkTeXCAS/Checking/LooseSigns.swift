import Foundation

/// Results that are right although a sign for percent or degrees is missing or stands where it need not.
extension Identity {
    /// Whether two numbers are the same but for a loose use of `\%` or `^{\circ}`.
    func isLooselyWritten(_ old: Expr, _ new: Expr, _ isApproximate: Bool) -> Bool {
        guard old.variables.isEmpty, new.variables.isEmpty else { return false }
        func agree(_ a: Expr, _ b: Expr) -> Bool { Compare.values(a, b, rough: algebra.rough, isApproximate: isApproximate).isEqual }
        // \frac{12}{80}\cdot 100 = 15\%: the factor of 100 stands for the sign.
        if let share = new.percentage, old.hasFactorHundred, agree(old, share) { return true }
        // 80+20\% = 96
        if let plain = old.withAddedPercent, agree(plain, new) { return true }
        // 180-35-90 = 55^{\circ}: angles without the sign, which only the answer has.
        if let (a, b) = Expr.withoutDegrees(old, new) { return agree(a, b) }
        return false
    }
}

extension Expr {
    var hasDegrees: Bool { contains { if case .degrees = $0 { return true } else { return false } } }

    /// Functions that take or give an angle.
    var hasTrigonometry: Bool { contains { if case .function(let name, _) = $0 { return name.isTrigonometric || name.isInverseTrigonometric } else { return false } } }

    /// A calculation with angles where only some of them have the degree sign. `nil` if a sign makes a difference.
    static func withoutDegrees(_ a: Expr, _ b: Expr) -> (Expr, Expr)? {
        guard a.hasDegrees || b.hasDegrees, !a.hasTrigonometry, !b.hasTrigonometry, !(a + b).contains(where: { $0 == .pi }) else { return nil }
        func plain(_ e: Expr) -> Expr { e.map { if case .degrees(let u) = $0 { return u } else { return $0 } } }
        return (plain(a), plain(b))
    }

    /// `\frac{12}{80}\cdot 100`, also with the 100 on the fraction.
    fileprivate var hasFactorHundred: Bool {
        switch self {
        case .number(100): return true
        case .product(let all): return all.contains(where: \.hasFactorHundred)
        case .quotient(let a, _): return percentage == nil && a.hasFactorHundred
        case .negative(let a): return a.hasFactorHundred
        default: return false
        }
    }

    /// `80+20\%` as `80\cdot(1+20\%)`, which is what is usually meant. `nil` if every part has the sign, as in `20\%+30\%`.
    var withAddedPercent: Expr? {
        guard case .sum(let all) = self, let first = all.first, first.unsigned.1.percentage == nil else { return nil }
        var result = first
        for term in all.dropFirst() {
            let (isNegative, size) = term.unsigned
            if size.percentage != nil { result = .product([result, .sum([.one, isNegative ? .negative(size) : size])]) } else { result = .sum(result.terms + [term]) }
        }
        return all.contains { $0.unsigned.1.percentage != nil } ? result : nil
    }
}
