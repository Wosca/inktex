import Foundation

/// Numbers that come out of a division by `\pi`, a root or a logarithm and are rounded on the way.
extension Judge {
    /// `r^{2} = 25` below `\pi r^{2} = 78.5`, or `n = \frac{0.405}{0.0488}` below `1.05^{n} = 1.5`
    func roundedFit(_ old: Chain, _ new: Chain) -> Fit? {
        let isApproximate = new.relations[0] == .approximately
        guard new.exprs.count == 2, old.exprs.count == 2, let (part, value) = Self.split(new), let number = quotient(old, by: part, isApproximate) ?? solution(old, new) else { return nil }
        // 2427 = 12.57h below 2427 = 4\pi h: only the number in front of the letter was rounded.
        if let (whole, same) = Self.split(old), same == value, part.hasDecimals, case let ones = Dictionary(uniqueKeysWithValues: part.variables.map { ($0, Expr.one) }), Rounding.isRounded(part.replacing(ones), whole.replacing(ones).number(), known: old.exprs) { return .same }
        if let written = WrittenNumber(value) {
            switch Rounding.fit(.init(value: number, hasDecimals: true), written, isApproximate: isApproximate) {
            // 25 for 25.4 may be a slip as well.
            case .exact, .rounded, .cut: return isApproximate || written.hasPoint || abs(number - written.value) <= 0.005 * abs(number) ? .same : .unrelated
            case .unclear: return .unrelated
            case .off: return isApproximate ? .different : nil
            }
        }
        return Rounding.isRounded(value, number, known: old.exprs) ? .same : nil
    }

    /// `r^{2} = 25` below `\pi r^{2} = 80`: rounded to a whole number, or a slip
    func isTooCoarse(_ new: Claim, _ old: Claim) -> Bool {
        guard let a = old.chain, let b = new.chain, a.isEquation, b.isEquation else { return false }
        return roundedFit(a, b) == .unrelated
    }

    /// `r^{3} = 36` below `\frac{4}{3}\pi r^{3} = 113.1`
    mutating func wrongQuotient(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let a = current.written.chain, let b = new.chain, a.isEquation, b.relations.count == 1, b.relations[0].claimsEquality, let (part, value) = Self.split(b), let written = WrittenNumber(value),
              let number = quotient(a, by: part, b.relations[0] == .approximately), let right = Style.rounded(number, digits: max(4, written.digits), isStandardForm: false), right != value else { return nil }
        fail(new, current)
        return .wrong(Mistake(.arithmetic, "Check the division: \(part.inline) is about \(right.inline), not \(value.inline).", weight: 3), correction: Printer.join(part.latex, "\\approx " + right.latex), follows: current.fault)
    }

    /// The side with the letters and the one with the number.
    private static func split(_ chain: Chain) -> (part: Expr, value: Expr)? {
        let (l, r) = (chain.exprs[0], chain.exprs[1])
        guard !l.hasPlusMinus, !r.hasPlusMinus, l.variables.isEmpty != r.variables.isEmpty else { return nil }
        return l.variables.isEmpty ? (r, l) : (l, r)
    }

    /// 24.99 for `r^{2}` in `\pi r^{2} = 78.5`. A fraction has an exact value, which only `\approx` leaves.
    private func quotient(_ old: Chain, by part: Expr, _ isApproximate: Bool) -> Double? {
        guard let (whole, value) = Self.split(old), whole.variables == part.variables, part.name == nil, whole != part, isApproximate || old.exprs.contains(where: { $0.contains { $0.variables.isEmpty && $0.fractionValue == nil } }) else { return nil }
        let names = part.variables.sorted()
        let ratios = [0.7, 1.3, 2.1].map { start -> Double in
            let at = Dictionary(uniqueKeysWithValues: names.enumerated().map { ($1, start + 0.37 * Double($0)) })
            return whole.number(at) / part.number(at)
        }
        guard let ratio = ratios.first, ratio.isFinite, ratio != 0, ratios.allSatisfy({ abs($0 - ratio) <= 1e-9 * abs(ratio) }) else { return nil }
        let result = number(value) / ratio
        return result.isFinite && result != 0 ? result : nil
    }

    /// 8.31 for `n` in `1.05^{n} = 1.5`, for a line that has a calculation with decimals behind `n =`.
    private func solution(_ old: Chain, _ new: Chain) -> Double? {
        guard let x = new.solvedName, let value = new.right?.expr, value.hasDecimals, value.isCalculation, old.solvedName == nil, old.exprs[0].variables.union(old.exprs[1].variables) == [x] else { return nil }
        let at = number(value)
        return solver.solve(old.exprs[0], old.exprs[1], for: x).roots.map(\.value).min { abs($0 - at) < abs($1 - at) }
    }
}

extension Rounding {
    /// Whether a calculation such as `31.4:6.28` comes to the value, if its new numbers were rounded.
    static func isRounded(_ calculation: Expr, _ value: Double, known: [Expr]) -> Bool {
        let fresh = newNumbers(known, [calculation])
        guard !fresh.isEmpty, fresh.allSatisfy({ !$0.isInteger }) else { return false }
        var env = Env()
        env.rough = fresh
        let result = calculation.lanes(&env), (at, error) = (result.v[0], result.e[0])
        return at.isFinite && error <= 0.02 * abs(at) && abs(at - value) <= error
    }
}

extension Expr {
    /// `\frac{157}{2\pi}`
    var dividesByPi: Bool { contains { if case .quotient(_, let b) = $0 { return b.contains { $0 == .pi } } else { return false } } }
}
