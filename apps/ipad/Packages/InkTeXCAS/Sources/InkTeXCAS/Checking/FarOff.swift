import Foundation

/// Numbers behind `\approx` that are much too far away to be rounded.
extension Judge {
    /// `2.995 \approx 6`, `\frac{x}{7}-\frac{x}{11} \approx 0.234x`
    func farOff(_ chain: Chain) -> Finding? {
        guard chain.relations.contains(.approximately), chain.sides.count == chain.exprs.count else { return nil }
        for i in chain.relations.indices where chain.relations[i] == .approximately {
            let (a, b) = (chain.exprs[i], chain.exprs[i + 1])
            guard a.name == nil, !a.isComplex, !b.isComplex, !a.usesCalculus, !b.usesCalculus, !a.hasUnknownFunction, !b.hasUnknownFunction, a.variables == b.variables, a.variables.count < 4 else { continue }
            var factor = b, rest = Expr.one
            if case .product(let all) = b, !b.variables.isEmpty { (factor, rest) = (.times(all.filter(\.variables.isEmpty)), .times(all.filter { !$0.variables.isEmpty })) }
            guard !rest.variables.isEmpty || b.variables.isEmpty, let written = WrittenNumber(factor), written.value != 0, let own = quotient(a, rest), own != 0 else { continue }
            let gap = abs(own - written.value)
            // 0.0456 \approx 4.56 without the percent sign
            if own * written.value > 0, case let tens = log10(own / written.value), abs(tens - tens.rounded()) < 0.004 { continue }
            // 430 \approx 1000 is an order of magnitude, e \approx 2 only drops the digits.
            // 0.433 has been worked out, 2 may be an estimate.
            let limit = written.hasPoint && written.digits > 2 ? 0.1 : 0.25
            guard written.value * own < 0 && gap > 2 * written.unit || gap > limit * max(abs(own), abs(written.value)) && gap >= written.coarseUnit && gap >= written.unit * 2 else { continue }
            let text = String(format: abs(own) >= 1000 && abs(own) < 1e9 ? "%.0f" : "%.3g", own)
            if WrittenNumber(a) != nil { return .wrong(Mistake(.rounding, "\(a.inline) and \(b.inline) are much too far apart for this sign.", weight: 6)) }
            let right = "\\approx " + (text.contains("e") ? Solver.written(Double(text)!).latex : text)
            let hint = rest.variables.isEmpty ? "\(a.inline) is about $\(right.dropFirst(8))$, so \(b.inline) is much too far away." : "The number in front of \(rest.inline) should be about $\(right.dropFirst(8))$, not $\(factor.latex)$."
            return .wrong(Mistake(.rounding, hint, weight: 6), correction: rest.variables.isEmpty ? right : right + rest.latex)
        }
        return nil
    }

    /// The number k with `a = k\cdot b`, if there is one
    private func quotient(_ a: Expr, _ b: Expr) -> Double? {
        if b.variables.isEmpty { return a.decimalValue ?? { let value = number(.quotient(a, b)); return value.isFinite ? value : nil }() }
        var values: [Double] = []
        for start in [1.37, 2.61, 0.83] {
            let point = Dictionary(uniqueKeysWithValues: a.variables.sorted().enumerated().map { ($1, Expr.decimal(Rational(Int(start * 100) + 41 * $0, 100)!, places: 2)) })
            let value = number(.quotient(a.replacing(point), b.replacing(point)))
            guard value.isFinite else { return nil }
            values.append(value)
        }
        return values.allSatisfy { abs($0 - values[0]) <= 1e-9 * abs(values[0]) } ? values[0] : nil
    }
}
