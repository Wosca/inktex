import Foundation

/// `-5 > -3`, `\frac{2}{3} < \frac{3}{4}`: numbers put in order, with no equation above that they could test.
extension Judge {
    func plainComparison(_ step: Step) -> Finding? {
        guard let chain = step.claim.chain, chain.sides.count > 1, chain.sides.count < 8, chain.sides.count == chain.exprs.count, chain.modulus == nil, chain.relations.contains(where: { $0.isInequality || $0 == .unequal }), chain.relations.allSatisfy({ $0.isInequality || $0 == .unequal || $0 == .equal }),
              step.conditions.isEmpty, !step.isDerived, !state.hasGap, !state.hasLeftClaim, !state.isInterrupted, state.expression == nil, state.known.isEmpty, state.claim?.written.variables.isEmpty ?? true,
              chain.exprs.allSatisfy({ $0.variables.isEmpty && !$0.usesCalculus && !$0.hasOpenPart && !$0.hasMatrix && !$0.isComplex && !$0.hasInfinity && !$0.isUndefined }) else { return nil }
        for (i, relation) in chain.relations.enumerated() {
            let (a, b) = (chain.exprs[i], chain.exprs[i + 1])
            guard let order = order(a, b) else { return nil }
            let holds: Bool
            switch relation {
            case .less: holds = order < 0
            case .greater: holds = order > 0
            case .lessOrEqual: holds = order <= 0
            case .greaterOrEqual: holds = order >= 0
            case .unequal: holds = order != 0
            default: holds = order == 0
            }
            if holds { continue }
            let right: Relation = order < 0 ? .less : order > 0 ? .greater : .equal
            var fixed = chain
            fixed.relations[i] = right
            return .wrong(Mistake(.inequalityFlip, reason(a, b, order), weight: 6), correction: chain.sides.count == 2 ? fixed.latex : nil)
        }
        return .correct()
    }

    /// -1, 0 or 1, and `nil` if the two are too close to tell.
    private func order(_ a: Expr, _ b: Expr) -> Int? {
        if let gap = algebra.form(a - b)?.constant { return gap.isZero ? 0 : gap.isNegative ? -1 : 1 }
        var env = Env()
        let (p, q) = (a.lanes(&env), b.lanes(&env)), gap = p.v[0] - q.v[0]
        guard gap.isFinite, abs(gap) > 4 * (p.e[0] + q.e[0]) + 1e-9 else { return nil }
        return gap < 0 ? -1 : 1
    }

    private func reason(_ a: Expr, _ b: Expr, _ order: Int) -> String {
        let (small, large) = order < 0 ? (a, b) : (b, a)
        // 0.\overline{9} < 1
        if order == 0, a.latex == b.latex { return "Both sides are exactly \(a.inline), so they are equal." }
        if order == 0 { return "\(a.inline) and \(b.inline) are equal." }
        let values = [small, large].map { algebra.form($0)?.constant }
        guard let p = values[0], let q = values[1] else {
            func written(_ e: Expr) -> String {
                if e.steps == 0, e.rational != nil { return "" }
                var env = Env()
                return "\(e.inline) is about $\(String(format: "%.3f", e.lanes(&env).v[0]))$"
            }
            return "Compare the values: " + [a, b].map(written).filter { !$0.isEmpty }.joined(separator: " and ") + "."
        }
        let hasCalculation = ![a, b].allSatisfy(isPlain)
        if hasCalculation {
            let all = [(a, order < 0 ? p : q), (b, order < 0 ? q : p)].filter { !isPlain($0.0) }.map { "\($0.0.inline) is \(Expr($0.1).inline)" }
            return "Work out both sides first: " + all.joined(separator: " and ") + "."
        }
        if [a, b].contains(where: { if case .quotient = $0.unsigned.1 { return true } else { return false } }), p.bottom != q.bottom, !p.isNegative, let k = p.bottom.int, let m = q.bottom.int, k < 10_000, m < 10_000 {
            var (x, y) = (k, m)
            while y != 0 { (x, y) = (y, x % y) }
            let whole = Rational(k / x * m)
            func over(_ e: Expr, _ value: Rational) -> String { "\(e.inline) is $\\frac{\((value * whole).top)}{\(whole.top)}$" }
            return "Use a common denominator: " + [over(a, order < 0 ? p : q), over(b, order < 0 ? q : p)].joined(separator: " and ") + "."
        }
        if p.isNegative, q.isNegative { return "On the number line \(small.inline) lies further to the left than \(large.inline), so it is the smaller number." }
        if case .decimal(_, let places) = small, case .decimal(_, let others) = large, places > others { return "More digits do not make a number larger. Compare the first digit after the decimal point: \(large.inline) is larger than \(small.inline)." }
        return "\(small.inline) is smaller than \(large.inline). The open side of the sign points to the larger number."
    }
}
