import Foundation

/// Percentages next to plain numbers.
extension Judge {
    /// `100\% = 120` says what the whole is, not that one hundred per cent and the number 120 are the same.
    mutating func share(_ chain: Chain) -> Finding? {
        guard chain.sides.contains(where: { $0?.latex.hasSuffix("%") == true }) else { return nil }
        for (a, b) in zip(chain.sides, chain.sides.dropFirst()) {
            guard let a, let b, let (share, part) = Self.sorted(a, b), let p = share.expr.rational.map({ $0 * 100 }), let n = part.expr.rational, p > .zero, n > .zero, n * 100 != p else { continue }
            if n < .one, state.page.whole == nil, isShifted(n * 100, p) {
                let right = a.latex == part.latex ? Self.decimal(n * 100).latex + "\\%" : algebra.shown(share.expr, like: part.expr)?.expr.latex
                return .wrong(Mistake(.arithmetic, "Per cent means hundredths, so the point moves by two places.", weight: 6), correction: right.map { "\(a.latex)=\($0)" })
            }
            // 1.2 = 1.2\% only has the sign too much, 1.2\% = 1.2 may be part of a rule of three.
            if n == p, a.latex == part.latex, state.page.whole == nil { return nil }
            if chain.sides.count == 2, chain.relations[0].claimsEquality { return self.part(p, n, share, part) }
        }
        return nil
    }

    private static func sorted(_ a: Side, _ b: Side) -> (share: Side, part: Side)? {
        switch (a.latex.hasSuffix("%"), b.latex.hasSuffix("%")) {
        case (true, false): return b.latex.contains("%") ? nil : (a, b)
        case (false, true): return a.latex.contains("%") ? nil : (b, a)
        default: return nil
        }
    }

    /// One line of a rule of three: `p\% = n`.
    private mutating func part(_ p: Rational, _ n: Rational, _ share: Side, _ part: Side) -> Finding? {
        let own = (n * 100).divided(by: p)
        guard let whole = state.page.whole else {
            guard n >= .one else { return nil }
            (state.page.whole, state.page.shares) = (own, [p])
            return .silent
        }
        let right = p * whole * Rational(1, 100)!
        if isRounded(right, to: n, part.expr) {
            state.page.shares.append(p)
            state.page.shareLine = line
            return .correct()
        }
        guard p != 100 || state.page.shares.last == .one && !state.page.shares.contains(100), isShifted(right, n) || n == whole.divided(by: p) || state.page.shares.last == .one && state.page.shareLine == line - 1 && p != 100 else {
            // The next problem has another whole, unless one per cent has just been worked out.
            (state.page.whole, state.page.shares) = (own, [p])
            return .silent
        }
        let one = Self.decimal(whole * Rational(1, 100)!)
        return .wrong(Mistake(.arithmetic, p == .one ? "One per cent is one hundredth of the value for $100\\%$." : "One per cent is \(one.inline) here. Multiply that by $\(Expr(p).latex)$.", weight: 6),
                      correction: "\(share.latex)=\(Self.decimal(right).latex)")
    }

    /// `0.8`, as it is usual next to percentages
    private static func decimal(_ value: Rational) -> Expr {
        guard !value.isInteger, let places = value.decimalPlaces, places < 6 else { return Expr(value) }
        return .decimal(value, places: places)
    }

    /// Whether only the point is in another place.
    private func isShifted(_ a: Rational, _ b: Rational) -> Bool { [10, 100, 1000].contains { a * $0 == b || b * $0 == a } }

    private func isRounded(_ exact: Rational, to value: Rational, _ written: Expr) -> Bool {
        if exact == value { return true }
        guard case .decimal(_, let places) = written, let unit = Rational(10).raised(to: -places) else { return false }
        return (exact - value).magnitude * 2 <= unit
    }
}

extension Chain {
    /// `25\% = 30`
    var isShareRow: Bool { sides.count == 2 && relations[0].claimsEquality && sides.filter { $0?.latex.hasSuffix("%") == true }.count == 1 && variables.isEmpty }
}
