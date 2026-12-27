import Foundation

/// Identities with `\pm` on both sides hold with the upper signs and with the lower ones: `\cos(a\pm b) = \cos a\cos b\mp\sin a\sin b`.
/// The two values of `x = 1\pm\sqrt{2}` may come in any order instead.
extension Judge {
    mutating func signSlip(_ all: Line, _ finding: Finding, below start: Derivation) -> Finding? {
        guard finding.rank == 1 || finding == .silent || finding.lacksReason, all.steps.count == 1, let chain = all.steps[0].claim.chain, chain.modulus == nil, chain.exprs.count > 0, chain.exprs.contains(where: \.hasPlusMinus), chain.relations.allSatisfy({ $0 == .equal }) else { return nil }
        // "= \cos a\cos b\mp\sin a\sin b" goes on from the line above.
        let isNext = chain.sides[0] == nil || chain.sides.count == 1, old = isNext ? start.expression?.written : nil
        guard let first = isNext ? start.sides.first ?? old : chain.exprs[0], first.hasPlusMinus, first.name == nil, !first.isBothSigns else { return nil }
        let written = (old.map { [$0] } ?? []) + chain.exprs
        for (a, b) in zip(written, written.dropFirst()) where a.hasPlusMinus && a != b && !a.hasErrorBars && !b.hasErrorBars {
            guard let result = signSlip(a, b, isIdentity: isNext) else { continue }
            if case .wrong = result { state.expression = Strand(written: chain.exprs.last!, truth: a, fault: line, line: line) }
            return result
        }
        return nil
    }

    /// `(5.0\pm 0.1)^{2} = 25\pm 1`: the value fits, and how errors add up is a rule of its own.
    func hasErrorBars(_ all: Line) -> Bool {
        all.steps.compactMap(\.claim.chain).contains { chain in
            let values = chain.exprs.map { state.scope.resolve($0).replacing(state.scope.values).replacing(state.found) }.filter { $0.variables.isEmpty && $0.hasPlusMinus }
            guard values.count > 1, values.contains(where: \.hasDecimals) else { return false }
            let measured = values.map(\.measured)
            return zip(measured, measured.dropFirst()).allSatisfy { a, b in max(a.error, b.error) < abs(a.value) * 0.15 && abs(a.value - b.value) <= max(a.error, b.error) * 0.5 }
        }
    }

    private func signSlip(_ a: Expr, _ b: Expr, isIdentity: Bool) -> Finding? {
        func fits(_ p: Int, _ q: Int) -> Comparison { Compare.values(a.withSign(p), b.withSign(q)) }
        let upper = fits(1, 1), lower = fits(-1, -1), names = a.variables.union(b.variables), isInside = a.hasInnerSigns || b.hasInnerSigns
        if upper.isEqual, lower.isEqual || upper == .unknown || lower == .unknown { return nil }
        if b.hasPlusMinus, fits(1, -1).isEqual, fits(-1, 1).isEqual {
            guard isInside, !names.isEmpty || a.hasLowerPlus || b.hasLowerPlus else { return names.isEmpty || (a + b).hasSignedRoot ? nil : .silent }
            let line = a.withUpperSigns.latex + "=" + b.withUpperSigns.latex
            return .wrong(Mistake(.wrongSign, line.count < 90 ? "The signs are swapped. With the upper signs this says $\(line)$." : "The signs are swapped. The upper signs belong together, and so do the lower ones.", weight: 8), correction: a.latex + "=" + b.withSwappedSigns.latex)
        }
        guard isInside || b.hasPlusMinus, !names.isEmpty, a.variables == b.variables, isIdentity || names.count > 1 || upper.isEqual || lower.isEqual else { return nil }
        // (a\pm b)^{2} = a^{2}+2ab+b^{2}
        if upper.isEqual, lower == .different { return .wrong(Mistake(.wrongSign, "This is right for the upper signs, but not for the lower ones.", weight: 7), correction: nil) }
        if lower.isEqual, upper == .different { return .wrong(Mistake(.wrongSign, "This is right for the lower signs, but not for the upper ones.", weight: 7), correction: nil) }
        guard upper == .different, case .different(let found?) = identity.compare(a.withSign(1), b.withSign(1)), found.isExplained, found.mistake.weight > 4 else { return nil }
        var mistake = found.mistake
        mistake.hint = "Look at the upper signs alone. " + mistake.hint
        return .wrong(mistake, correction: nil)
    }
}

private extension Finding {
    /// Wrong, but without a reason that helps.
    var lacksReason: Bool { if case .wrong(let mistake, _, nil) = self { return mistake.kind == .notEqual || mistake.weight < 5 || mistake.hint.contains("$\\pm1$") } else { return false } }
}

private extension Expr {
    /// `\pm` or `\mp`
    var isSign: Bool { self == .plusMinus || self == .negative(.plusMinus) }

    /// `\pm\sqrt{x}`: either of two values, not a sum or a difference
    var isBothSigns: Bool {
        switch self {
        case .plusMinus: return true
        case .negative(let a), .quotient(let a, _): return a.isBothSigns
        case .product(let all): return all.contains(where: \.isSign)
        default: return false
        }
    }

    /// `(a\pm b)^{2}`, `\cos(a\pm b)` or `(a\pm b)c`: the sign is not only in front of a term.
    var hasInnerSigns: Bool {
        contains { node in
            switch node {
            case .power(let a, let n): return a.hasPlusMinus && !a.isBothSigns || n.hasPlusMinus
            case .function(let name, let a): return name != .abs && a.hasPlusMinus
            case .quotient(_, let b): return b.hasPlusMinus && !b.hasSignedRoot
            case .product(let all): return all.contains { $0.hasPlusMinus && $0.terms.count > 1 && !$0.hasSignedRoot } && all.contains { $0.terms.count == 1 && !$0.variables.isEmpty || $0.terms.count > 1 && !$0.hasPlusMinus } || all.filter { $0.hasPlusMinus && $0.terms.count > 1 }.count > 1
            default: return false
            }
        }
    }

    /// `\pm\sqrt{b^{2}-4ac}`
    var hasSignedRoot: Bool { contains { node in if case .product(let all) = node, all.contains(where: \.isSign) { return all.contains { $0.contains { if case .root = $0 { return true } else { return false } } } } else { return false } } }

    var hasLowerPlus: Bool { contains { $0 == .negative(.plusMinus) } }

    /// 5 and 0.1 for `5\pm 0.1`
    var measured: (value: Double, error: Double) {
        let upper = withSign(1).number(), lower = withSign(-1).number()
        return ((upper + lower) / 2, abs(upper - lower) / 2)
    }

    /// `l\pm\Delta l` is a measured value.
    var hasErrorBars: Bool { variables.contains { $0.contains("\\Delta") || $0.contains("\\delta") || $0.contains("\\sigma") } }

    /// The same with other signs: `\mp` for `\pm`, or `-` for `\mp`.
    private func signed(_ sign: (Expr) -> Expr) -> Expr {
        switch self {
        case .plusMinus, .negative(.plusMinus): return sign(self)
        case .product(let all) where all.contains(where: \.isSign):
            let first = sign(all.first(where: \.isSign)!), rest = all.filter { !$0.isSign }.map { $0.signed(sign) }
            if first == .one { return .times(rest) }
            return first == Expr(-1) ? .negative(.times(rest)) : .product([first] + rest)
        default: return with(children.map { $0.signed(sign) })
        }
    }

    var withSwappedSigns: Expr { signed { $0 == .plusMinus ? .negative(.plusMinus) : .plusMinus } }

    /// The upper signs alone
    var withUpperSigns: Expr { signed { $0 == .plusMinus ? .one : Expr(-1) } }
}

extension Line {
    /// `x = \sqrt{2\pm\sqrt{3}}, x = -\sqrt{2\pm\sqrt{3}}` for `x = \pm\sqrt{2\pm\sqrt{3}}`: the two signs do not belong together, so these are four values.
    var withFreeSigns: Line? {
        guard let i = steps.firstIndex(where: { $0.claim.chain?.exprs.contains(where: \.hasFreeSigns) == true }), let chain = steps[i].claim.chain, chain.relations.allSatisfy({ $0 == .equal || $0 == .approximately }), let first = chain.sides[0]?.expr, !first.hasPlusMinus, chain.sides.count == chain.exprs.count else { return nil }
        let halves = [1, -1].map { sign in chain.exprs.dropFirst().map { $0.withFirstSign(sign) } }
        guard !halves[0].contains(nil), !halves[1].contains(nil) else { return nil }
        var result = self
        result.steps[i].claim = .any(halves.map { .chain(Chain(([first] + $0.compactMap { $0 }).map { Side($0) }, chain.relations)) })
        return result
    }
}

extension Expr {
    /// `\pm(1\pm\sqrt{2})` or `\pm 1\pm\sqrt{2}`
    fileprivate var hasFreeSigns: Bool { withFirstSign(1)?.hasPlusMinus == true }

    /// `1\pm\sqrt{2}` and `-1\pm\sqrt{2}` for `\pm 1\pm\sqrt{2}`
    fileprivate func withFirstSign(_ sign: Int) -> Expr? {
        switch self {
        case .plusMinus: return Expr(sign)
        case .negative(let a): return a.withFirstSign(-sign)
        case .quotient(let a, let b): return a.withFirstSign(sign).map { .quotient($0, b) }
        case .product(let all):
            guard let i = all.firstIndex(where: \.isSign) else { return nil }
            let rest = Expr.times(Array(all[..<i] + all[(i + 1)...]))
            return (all[i] == .plusMinus) == (sign == 1) ? rest : .negative(rest)
        case .sum(let all):
            guard all.filter(\.isBothSigns).count > 1, let i = all.firstIndex(where: \.isBothSigns) else { return nil }
            return .sum(all.enumerated().map { $0 == i ? $1.withFirstSign(sign) ?? $1 : $1 })
        default: return nil
        }
    }
}
