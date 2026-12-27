import Foundation

/// `x = 3 \Leftrightarrow x^{2} = 9` also says that $x=3$ follows from $x^{2}=9$. `x = 3 \Rightarrow x^{2} = 9` does not.
extension Judge {
    func oneWay(_ all: Line, below start: Derivation) -> Finding? {
        // "\Leftrightarrow 4x+9 > 4" on a line of its own may turn to the next part of what is asked.
        var last = start.trail.claims.count < 2 && start.known.count < 2 && start.earlier.isEmpty ? start.claim?.written : nil
        for step in all.steps {
            defer { last = step.claim }
            guard step.isEquivalent, let old = last, let new = step.claim.chain, let first = old.chain, first.exprs.count == 2 else { continue }
            if !old.variables.allSatisfy({ isPositive($0) }), let note = needsSameSign(first, new) { return .correct(note: note) }
            guard let x = single(old), single(step.claim) == x, isSolved(old) || old.isAnswer, start.limits.isEmpty, start.claim?.written.isBound != true || last == start.claim?.written, !hasBounds(all, besides: [old, step.claim]) else { continue }
            if first.isEquation, let note = moreAngles(first, new, x) { return .correct(note: note) }
            guard let gap = region(x).compare(old, step.claim), !gap.isCoarse, !gap.isRounded, gap.missing.isEmpty else { continue }
            let isCount = isPositive(x) || Cycles.counters.contains(x), samples = gap.extra.compactMap(\.sample).filter { !isCount || $0.number() > 0 }
            guard let value = samples.first(where: { region(x).holds(step.claim, at: $0.number()) && !region(x).holds(old, at: $0.number()) })?.latex else { continue }
            return .incomplete(Mistake(.lostSolution, "$\(x)=\(value)$ fits $\(new.latex)$ as well, so this holds from left to right only. Write $\\Rightarrow$ instead.", weight: 5), correction: nil)
        }
        return nil
    }

    /// `x > 0, x = 3 \Leftrightarrow x^{2} = 9`
    private func hasBounds(_ all: Line, besides own: [Claim]) -> Bool {
        all.steps.contains { step in !step.conditions.isEmpty || !own.contains(step.claim) && step.claim.contains { (r: Relation) in r.isInequality } } || own.contains { if case .all(let parts) = $0 { return parts.contains { $0.isBound } && !parts.allSatisfy(\.isBound) } else { return false } }
    }

    /// `a = b \Leftrightarrow a^{2} = b^{2}` and `y = \sqrt{x} \Leftrightarrow y^{2} = x`
    private func needsSameSign(_ old: Chain, _ new: Chain) -> String? {
        guard old.isEquation, new.isEquation, new.exprs.count == 2, old.variables.count > 1, let y = old.exprs[0].name, case let value = old.exprs[1], !value.depends(on: y), !value.hasPlusMinus, !value.usesCalculus, !value.variables.isEmpty else { return nil }
        let other = new.exprs.map { $0.replacing(y, with: value.negated) }
        guard Compare.values(other[0], other[1]) == .equal, Compare.values(value, value.negated) == .different else { return nil }
        // c = \sqrt{a^{2}+b^{2}} is a length anyway.
        if case .root(_, let n) = value, n == 2 { return ["x", "y", "z", "u", "t"].contains(y) ? "From right to left, this needs $\(y)\\geq 0$." : nil }
        return "From right to left, this needs \(old.exprs[0].inline) and \(value.inline) to have the same sign."
    }

    /// `x = \frac{\pi}{6} \Leftrightarrow \sin x = \frac{1}{2}`
    private func moreAngles(_ old: Chain, _ new: Chain, _ x: String) -> String? {
        guard new.isEquation, new.exprs.count == 2, let value = old.exprs.first(where: { $0.variables.isEmpty }), new.exprs.contains(where: { $0.contains { if case .function(let name, let u) = $0 { return name.isTrigonometric && u.depends(on: x) } else { return false } } }) else { return nil }
        let turned = new.exprs.map { $0.number([x: value.number() + 2 * .pi]) }
        guard turned.allSatisfy(\.isFinite), abs(turned[0] - turned[1]) < 1e-9 else { return nil }
        return "From right to left, there are more solutions than $\(old.latex)$."
    }
}

private extension Stretch {
    /// The solution itself if it can be written down, or a whole number inside
    var sample: Expr? {
        switch self {
        case .point(let root):
            if let value = root.plain, let places = value.decimalPlaces, places < 4 { return places == 0 || !root.expr.hasDecimals ? Expr(value) : .decimal(value, places: places) }
            return root.isExact && !root.expr.hasDecimals && root.expr.latex.count < 20 ? root.expr : nil
        case .open(nil, let b?): return Expr(Int(clamped: (b.value - 1).rounded(.down)))
        case .open(let a?, nil): return Expr(Int(clamped: (a.value + 1).rounded(.up)))
        case .open(let a?, let b?):
            let n = a.value.rounded(.down) + 1
            return n < b.value ? Expr(Int(clamped: n)) : nil
        case .open(nil, nil): return .zero
        }
    }
}
