import Foundation

/// Lines that put something into a known function: `f(2x) = 2(2x+3)` for `f(x) = 2x+3`.
extension StepChecker {
    /// The slip behind a wrong value of a function, if it lies in what was put in. A general difference between two sums says less.
    func argumentSlip(_ result: Outcome, after node: Node) -> Finding? {
        let functions = node.state.scope.functions
        guard !functions.isEmpty, result.suggestion == nil, let chain = result.parsed?.steps.last?.claim.chain, chain.sides.count > 1, chain.relations.allSatisfy({ $0 == .equal }) else { return nil }
        var follows: Int?, known: MistakeKind?
        switch result.finding {
        case .silent: break
        // (f\circ g)(x) has words of its own.
        case .wrong(let mistake, _, _) where mistake.kind == .substitution && mistake.weight > 4: return nil
        case .wrong(let mistake, _, let fault): (follows, known) = (fault, mistake.kind)
        default: return nil
        }
        var sides = chain.sides.map { $0?.expr }
        if sides[0] == nil { sides[0] = node.parsed?.steps.last?.claim.exprs.last }
        let slips = ArgumentSlips(functions: functions), budget = Budget(milliseconds: limit / 4)
        for i in sides.indices.dropLast() {
            guard let a = sides[i], let b = sides[i + 1] else { return nil }
            let old = slips.filled(a), new = slips.filled(b)
            if old.hasUnknownFunction || new.hasUnknownFunction || old.hasMatrix || new.hasMatrix { continue }
            switch Self.compare(old, new) {
            case .equal: continue
            case .different: break
            default: return nil
            }
            if let mistake = Self.parity(sides[0], old, new, b) { return .wrong(mistake.mistake, correction: mistake.right?.latex, follows: follows) }
            for slip in slips.slips(a) where slip.mistake.kind != known {
                guard budget.check() else { return nil }
                if Self.compare(slip.value, new) == .equal { return .wrong(slip.mistake, correction: (i == 0 ? chain.left.map { $0.latex + "=" } ?? "" : "") + old.latex, follows: follows) }
            }
            return nil
        }
        return nil
    }

    /// Two limits for the same variable are compared before it goes anywhere.
    private static func compare(_ a: Expr, _ b: Expr) -> Comparison {
        guard let p = a.asLimit, let q = b.asLimit, p.x == q.x, p.to == q.to else { return a.hasLimit || b.hasLimit ? .unknown : Compare.values(a, b) }
        return Compare.values(p.body, q.body)
    }

    /// `f(-x) = -x^{3}+3x = f(x)`: the terms are right, and what follows from them is not.
    private static func parity(_ start: Expr?, _ old: Expr, _ new: Expr, _ written: Expr) -> (mistake: Mistake, right: Expr?)? {
        guard case .apply(let f, 0, let from)? = start, from.count == 1, from[0].unsigned.isNegative, case .apply(f, 0, let to) = written.unsigned.1, to == [from[0].unsigned.1], to[0].name != nil else { return nil }
        if compare(old, new.negated) == .equal { return (Mistake(.wrongSign, "\(old.inline) is \(written.negated.inline), not \(written.inline). Compare every sign with \(written.unsigned.1.inline).", weight: 7), written.negated) }
        let bare = written.unsigned.1
        return (Mistake(.notEqual, "\(old.inline) is neither \(bare.inline) nor \(Expr.negative(bare).inline).", weight: 6), nil)
    }
}
