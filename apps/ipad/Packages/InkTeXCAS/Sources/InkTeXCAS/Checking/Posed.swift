import Foundation

/// An equation to solve that looks like a rule with a slip, such as `(x+1)^{2} = x^{2}+1` or `3(x+2) = 3x+2`. On its own it is marked, and the mark goes once the lines below solve it.
extension Judge {
    /// Whether the page itself says that this is an equation to solve: with "solve", or with the next operation behind it as in `3(x+2) = 3x+2 \quad |-3x`.
    /// `4x-4 = x-4`, `2x = x` and `2^{x+1} = 2^{x}` say so as well: nothing is left to do on either side, so nobody means one as another form of the other.
    func isPosed(_ a: Expr, _ b: Expr, _ step: Step) -> Bool {
        guard a.variables.count == 1, a.variables == b.variables else { return false }
        if step.hasOperation || state.page.wanted == .solutions { return true }
        // x^{5}-x^{2} = x^{3} is a slip with exponents.
        guard a.terms.count == 1 || b.terms.count > 1 else { return false }
        func isPower(_ e: Expr) -> Bool {
            guard case .power(let base, let n) = e else { return e.name != nil }
            return base.name != nil && n.rational != nil || base.variables.isEmpty && n.terms.allSatisfy { $0.variables.isEmpty || $0.factors.allSatisfy { $0.name != nil || $0.rational != nil } }
        }
        func isFinished(_ e: Expr) -> Bool {
            guard e.terms.allSatisfy({ $0.unsigned.1.factors.filter { !$0.variables.isEmpty }.count < 2 && $0.unsigned.1.factors.allSatisfy { $0.rational != nil || isPower($0) } }), let f = algebra.form(e) else { return false }
            return f.top.terms.count == e.terms.count
        }
        // x^{-2} = -x^{2} has no solution at all.
        if case .power(let base, let n) = a, let k = n.rational, k.isNegative, b == .negative(.raise(base, algebra.number(-k))) { return false }
        return isFinished(a) && isFinished(b)
    }

    /// `(x+2)^{2} = x^{2}+4` below `(x+1)^{2} = x^{2}+1`: the same slip once more, not a step.
    func isNextRule(_ a: Expr, _ b: Expr) -> Bool {
        guard let old = state.claim, old.line == state.rule, let above = old.written.chain, above.exprs.count == 2, hasSameShape(above.exprs[0], a), above.exprs[1] != b else { return false }
        if case .wrong? = lone(a, b, .equal) { return true } else { return false }
    }

    /// Whether a line goes on from an equation above: with the same solutions, with some of them, or with an answer.
    private func solves(_ new: Claim, _ old: Strand<Claim>, _ finding: Finding) -> Bool {
        if new == .noSolution || new.isEmptySet || new.variables.isEmpty { return finding.rank == 1 }
        guard !isIdentity(new) else { return false }
        guard let x = single(old.written), new.variables == [x] else { return finding.rank == 1 && fit(old.written, new) == .same }
        if isSolved(new) { return true }
        switch fit(old.written, new) {
        case .same, .narrower, .wider, .positiveBranch: return true
        case .different, .unrelated:
            // 2(x+3) = 2x+5 is another try at the rule, but x^{2}+x+1 = x^{2}+1 below (x+1)^{2} = x^{2}+1 a slip in one of the steps.
            guard case .wrong(let mistake, _, _) = finding, mistake.weight >= 3, let a = old.written.chain, let b = new.chain, b.isEquation else { return false }
            return a.exprs[0] != b.exprs[0]
        }
    }

    /// The line is what it should be, whatever seemed to be wrong with it.
    mutating func forgive() {
        if let claim = state.claim, claim.fault == line { state.claim = Strand(written: claim.written, line: claim.line) }
        if let expression = state.expression, expression.fault == line { state.expression = Strand(written: expression.written, line: expression.line) }
    }

    /// Takes the mark back from a line that turns out to be the equation that is solved here.
    mutating func notePosed(_ all: Line, _ finding: Finding, before: Derivation) {
        guard let rule = before.rule, state.rule == rule, let old = before.trail.claims.last(where: { $0.line == rule }) ?? before.claim, old.line == rule else { return }
        guard all.steps.contains(where: { step in step.claim.chain?.sides.first.map { $0 != nil } != false && solves(renamed(step.claim), old, finding) }) else { return }
        cleared.pose(rule)
        state.rule = nil
    }
}
