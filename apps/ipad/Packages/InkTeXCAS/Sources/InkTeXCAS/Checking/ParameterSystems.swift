import Foundation

/// Systems with letters for numbers, such as `x+y = a` and `x-y = b`, whose solution is `x = \frac{a+b}{2}`.
extension Judge {
    /// The unknowns in terms of the other letters. `nil` if every letter is an unknown, or there is not exactly one solution.
    func parametricSolution(_ given: [Chain], _ names: Set<String>) -> [String: Expr]? {
        let unknowns = names.intersection(["x", "y", "z"]).sorted()
        // y = 2-ax below ax+y = 2 is the same equation.
        let given = given.indices.filter { i in !given[..<i].contains { Solver.isMultiple($0, given[i]) } }.map { given[$0] }
        guard (2...3).contains(unknowns.count), unknowns.count == given.count, names.count > unknowns.count, given.allSatisfy({ !$0.variables.isDisjoint(with: unknowns) }) else { return nil }
        var rest = given.map { $0.exprs[0] - $0.exprs[1] }, values: [String: Expr] = [:]
        for name in unknowns {
            guard let i = rest.firstIndex(where: { linearRoot($0, name) != nil }), let value = linearRoot(rest[i], name) else { return nil }
            rest.remove(at: i)
            rest = rest.map { $0.replacing(name, with: value) }
            values = values.mapValues { $0.replacing(name, with: value) }
            values[name] = value
        }
        let result = values.compactMapValues { algebra.form($0).map(algebra.expr) }
        // ax+by = 0, bx+ay = 0 has other solutions than zeros for some a and b.
        guard result.values.contains(where: { !$0.isZero }) else { return nil }
        return result.count == unknowns.count && result.values.allSatisfy { $0.variables.isDisjoint(with: unknowns) } ? result : nil
    }

    /// `\frac{1-by}{a}` for `ax+by-1` and `x`
    private func linearRoot(_ e: Expr, _ name: String) -> Expr? {
        guard let f = algebra.form(e) else { return nil }
        let atom = algebra.atom(.variable(name)), c = f.top.coefficients(in: atom)
        guard c.count == 2, !f.atoms.contains(where: { $0 != atom && algebra.atoms[$0].depends(on: name) }) else { return nil }
        return .quotient(.negative(algebra.expr(c[0])), algebra.expr(c[1]))
    }

    /// `\frac{a+b}{2}` rather than `\frac{b}{2}+\frac{a}{2}`
    private func oneFraction(_ e: Expr) -> Expr {
        guard let f = algebra.form(e), f.bottom.constant?.isOne == true, f.top.terms.count > 1, let n = (1...60).first(where: { n in f.top.terms.values.allSatisfy { ($0 * Rational(n)).isInteger } }) else { return shorter(e) }
        func rank(_ term: Expr) -> String { (term.unsigned.isNegative ? "-" : "+") + term.variables.sorted().joined() }
        let top = Expr.total(algebra.expr(f.top.scaled(by: Rational(n))).terms.sorted { rank($0) < rank($1) })
        return n > 1 ? .quotient(top, Expr(n)) : top
    }

    /// Whether every case of a claim holds with these values.
    func holds(_ targets: [[Chain]], with values: [String: Expr]) -> Bool? {
        var isRight = true
        for chain in targets.joined() {
            let put = chain.replacing(values)
            for (a, b) in zip(put.exprs, put.exprs.dropFirst()) {
                switch identity.compare(a, b, explains: false) {
                case .equal: continue
                case .different: isRight = false
                default: return nil
                }
            }
        }
        return isRight
    }

    /// `2y = a+b` for `x+y = a` and `x-y = b`: only the left sides were subtracted.
    private func combined(_ new: Claim, _ given: [Chain], _ unknowns: Set<String>) -> Mistake? {
        guard let chain = new.chain, chain.exprs.count == 2, chain.exprs[1].variables.isDisjoint(with: unknowns), given.count == 2, given.allSatisfy({ $0.exprs[1].variables.isDisjoint(with: unknowns) }) else { return nil }
        for (sign, words) in [(1, "add"), (-1, "subtract")] {
            let sum = given[0].exprs[0] + Expr(sign) * given[1].exprs[0]
            guard let ratio = algebra.form(.quotient(sum, chain.exprs[0]))?.constant, ratio.magnitude.isOne else { continue }
            return Mistake(.oneSided, "The left sides are \(words)ed here, so \(words) the right sides in the same way.", weight: 5)
        }
        return nil
    }

    /// An answer for all unknowns that does not solve one of the equations
    func unfit(_ new: Claim, _ given: [Chain], _ unknowns: Set<String>) -> Mistake? {
        var values: [String: Expr] = [:]
        for chain in new.chains { if let name = chain.solvedName { values[name] = chain.exprs[1] } }
        for equation in given {
            let put = equation.replacing(values)
            guard put.variables.isDisjoint(with: unknowns), case .different = identity.compare(put.exprs[0], put.exprs[1], explains: false) else { continue }
            let result = Chain(oneFraction(put.exprs[0]), .equal, put.exprs[1]).latex
            return Mistake(.differentSolution, "These values do not fit \(EquationDiagnosis.equation(equation.exprs[0], equation.exprs[1]))\(result.count < 24 ? ": they turn it into $\(result)$" : "").", weight: 3)
        }
        return nil
    }

    /// What to say about a line that does not hold with these values, and the line that would.
    func parametricMisfit(_ new: Claim, _ given: [Chain], _ values: [String: Expr]) -> (mistake: Mistake, correction: String?) {
        let known = state.worked.compactMap(\.claim.chain).filter { chain in chain.solvedName.map { values[$0] != nil && !new.variables.contains($0) } ?? false }
        var mistake = combined(new, given, Set(values.keys)) ?? unfit(new, given, Set(values.keys)) ?? Mistake(.differentSolution, "This does not follow from the equations above.")
        if let value = known.last, let name = value.solvedName, let equation = given.first(where: { $0.variables.contains(name) && !$0.variables.isDisjoint(with: new.variables.intersection(values.keys)) }) {
            mistake = Mistake(.substitution, "Put $\(value.latex)$ into \(EquationDiagnosis.equation(equation.exprs[0], equation.exprs[1])) again and check the result.")
        }
        let corrected = new.chains.compactMap { chain -> String? in
            guard chain.sides.count == 2, chain.exprs.count == 2, chain.exprs[1].variables.isDisjoint(with: values.keys) else { return nil }
            return Chain(chain.exprs[0], .equal, oneFraction(chain.exprs[0].replacing(values))).latex
        }
        return (mistake, corrected.count == new.chains.count ? corrected.joined(separator: ",\\ ") : nil)
    }
}
