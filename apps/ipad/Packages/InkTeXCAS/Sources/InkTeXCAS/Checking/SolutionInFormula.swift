import Foundation

extension Judge {
    /// `y = 2x+1 = 9` below the solution `x = 4`, and `\beta = 90^{\circ}-\alpha = 53.13^{\circ}` below `\alpha = 36.87^{\circ}`: the solution is put in.
    ///
    /// A value that may be rounded is only enough to see that the result is right.
    mutating func withSolution(_ chain: Chain, _ step: Step) -> Finding? {
        guard chain.sides.count > 2, chain.relations.allSatisfy(\.claimsEquality), let name = chain.left?.expr.name, let formula = chain.sides[1]?.expr, chain.right?.expr.variables.isEmpty == true, formula.variables.count == 1, let x = formula.variables.first, x != name,
              state.given[x] == nil, state.scope.values[name] == nil, state.found[name] == nil, let claim = state.claim, claim.line < line, state.origin?.variables.contains(name) != true else { return nil }
        let own = isSolved(claim.written) && claim.written.chain?.solvedName == x ? claim.written.chain?.right?.expr : nil
        let isAnswered = state.trail.isAnswered && single(claim.written) == x, isUsed = isSolved(claim.written) && state.usedSolutions[x] != nil && state.usedSolutions[x] == state.found[x]
        guard let value = own ?? (isAnswered || isUsed ? state.found[x] : nil), isPlain(value) else { return nil }
        // \sin x = \frac{1}{2} has more solutions than the last one, and 37^{\circ} may be rounded. Below \tan\alpha = 1 there is only one angle in a triangle.
        let isExact = !value.hasDecimals && (own != nil && claim.written.chain?.relations == [.equal] || isUsed || isAnswered && ["\\alpha", "\\beta", "\\gamma", "\\delta"].contains(x) && Self.isSpecialAngle(value))
        let before = state
        state.given[x] = value
        let result = self.chain(chain, step)
        if state.given[x] == value { state.given[x] = nil }
        if result.rank == 1 || result.rank == 3 && isExact {
            // y = 2x+1 = 9 leaves no equation for x.
            state.claim = Strand(written: .chain(Chain([chain.sides[0], chain.right], [.equal])), line: line)
            // V = x^{3} = 64 may come next.
            if isExact { state.usedSolutions[x] = value }
            return result
        }
        state = before
        return nil
    }

    /// `30^{\circ}`, `45^{\circ}`, but not `37^{\circ}`
    private static func isSpecialAngle(_ value: Expr) -> Bool {
        guard case .degrees(let angle) = value, let n = angle.int else { return false }
        return n % 15 == 0
    }
}
