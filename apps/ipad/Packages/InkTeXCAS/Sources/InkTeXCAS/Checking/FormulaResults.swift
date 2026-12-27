import Foundation

/// `v = \frac{s}{t} = \frac{100}{20}`: the numbers are in the formula, and the result comes on the next line.
struct OpenCalculation: Equatable {
    /// `v`, or `c^{2}`
    var left: Expr
    var value: Expr
    var line: Int

    /// `nil` unless the chain goes from a formula with letters to numbers that still have to be worked out.
    init?(_ chain: Chain, line: Int) {
        guard chain.sides.count > 2, chain.sides.count == chain.exprs.count, chain.relations.allSatisfy(\.claimsEquality), chain.modulus == nil, case let (left, value) = (chain.exprs[0], chain.exprs[chain.exprs.count - 1]) else { return nil }
        guard left.name != nil || left.variables.count == 1 && left.steps == 1, value.variables.isEmpty, value.steps > 0, WrittenNumber(value) == nil, !value.hasMatrix, !value.hasPlusMinus, !value.usesCalculus, !value.hasUnknownFunction else { return nil }
        guard chain.exprs.dropFirst().dropLast().contains(where: { !$0.variables.isEmpty && !$0.usesCalculus && !$0.hasUnknownFunction }) else { return nil }
        (self.left, self.value, self.line) = (left, value, line)
    }
}

extension Judge {
    /// `= 9` below `E = \frac{1}{2}mv^{2} = \frac{1}{2}\cdot 2\cdot 3^{2}`
    var openCalculation: Strand<Expr>? { state.calculation.flatMap { $0.line == line - 1 ? Strand(written: $0.value, line: $0.line) : nil } }

    /// `v = 2` below `v = \frac{s}{t} = \frac{100}{20}`: a slip, or `nil`
    mutating func resultOfCalculation(_ chain: Chain) -> Finding? {
        guard let open = state.calculation, open.line == line - 1, chain.sides.count > 1, chain.left?.expr == open.left, chain.relations[0].claimsEquality, let new = chain.sides[1]?.expr, new.variables.isEmpty, !new.hasPlusMinus, Compare.values(open.value, new) == .different else { return nil }
        // Another line of the same table: v = \frac{60}{20}
        if WrittenNumber(new) == nil, chain.sides.count > 2 || new.steps >= open.value.steps { return nil }
        let before = state
        let finding = rewrite(Strand(written: open.value, line: open.line), new, isCertain: true, isApproximate: chain.relations[0] == .approximately)
        guard case .wrong = finding else {
            state = before
            return nil
        }
        if let name = open.left.name { state.scope.values[name] = new }
        return finding
    }
}
