import Foundation

/// A line may be false on purpose: `6 = 2\cdot 2+1 = 5` below `y = 2x+1` shows that `P(2|6)` is not on the line.
extension Judge {
    /// The two sides of `6 = 2\cdot 2+1`, with or without `= 5` behind it, if they are not equal.
    private func falseStart(_ line: Line) -> (number: Expr, formula: Expr)? {
        guard line.units == nil, line.steps.count == 1, let chain = line.steps[0].claim.chain, chain.exprs.count == chain.sides.count, (2...3).contains(chain.exprs.count), chain.relations.allSatisfy({ $0 == .equal }) else { return nil }
        let (number, formula, last) = (chain.exprs[0], chain.exprs[1], chain.exprs[chain.exprs.count - 1])
        guard WrittenNumber(number) != nil, formula.variables.isEmpty, WrittenNumber(formula) == nil, Compare.values(number, formula) == .different else { return nil }
        return chain.exprs.count == 2 || WrittenNumber(last) != nil && Compare.values(formula, last) == .equal ? (number, formula) : nil
    }

    /// Whether numbers stand where the formula above has its letters.
    func isFailedCheck(_ line: Line) -> Bool {
        let bodies = [state.claim?.written.chain].compactMap { $0?.solvedName == nil ? nil : $0?.right?.expr } + state.scope.functions.values.map(\.body)
        guard !bodies.isEmpty, let (_, formula) = falseStart(line) else { return false }
        func bare(_ e: Expr) -> String { ["\\left(", "\\right)", "(", ")"].reduce(e.latex) { $0.replacingOccurrences(of: $1, with: "") } }
        let latex = bare(formula)
        var numbers: [Expr] = [], rest = [formula]
        while let part = rest.popLast(), numbers.count < 12 {
            if part.rational != nil { numbers.append(part) }
            rest += part.children
        }
        return bodies.contains { body in
            guard body.variables.count == 1, let x = body.variables.first, !body.usesCalculus else { return false }
            return numbers.contains { bare(body.replacing(x, with: $0)) == latex }
        }
    }

    /// `7 = 3+5 = 8`: the calculation is right, so nothing about it is to be explained.
    func naming(_ finding: Finding, _ line: Line) -> Finding {
        guard case .wrong = finding, line.steps.first?.claim.chain?.exprs.count == 3, let (number, formula) = falseStart(line), let last = line.steps[0].claim.chain?.exprs.last else { return finding }
        return .wrong(Mistake(.arithmetic, "Check \(formula.inline): it is \(last.inline), not \(number.inline).", weight: 5), correction: nil)
    }
}
