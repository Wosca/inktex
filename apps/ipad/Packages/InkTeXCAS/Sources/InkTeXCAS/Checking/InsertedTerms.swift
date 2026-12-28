import Foundation

/// One equation of a system put into another: `2(1-y)+3y = 12` for `2x+3y = 12` and `x-y = 1`.
extension Judge {
    /// What is wrong with the term that stands in the place of a letter, and the line with the right one.
    func insertedTerm(_ new: Claim, _ given: [Chain]) -> EquationDiagnosis.Found? {
        guard let line = new.chain, line.isEquation, line.exprs.count == 2, !line.variables.isEmpty, given.count > 1, given.count < 6 else { return nil }
        func turned(_ chain: Chain) -> Chain { Chain(chain.exprs[1], .equal, chain.exprs[0]) }
        for (i, equation) in given.enumerated() where equation.isEquation && equation.exprs.count == 2 && equation.variables.count > 1 {
            for name in equation.variables.subtracting(line.variables).sorted() {
                let straight = Self.term(for: name, in: equation, line)
                guard budget.check(), let term = straight ?? Self.term(for: name, in: turned(equation), line), !term.variables.isEmpty, let own = algebra.form(term) else { continue }
                let others = given.indices.filter { $0 != i && given[$0].variables.contains(name) }.compactMap { k in solved(given[k], for: name).map { (given[k], $0) } }.filter { $0.1.variables == term.variables }
                guard others.count == 1, let (other, right) = others.first, algebra.form(right) != own else { continue }
                let written = Chain(.variable(name), .equal, term), slip = explain(.chain(other), .chain(written)), value = slip?.right?.exprs.last ?? right
                let correct = (straight == nil ? turned(equation) : equation).replacing(name, with: value).withoutLooseBrackets
                let source = state.worked.last { $0.claim.chain?.solvedName == name && $0.claim.chain?.exprs.last.flatMap(algebra.form) == algebra.form(right) }?.claim.chain ?? other
                if source.solvedName == name { return .init(mistake: Mistake(.substitution, "Above it says \(EquationDiagnosis.equation(source.exprs[0], source.exprs[1])), but here \(term.inline) is put in for $\(name)$.", weight: 6), right: correct) }
                let hint = slip.flatMap { $0.mistake.weight >= 5 ? " " + $0.mistake.hint : nil } ?? ""
                return .init(mistake: Mistake(slip?.mistake.kind ?? .substitution, "Here \(term.inline) is put in for $\(name)$, but \(EquationDiagnosis.equation(other.exprs[0], other.exprs[1])) does not give that.\(hint)", weight: 6), right: correct)
            }
        }
        return nil
    }

    /// `1-y` for `x` in `2x+3y = 12` and `2(1-y)+3y = 12`: the one term that makes both the same.
    private static func term(for name: String, in equation: Chain, _ line: Chain) -> Expr? {
        var found: Expr?
        for (a, b) in zip(equation.exprs, line.exprs) { guard fits(a, b, name, &found) else { return nil } }
        return found
    }

    private static func fits(_ pattern: Expr, _ e: Expr, _ name: String, _ found: inout Expr?) -> Bool {
        if pattern == .variable(name) {
            if let found { return found == e }
            found = e
            return true
        }
        guard pattern.depends(on: name) else { return pattern == e }
        switch (pattern, e) {
        // x+3y with 1-y for x is 1-y+3y.
        case (.sum(let all), .sum(let written)) where written.count > all.count: return fits(all, written, name, &found) { .sum($0) }
        case (.product(let all), .product(let written)) where written.count > all.count: return fits(all, written, name, &found) { .product($0) }
        default:
            let (a, b) = (pattern.children, e.children)
            return a.count == b.count && pattern.with(b) == e && zip(a, b).allSatisfy { fits($0, $1, name, &found) }
        }
    }

    /// One of the parts became several.
    private static func fits(_ all: [Expr], _ written: [Expr], _ name: String, _ found: inout Expr?, _ whole: ([Expr]) -> Expr) -> Bool {
        guard let k = all.firstIndex(of: .variable(name)), !all.indices.contains(where: { $0 != k && all[$0].depends(on: name) }) else { return false }
        let after = all.count - k - 1
        guard Array(written[..<k]) == Array(all[..<k]), Array(written[(written.count - after)...]) == Array(all[(k + 1)...]) else { return false }
        return fits(all[k], whole(Array(written[k..<(written.count - after)])), name, &found)
    }
}

private extension Chain {
    /// `2x+3x-1` for `2x+(3x-1)`
    var withoutLooseBrackets: Chain {
        Chain(sides.map { side in
            side.map { Side($0.expr.map { node in if case .sum(let all) = node { return .sum(all.flatMap(\.terms)) } else { return node } }) }
        }, relations)
    }
}
