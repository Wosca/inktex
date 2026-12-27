import Foundation

/// The form that a task asks for: `\text{Factorise }x^{2}+7x+12`.
enum WantedForm {
    case product, sum
    /// Those of an equation
    case solutions

    private static let products: Set<String> = [
        "factor", "factorise", "factorize", "faktorisiere", "faktorisieren", "faktorisiert", "zerlege", "factoriser", "factorise", "factorisez", "factoriza", "factorizar", "factorice", "fattorizza", "scomponi", "klammere", "fatore", "fatorar", "ontbind", "rozłóż",
    ]
    private static let sums: Set<String> = ["expand", "ausmultiplizieren", "multipliziere aus", "multiply out", "développer", "développe", "développez", "desarrolla", "desarrollar", "sviluppa", "desenvolva"]

    private static let equations: Set<String> = [
        "solve", "equation", "equations", "löse", "lösen", "gleichung", "gleichungen", "résoudre", "résous", "équation", "équations", "resolver", "resuelve", "ecuación", "ecuaciones", "risolvi", "equazione", "equazioni", "resolva", "equação", "equações", "vergelijking", "rozwiąż", "równanie",
    ]

    /// What the words of a line ask for, `.some(nil)` for another task, and `nil` if they say nothing about it.
    static func asked(_ latex: String) -> WantedForm?? {
        for part in latex.components(separatedBy: "\\text").dropFirst() {
            guard let open = part.firstIndex(of: "{"), let end = part[open...].firstIndex(of: "}") else { continue }
            let words = Words.normal(String(part[part.index(after: open)..<end])).split(separator: " ").map(String.init)
            if words.contains(where: products.contains) { return .some(.product) }
            if words.contains(where: sums.contains) || sums.contains(words.prefix(2).joined(separator: " ")) { return .some(.sum) }
            if words.contains(where: equations.contains) { return .some(.solutions) }
            if let first = words.first, case let role = Words.role(first), role == .task || role == .operation { return .some(nil) }
        }
        return nil
    }
}

extension Judge {
    /// Whether `new` is the answer to "factorise" or "expand", even if nothing says that it is equal to `old`: a product below a sum, or the other way round.
    func isAsked(_ old: Expr, _ new: Expr) -> Bool {
        guard let form = state.page.wanted, state.claim == nil, !old.usesCalculus, !old.hasMatrix, new.variables == old.variables else { return false }
        if old.variables.isEmpty { return form == .product && old.rational?.isInteger == true && new.factors.count > 1 && new.factors.allSatisfy { $0.rational != nil || $0.isPowerOfNumber } }
        guard let a = algebra.form(old), let b = algebra.form(new), a.isPolynomial, b.isPolynomial, Self.degree(a.top) == Self.degree(b.top) else { return false }
        func hasBrackets(_ e: Expr) -> Bool { e.factors.contains { $0.terms.count > 1 || $0.isPowerOfSum } }
        switch form {
        case .product: return old.terms.count > 1 && new.terms.count == 1 && hasBrackets(new)
        case .sum: return old.terms.contains(where: hasBrackets) && old.terms != [new] && new.terms.count >= a.top.terms.count && new.terms.count > 1 && !new.terms.contains(where: hasBrackets)
        case .solutions: return false
        }
    }

    private static func degree(_ p: Poly) -> Int { p.terms.keys.map(\.degree).max() ?? 0 }
}

extension Expr {
    fileprivate var isPowerOfNumber: Bool { if case .power(let a, let n) = self { return a.rational != nil && n.rational != nil } else { return false } }
    fileprivate var isPowerOfSum: Bool { if case .power(let a, _) = self { return a.terms.count > 1 } else { return false } }
}
