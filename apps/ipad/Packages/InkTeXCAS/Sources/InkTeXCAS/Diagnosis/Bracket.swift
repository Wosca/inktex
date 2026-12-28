import Foundation

/// A sum in brackets that stands on both lines and counts as one letter: `x-3` in `3(x-3)^{2}-5(x-3)^{2} = 2(x-3)^{2}`.
struct Bracket {
    let sum: Expr
    private let letter: String

    /// They stand for a sum while a slip is looked for.
    static let letters = ["\\omega", "\\psi", "\\xi"]

    /// `nil` if the letters of the sum also stand elsewhere, so that the brackets may have been multiplied out. The new line may be left out of that.
    init?(_ old: Expr, _ new: Expr, isKept: Bool = true) {
        guard !old.usesCalculus, !new.usesCalculus, !old.hasMatrix, new.size(limit: 60) < 60, old.size(limit: 60) < 60 else { return nil }
        var sums: [Expr] = []
        func note(_ e: Expr) { if case .sum = e, !e.variables.isEmpty, !sums.contains(e) { sums.append(e) } }
        _ = new.contains { node in
            if case .power(let a, _) = node { note(a) }
            if case .product(let all) = node { all.forEach(note) }
            return false
        }
        guard !sums.isEmpty, let letter = Self.letters.first(where: { !old.variables.union(new.variables).contains($0) }) else { return nil }
        let found = sums.first { sum in
            (isKept ? [old, new] : [old]).allSatisfy { line in
                let short = line.replacing(part: sum, with: .variable(letter)), names = short.variables
                // Nothing can be multiplied out in \frac{x(x+1)^{3}}{(x+1)^{5}}.
                return names.contains(letter) && (names.isDisjoint(with: sum.variables) || !short.contains(where: Self.addsUp))
            }
        }
        guard let found, old != found else { return nil }
        (sum, self.letter) = (found, letter)
    }

    /// Whether `x` and `x+1` can come together: in a sum or in exponents.
    private static func addsUp(_ e: Expr) -> Bool {
        switch e {
        case .sum: return true
        case .power(_, let n): return !n.variables.isEmpty
        default: return false
        }
    }

    func short(_ e: Expr) -> Expr { e.replacing(part: sum, with: .variable(letter)) }

    func long(_ e: Expr) -> Expr { e.replacing(letter, with: sum) }

    /// The same in a text with formulas.
    func long(_ text: String) -> String {
        let inside = "\\left(\(sum.latex)\\right)"
        return text.replacingOccurrences(of: "$\(letter)$", with: "$\(sum.latex)$").replacingOccurrences(of: letter + " ", with: inside).replacingOccurrences(of: letter, with: inside)
    }
}
