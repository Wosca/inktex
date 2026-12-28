import Foundation

/// Numbers in other systems: `1011_{2} = 11`, `1F_{16} = 31_{10}`, `101_{2}+11_{2} = 1000_{2}`, `1011_{2} = 1\cdot 8+0\cdot 4+1\cdot 2+1\cdot 1`.
enum NumberBases {
    /// `1011_{2}`
    private struct Numeral {
        var digits: [Int]
        var base: Int
        var value: Double { digits.reduce(0) { $0 * Double(base) + Double($1) } }
        var latex: String { digits.map { $0 < 10 ? "\($0)" : String(UnicodeScalar(UInt8(55 + $0))) }.joined() + "_{\(base)}" }

        /// `8+2+1` for `1011_{2}`, `1\cdot 16+15` for `1F_{16}`
        var worked: String {
            var parts: [String] = [], place = 1
            for digit in digits.reversed() {
                if digit > 0 { parts.append(place == 1 ? "\(digit)" : digit == 1 ? "\(place)" : "\(digit)\\cdot \(place)") }
                place *= base
            }
            return parts.isEmpty ? "0" : parts.reversed().joined(separator: "+")
        }

        init(digits: [Int], base: Int) { (self.digits, self.base) = (digits, base) }

        /// A value written in a base
        init?(_ value: Double, base: Int) {
            guard value >= 0, value < 1e9, value == value.rounded() else { return nil }
            var rest = Int(value), digits: [Int] = []
            repeat {
                digits.append(rest % base)
                rest /= base
            } while rest > 0
            self.init(digits: digits.reversed(), base: base)
        }

        /// `1011_{2}`, `(1011)_{2}`, `1F_{16}`, `1011_{(2)}`, `0110\,1011_{2}`
        static func read(_ tokens: [String], _ start: Int) -> (Numeral, end: Int)? {
            var i = start, text = "", last = 4
            let isBracketed = tokens[i] == "("
            if isBracketed { i += 1 }
            while i < tokens.count, last > 2, tokens[i].utf8.allSatisfy({ (48...57).contains($0) }) || tokens[i].utf8.count == 1 && ("A"..."F").contains(tokens[i]) {
                last = tokens[i].utf8.count == 1 ? 4 : tokens[i].utf8.count
                (text, i) = (text + tokens[i], i + 1)
            }
            if isBracketed {
                guard i < tokens.count, tokens[i] == ")" else { return nil }
                i += 1
            }
            guard (1..<33).contains(text.utf8.count), i + 1 < tokens.count, tokens[i] == "_" else { return nil }
            let hasLetters = text.contains(where: \.isLetter)
            i += 1
            let closing = tokens[i...].prefix { $0 == "{" || $0 == "(" }.count
            i += closing
            guard i < tokens.count, let base = Int(tokens[i]), (2...16).contains(base), i + closing < tokens.count, tokens[(i + 1)..<(i + 1 + closing)].allSatisfy({ $0 == "}" || $0 == ")" }) else { return nil }
            let digits = text.compactMap(\.hexDigitValue)
            // 5_{2} may be the second 5, and 3F_{2} is three times a force.
            guard digits.count > 1 || !hasLetters && digits[0] < base, !hasLetters || base == 16 else { return nil }
            return (Numeral(digits: digits, base: base), i + 1 + closing)
        }
    }

    /// What the line says about numbers with a base, and what it comes to. `nil` if it has none, or more than plain calculations.
    ///
    /// - Parameter above: The value of the line above if that had such numbers, for a line that starts with `=`.
    static func judge(_ latex: String, after above: Double?) -> (finding: Finding, value: Double)? {
        guard hasIndexedNumber(latex) || above != nil && latex.first == "=", latex.utf8.count < 200, let raw = Lexer.raw(latex) else { return nil }
        let tokens = raw.filter { $0 != "\\quad" }, isFollowing = tokens.first == "=" && above != nil
        guard let (sides, _) = Reckoner.sides(tokens, from: isFollowing ? 1 : 0, { tokens, i in Numeral.read(tokens, i).map { (Reckoner.Value(amount: $0.0.value), $0.end) } }), let last = sides.last else { return nil }
        let found = sides.flatMap(\.places).compactMap { Numeral.read(tokens, $0)?.0 }
        guard isFollowing || found.contains(where: { $0.base != 10 }) else { return nil }
        if let wrong = found.first(where: { n in n.digits.contains { $0 >= n.base } }) {
            return (.wrong(Mistake(.arithmetic, "In base $\(wrong.base)$ the largest digit is $\(wrong.base - 1)$, so $\(wrong.latex)$ is no number.", weight: 6), correction: nil), last.value.amount)
        }
        if isFollowing, let above, abs(above - sides[0].value.amount) > 1e-9 {
            return (.wrong(Mistake(.arithmetic, "The line above comes to $\(text(above))$, and this comes to $\(text(sides[0].value.amount))$.", weight: 4), correction: nil), last.value.amount)
        }
        for (a, b) in zip(sides, sides.dropFirst()) where abs(a.value.amount - b.value.amount) > 1e-9 {
            // (3)_{4} = 3\cdot 4\cdot 5\cdot 6 is a rising factorial.
            let front = tokens[a.range], next = tokens[b.range]
            if front.first == "(", next.count > 2, next.first == front.dropFirst().first { return nil }
            return (difference(a, b, tokens), last.value.amount)
        }
        return (sides.count > 1 || isFollowing ? .correct() : .silent, last.value.amount)
    }

    /// `1_`, `F_` or `)_`
    private static func hasIndexedNumber(_ latex: String) -> Bool {
        var last: UInt8 = 0
        for c in latex.utf8 {
            if c == 95, (48...57).contains(last) || (65...70).contains(last) || last == 41 { return true }
            if c != 32 { last = c }
        }
        return false
    }

    private static func text(_ value: Double) -> String { value == value.rounded() && abs(value) < 1e12 ? "\(Int(value))" : Difference.text(value) }

    private static func difference(_ a: Reckoner.Side, _ b: Reckoner.Side, _ tokens: [String]) -> Finding {
        func own(_ side: Reckoner.Side) -> Numeral? { side.isCalculation ? nil : side.places.first.flatMap { Numeral.read(tokens, $0)?.0 } }
        let bases = Set(a.places.compactMap { Numeral.read(tokens, $0)?.0.base }), front = Lexer.latex(tokens[a.range])
        // 101_{2}+11_{2} = 1010_{2}
        if a.isCalculation, bases.count == 1, let base = bases.first, base != 10, let new = own(b), new.base == base, let right = Numeral(a.value.amount, base: base) {
            return .wrong(Mistake(.arithmetic, "Check $\(front)$. In base $\(base)$ a column is full at $\(base)$, and then $1$ is carried.", weight: 5), correction: right.latex)
        }
        // 1011_{2} = 13, 13 = 1011_{2}
        let numerals = [own(a), own(b)]
        if let shown = numerals.first(where: { $0 != nil && $0?.base != 10 }) ?? nil {
            let isFirst = numerals[0]?.latex == shown.latex, right = isFirst ? own(b).flatMap { Numeral(a.value.amount, base: $0.base)?.latex } ?? text(a.value.amount) : Numeral(a.value.amount, base: shown.base)?.latex
            return .wrong(Mistake(.arithmetic, "The digits of $\(shown.latex)$ stand for $\(shown.worked)$, and that is $\(text(shown.value))$, not $\(text(isFirst ? b.value.amount : a.value.amount))$.", weight: 6), correction: right)
        }
        return .wrong(Mistake(.arithmetic, "Check $\(front)$: it is $\(text(a.value.amount))$, not $\(text(b.value.amount))$.", weight: 3), correction: text(a.value.amount))
    }
}
