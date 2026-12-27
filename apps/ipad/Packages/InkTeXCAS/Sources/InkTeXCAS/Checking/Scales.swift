import Foundation

/// The scale of a map, `1:50000`, and rows that put two quantities side by side: `3.5\text{ cm} \to 1.75\text{ km}`, `3\text{ kg}: 6\text{ €}`.
enum Scales {
    /// 50000 for `1:50000`, `M\ 1:50000` and `\text{scale }1:50000`
    static func scale(_ latex: String) -> Double? {
        guard latex.utf8.contains(58), latex.utf8.count < 60, var tokens = Lexer.raw(latex) else { return nil }
        while let first = tokens.first, first.first == "\"" || first == "M" || first == "=" { tokens.removeFirst() }
        if tokens.first == ":" { tokens.removeFirst() }
        guard tokens.count == 3, tokens[0] == "1", tokens[1] == ":", let n = Double(tokens[2].filter { $0 != "." }), n > 1, n == n.rounded() else { return nil }
        return n
    }

    /// Whether `1:2:3` gives the parts of a whole that the next line adds: `1+2+3 = 6`.
    static func isRatio(_ latex: String, usedIn next: String) -> Bool {
        guard latex.utf8.contains(58), latex.utf8.count < 40, next.utf8.contains(43), let tokens = Lexer.raw(latex), tokens.count > 4, tokens.count % 2 == 1 else { return false }
        let parts = stride(from: 0, to: tokens.count, by: 2).map { tokens[$0] }
        guard parts.allSatisfy(ExpressionParser.isNumber), stride(from: 1, to: tokens.count, by: 2).allSatisfy({ tokens[$0] == ":" }), let sum = Lexer.raw(next)?.prefix(while: { $0 != "=" }) else { return false }
        return sum.filter { $0 != "+" && $0 != "(" && $0 != ")" } == parts
    }

    struct Row {
        /// In the basic unit
        var from: Double, to: Double, tolerance: Double
        var areLengths: Bool
        var isDivision: Bool
    }

    private static let signs: Set<String> = [":", "\\rightarrow", "\\Rightarrow", "=", "\\leftrightarrow", "\\approx"]
    private static let metre = PhysicalUnit.atoms["m"]

    /// `nil` unless the line consists of two quantities with their units.
    static func row(_ latex: String) -> Row? {
        guard latex.utf8.count < 120, latex.contains("text") || latex.contains("math"), let raw = Lexer.raw(latex) else { return nil }
        var tokens = raw.filter { $0 != "\\quad" }
        // \hat{=}
        if let i = tokens.indices.first(where: { tokens[$0...].starts(with: ["{", "=", "}"]) }) { tokens.replaceSubrange(i...(i + 2), with: ["="]) }
        guard (5...16).contains(tokens.count), let (from, a, step, at) = quantity(tokens[...]), at < tokens.count else { return nil }
        let isWord = tokens[at].first == "\"", isDivision = tokens[at] == ":"
        guard isWord || signs.contains(tokens[at]), let (to, b, other, end) = quantity(tokens[(at + 1)...]), end == tokens.count, let metre else { return nil }
        let areLengths = a.powers == metre.powers && b.powers == metre.powers
        guard areLengths || a.powers != b.powers else { return nil }
        return Row(from: from, to: to, tolerance: (from > 0 ? step / from : 0) + (to > 0 ? other / to : 0), areLengths: areLengths, isDivision: isDivision)
    }

    /// The number in the basic unit, the unit, half a step of the last digit, and where it ends
    private static func quantity(_ tokens: ArraySlice<String>) -> (Double, PhysicalUnit, Double, Int)? {
        guard tokens.count > 1, let number = tokens.first?.replacingOccurrences(of: ",", with: "."), let value = Double(number) else { return nil }
        let at = tokens.startIndex + 1
        guard UnitReader.isUnit(tokens[at]) || tokens[at] == "\\degree" else { return nil }
        guard let match = UnitReader.match(Array(tokens[at...]), at: 0) else { return nil }
        let places = number.firstIndex(of: ".").map { number.distance(from: $0, to: number.endIndex) - 1 } ?? 0, scale = match.unit.scale.double
        return (value * scale, match.unit, places == 0 && value == value.rounded() ? 0 : 0.5 * pow(10, -Double(places)) * scale, at + match.range.upperBound)
    }

    /// Whether two lengths fit the scale. `nil` if they are only one length in two units.
    static func judge(_ row: Row, _ scale: Double) -> Finding? {
        guard row.areLengths, row.from > 0, row.to > 0 else { return nil }
        let ratio = row.to / row.from, tolerance = row.tolerance + 1e-9
        if abs(ratio - 1) < 1e-9 { return nil }
        if abs(ratio / scale - 1) <= tolerance || abs(ratio * scale - 1) <= tolerance { return .correct() }
        // Two lengths on the map, or two in reality
        guard ratio > 10 || ratio < 0.1 else { return nil }
        let written = scale < 1e15 ? "\(Int(scale))" : "\(scale)"
        return .wrong(Mistake(.units, "At a scale of $1:\(written)$, a length is $\(written)$ times as long in reality.", weight: 7), correction: nil)
    }
}
