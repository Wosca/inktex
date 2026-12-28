import Foundation

/// A factor and the change in per cent that belongs to it: `\frac{250}{200} = 1.25 \Rightarrow +25\%`, `0.85 \Rightarrow -15\%`, `+5\% \Rightarrow q = 1.05`.
struct GrowthFactors {
    /// A number behind a sign, a name or some words
    private struct Value {
        var name: String?
        /// 1 for `+`, "more" and "increase", -1 for `-`, "less" and "decrease", 0 without any of them
        var sign = 0
        /// 0.25 for `25\%`
        var number: Double
        /// Half a unit of the last digit
        var slack: Double
        var isShare: Bool
        var hasComma: Bool
        /// Words that may say anything
        var isNoted: Bool

        /// Whether this is the change that a factor stands for. Without a sign it may be both.
        func isChange(of factor: Double) -> Bool {
            guard factor > 0, factor < 10 else { return false }
            return sign >= 0 && abs(factor - 1 - number) <= slack || sign <= 0 && abs(1 - factor - number) <= slack
        }
    }

    private static let arrows = ["\\Longrightarrow", "\\Rightarrow", "\\implies", "\\longrightarrow", "\\rightarrow", "\\to", "\\widehat{=}", "\\hat{=}"]
    private static let more: Set<String> = ["more", "increase", "increases", "growth", "rise", "up", "gain", "profit", "mehr", "zunahme", "wachstum", "anstieg", "steigerung", "erhöhung", "teurer", "gewinn"]
    private static let less: Set<String> = ["less", "decrease", "decreases", "decay", "fall", "down", "loss", "discount", "off", "weniger", "abnahme", "rückgang", "zerfall", "senkung", "billiger", "verlust", "rabatt"]
    private static let neutral: Set<String> = ["change", "of", "an", "a", "so", "is", "by", "also", "änderung", "veränderung", "prozentuale", "um", "von", "d.h.", "das", "sind", "ist"]

    /// The line in front of its last arrow, which is judged on its own.
    let front: String
    private let old: Value, new: Value
    /// What stands in front is a new value divided by an old one, or factors multiplied by one another.
    private let isFactor: Bool

    /// The line starts with its arrow and goes on from the one above.
    let isFollowing: Bool

    /// `nil` unless there is a number on one side of an arrow and a share on the other one.
    init?(_ latex: String, below above: String?) {
        guard latex.utf8.contains(37), latex.utf8.count < 200, let arrow = Self.arrow(latex), case let start = latex[..<arrow.lowerBound], case let isFollowing = start.allSatisfy({ $0 == " " || $0 == "$" }), let front = isFollowing ? above : String(start), front.utf8.count < 200,
              let old = Self.last(front), let new = Self.value(String(latex[arrow.upperBound...])), old.isShare || new.isShare else { return nil }
        (self.front, self.old, self.new, self.isFollowing) = (front, old, new, isFollowing)
        isFactor = old.name == "q" || Self.isQuotient(front)
    }

    /// `25\% = 50` for `25\% \Rightarrow 50` or `25\%: 50\text{ g}`, one line of a rule of three.
    /// - Parameter hasWhole: The page has said what `100\%` are.
    static func row(_ latex: String, hasWhole: Bool) -> String? {
        guard latex.utf8.contains(37), latex.utf8.count < 80, !latex.replacingOccurrences(of: "{=}", with: "").contains("="), let sign = arrow(latex) ?? latex.range(of: ":") else { return nil }
        let sides = [String(latex[..<sign.lowerBound]), String(latex[sign.upperBound...])]
        guard let share = sides.firstIndex(where: { value($0).map { $0.isShare && $0.sign == 0 && !$0.isNoted } == true }), let size = amount(sides[1 - share]), hasWhole || size.number >= 5, hasWhole || size.hasUnit || latex[sign] != ":" else { return nil }
        return sides.joined(separator: "=")
    }

    /// 50 for `50\text{ g}`
    private static func amount(_ latex: String) -> (number: Double, hasUnit: Bool)? {
        guard let tokens = Lexer.raw(latex), tokens.count < 8, let first = tokens.first, ExpressionParser.isNumber(first), !tokens.contains(where: { ["+", "-", "\\cdot", "\\times", "/", ":", "\\frac", "\\%", "%"].contains($0) }), tokens.count == 1 || tokens[1] != "^" else { return nil }
        return Double(first.filter { $0 != "{" && $0 != "}" }.replacingOccurrences(of: ",", with: ".")).map { ($0, tokens.count > 1) }
    }

    /// The change below the line with its factor: `-20\%` below `0.8 = 80\%`
    static func fits(_ latex: String, below above: String) -> Bool {
        guard latex.utf8.contains(37), latex.utf8.count < 80, above.utf8.count < 200, let new = value(latex), new.isShare, let old = last(above) else { return false }
        return old.sign == 0 && new.isChange(of: old.number)
    }

    var hasDecimalComma: Bool { old.hasComma || new.hasComma }

    /// `nil` if nothing here speaks for a factor.
    func judge() -> Finding? {
        let finding = new.isShare ? change() : factor()
        return finding?.rank == 3 && (old.isNoted || new.isNoted) ? nil : finding
    }

    /// `1.25 \Rightarrow +25\%`
    private func change() -> Finding? {
        guard old.sign == 0 else { return nil }
        let v = old.number, p = new.number
        if new.isChange(of: v) { return .correct() }
        let isSame = abs(p - v) <= new.slack, isRate = old.name == "q" && ["p", "i", "r", "z"].contains(new.name)
        if isSame, new.sign == 0, !isRate { return .correct() }
        // 1.25\cdot 80 = 100 \Rightarrow +25\%: 100 is the new value, not the factor.
        if v >= 5, !isFactor { return .silent }
        // \frac{260-200}{200} = 0.3 is the change itself, 1.25 alone may be one.
        guard new.sign != 0 || isRate, isFactor || abs(p - abs(v - 1)) <= new.slack else { return isSame && new.sign > 0 && (v > 1 || !front.contains("=")) ? .silent : nil }
        let factor = Difference.text(v, significant: 6), share = Difference.text(v * 100, significant: 6), size = Difference.text(abs(v - 1) * 100, 2)
        let hint = v > 1 ? "A factor of $\(factor)$ gives $\(share)\\%$ of the old value. The change is only the part above $100\\%$." : "A factor of $\(factor)$ leaves $\(share)\\%$ of the old value. The change is what is missing to $100\\%$\(new.sign > 0 ? ", so it is negative" : "")."
        return .wrong(Mistake(.percentage, hint, weight: 5), correction: (new.name.map { $0 + "=" } ?? "") + (isRate ? "" : v > 1 ? "+" : "-") + size + "\\%")
    }

    /// `+5\% \Rightarrow q = 1.05`
    private func factor() -> Finding? {
        let p = old.number, v = new.number, share = Difference.text(p * 100, significant: 6), decimal = Difference.text(p, significant: 6)
        func isRight(_ goal: Double) -> Bool { abs(goal - v) <= new.slack }
        guard p > 0, p < 10, new.sign == 0 else { return nil }
        if isRight(p), old.sign == 0 { return .correct() }
        if isRight(1 + p) && old.sign >= 0 || isRight(1 - p) && old.sign <= 0 { return .correct() }
        let name = new.name.map { $0 + "=" } ?? "", right = name + Difference.text(old.sign < 0 ? 1 - p : 1 + p, significant: 6)
        if isRight(1 + p) || isRight(1 - p) { return .wrong(Mistake(.percentage, old.sign > 0 ? "With $+\(share)\\%$ the value grows, so the factor is greater than $1$." : "With $-\(share)\\%$ the value shrinks, so the factor is less than $1$.", weight: 6), correction: right) }
        let sign = old.sign < 0 ? "-" : "+", way = old.sign < 0 ? -1.0 : 1.0
        guard [p * 10, p / 10, p * 100].contains(where: { isRight(1 + way * $0) && $0 != 0 }) else { return nil }
        return .wrong(Mistake(.percentage, "$\(share)\\%$ is $\(decimal)$, so the factor is $1\(sign)\(decimal)$.", weight: 6), correction: right)
    }

    // MARK: Reading

    private static func arrow(_ latex: String) -> Range<String.Index>? {
        arrows.compactMap { sign in
            latex.range(of: sign, options: .backwards).flatMap { place in place.upperBound < latex.endIndex && sign.last != "}" && latex[place.upperBound].isLetter && latex[place.upperBound].isASCII ? nil : place }
        }.max { $0.lowerBound < $1.lowerBound }
    }

    /// The number that a line ends with: 1.25 for `\frac{250}{200} = 1.25`
    private static func last(_ latex: String) -> Value? {
        var text = latex[...], name: String?
        if let arrow = arrow(latex) { text = text[arrow.upperBound...] }
        if let sign = text.range(of: "\\approx", options: .backwards).map(\.lowerBound).map({ max($0, text.lastIndex(of: "=") ?? $0) }) ?? text.lastIndex(of: "=") {
            let front = text[..<sign].filter { $0 != " " }
            if front.count == 1 { name = front }
            text = text[sign...]
        }
        var result = value(String(text))
        if let name { result?.name = name }
        return result
    }

    /// `+25\%`, `p = 5\%`, `25\%\text{ more}`, `\cdot 1.05`
    private static func value(_ latex: String) -> Value? {
        guard latex.utf8.count < 80, var tokens = Lexer.raw(latex) else { return nil }
        var sign = 0, name: String?, isNoted = false
        // +72.8\%\text{ in 3 years}
        if let end = tokens.firstIndex(of: "\\%"), end + 1 < tokens.count, tokens[end + 1].first == "\"" { tokens = tokens[...end] + tokens[end...].filter { $0.first == "\"" } }
        tokens.removeAll { token in
            guard token.first == "\"" else { return token == "\\quad" }
            let words = token.dropFirst().lowercased().split { " ,:()".contains($0) }.map(String.init)
            if words.contains(where: more.contains) { sign = 1 } else if words.contains(where: less.contains) { sign = -1 } else if !words.allSatisfy(neutral.contains) { isNoted = true }
            return true
        }
        if tokens.count > 2, ExpressionParser.isName(tokens[0]), tokens[1] == "=" { (name, tokens) = (tokens[0], Array(tokens[2...])) }
        while let first = tokens.first, ["=", "\\approx", ":", "\\cdot", "\\times"].contains(first) { tokens.removeFirst() }
        if let first = tokens.first, first == "+" || first == "-" {
            guard sign == 0 else { return nil }
            sign = first == "+" ? 1 : -1
            tokens.removeFirst()
        }
        let isShare = tokens.last == "\\%" || tokens.last == "%"
        if isShare { tokens.removeLast() }
        // \frac{5}{4}
        let parts = tokens.filter { $0 != "{" && $0 != "}" }
        if !isShare, parts.count == 3, parts[0] == "\\frac", let a = Int(parts[1]), let b = Int(parts[2]), b > 0 { return Value(name: name, sign: sign, number: Double(a) / Double(b), slack: 1e-9, isShare: false, hasComma: false, isNoted: isNoted) }
        guard tokens.count == 1, case let text = tokens[0].filter({ $0 != "{" && $0 != "}" }).replacingOccurrences(of: ",", with: "."), let number = Double(text) else { return nil }
        let places = text.firstIndex(of: ".").map { text.distance(from: $0, to: text.endIndex) - 1 } ?? 0, scale = isShare ? 0.01 : 1
        return Value(name: name, sign: sign, number: number * scale, slack: 0.5 * pow(10, -Double(places)) * scale + 1e-9, isShare: isShare, hasComma: tokens[0].utf8.contains(44), isNoted: isNoted)
    }

    /// `\frac{250}{200} = 1.25`, `250:200 = 1.25`, `1.03^{5} = 1.159` and `1.2\cdot 0.8 = 0.96`
    private static func isQuotient(_ front: String) -> Bool {
        guard var tokens = Lexer.raw(front), let end = tokens.firstIndex(where: { $0 == "=" || $0 == "\\approx" }) else { return false }
        tokens = tokens[..<end].filter { $0 != "{" && $0 != "}" }
        let numbers = tokens.filter(ExpressionParser.isNumber).compactMap { Double($0.filter { $0 != "{" && $0 != "}" }.replacingOccurrences(of: ",", with: ".")) }
        if tokens.count == 3, numbers.count == 2, tokens[0] == "\\frac" || [":", "/", "\\div"].contains(tokens[1]) { return true }
        func isNear(_ value: Double) -> Bool { value > 0.3 && value < 3 && value != value.rounded() }
        if tokens.count == 3, tokens[1] == "^", numbers.count == 2 { return isNear(numbers[0]) }
        return numbers.count > 1 && numbers.allSatisfy(isNear) && tokens.enumerated().allSatisfy { $0 % 2 == 0 ? ExpressionParser.isNumber($1) : $1 == "\\cdot" || $1 == "\\times" }
    }
}
