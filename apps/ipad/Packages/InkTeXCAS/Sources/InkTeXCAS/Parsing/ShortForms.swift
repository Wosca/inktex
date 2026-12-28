import Foundation

/// Other ways to write powers, combinations and logarithms, put into the usual one.
enum ShortForms {
    private static let raised: [Character: Character] = ["⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9", "⁺": "+", "⁻": "-", "ⁿ": "n"]
    private static let lowered: [Character: Character] = ["₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9", "ₙ": "n"]

    /// `10⁻³` as `10^{-3}`, `x₁` as `x_{1}`
    static func scripts(_ text: String) -> String {
        guard text.contains(where: { raised[$0] != nil || lowered[$0] != nil }) else { return text }
        var result = "", open: Character?
        for c in text {
            let (sign, plain): (Character?, Character) = raised[c].map { ("^", $0) } ?? lowered[c].map { ("_", $0) } ?? (nil, c)
            if sign != open {
                if open != nil { result += "}" }
                if let sign { result += "\(sign){" }
                open = sign
            }
            result.append(plain)
        }
        return open == nil ? result : result + "}"
    }

    /// `\text{ €/kg}` as `\text{ EUR/kg}`, as the sign becomes a text of its own elsewhere, and `\euro` as `€`
    static func euros(_ text: String) -> String {
        var text = text
        for command in ["\\texteuro", "\\officialeuro", "\\euro"] where text.contains(command) { text = text.replacingOccurrences(of: command, with: "€") }
        guard text.contains("€") else { return text }
        var result = "", command = "", isText: [Bool] = []
        for c in text {
            if c == "{" { isText.append(isText.last == true || ["\\text", "\\mathrm", "\\mbox", "\\textrm", "\\textbf", "\\textit", "\\operatorname"].contains(command)) } else if c == "}" { _ = isText.popLast() }
            command = c == "\\" ? "\\" : c.isLetter && command.first == "\\" ? command + String(c) : ""
            result += c == "€" && isText.last == true ? "EUR" : String(c)
        }
        // 3\text{ €}\,20
        return result.replacingOccurrences(of: #"(?<![0-9.,])([0-9]+)((?:\\,| )*(?:€|\\(?:text|mathrm)\{ *EUR *\}))(?:\\,| )*([0-9]{2})(?![0-9.,:]|(?:\\,| )*\\(?:text|mathrm))"#, with: "$1.$3$2", options: .regularExpression)
    }

    /// `{}_{5}C_{2}`, `^{5}C_{2}`, `5C2` as `\binom{5}{2}`, the same with `P` for permutations, and `^{2}\log 8` as `\log_{2}8`.
    static func spelledOut(_ tokens: [String]) -> [String] {
        let tokens = goal(arrow(sentence(introduction(constant(isEqual(tokens))))))
        guard tokens.contains(where: { $0 == "C" || $0 == "P" }) || tokens.contains("\\log") && tokens.contains("^") else { return tokens }
        var result: [String] = [], i = 0
        while i < tokens.count {
            // Nothing stands in front that a script could belong to.
            let isFree = i == 0 || ["+", "-", "=", "(", "[", "\\cdot", "\\times", "\\div", "/", "{", "}", ",", "\\Rightarrow"].contains(tokens[i - 1])
            if isFree, let (new, end) = logarithm(tokens, i) ?? combination(tokens, i) {
                result += new
                i = end
            } else {
                result.append(tokens[i])
                i += 1
            }
        }
        return result
    }

    /// `\frac{3}{4}\text{ of }28\text{ is }21` with an equals sign: a calculation in front of "is", and a number behind it.
    private static func isEqual(_ tokens: [String]) -> [String] {
        guard let word = tokens.lastIndex(where: { $0.first == "\"" }), word > 2, word + 1 < tokens.count, Words.verbs.contains(String(tokens[word].dropFirst())) else { return tokens }
        let front = tokens[..<word], isPart = front.contains { $0.first == "\"" }
        guard isPart || front.contains(where: { ["+", "-", "\\cdot", "\\times", "\\div"].contains($0) }), front.allSatisfy({ $0.first != "\"" || Words.ofs.contains(String($0.dropFirst())) }), !tokens.contains(where: { Relation(rawValue: $0) != nil }),
              tokens[(word + 1)...].allSatisfy({ ExpressionParser.isNumber($0) || ["\\frac", "{", "}", "-", "\\%"].contains($0) }) else { return tokens }
        return front + ["="] + tokens[(word + 1)...]
    }

    /// `x^{2} (+C)` and `x^{2} + \text{const.}` as `x^{2} + C`
    private static func constant(_ tokens: [String]) -> [String] {
        guard let plus = tokens.lastIndex(of: "+"), plus > 0, plus + 1 < tokens.count else { return tokens }
        let name = tokens[plus + 1]
        // \ln\phi = \mu + \text{const} is not about one certain constant.
        if ["\"const", "\"constant", "\"konst", "\"konstante"].contains(name), tokens.contains("\\int") || !tokens.contains("=") { return Array(tokens[...plus]) + ["C"] + tokens[(plus + 2)...] }
        guard ["C", "c", "K", "k"].contains(name), tokens[plus - 1] == "(", plus > 2, plus + 2 < tokens.count, tokens[plus + 2] == ")", !["+", "-", "(", "=", "\\cdot"].contains(tokens[plus - 2]) else { return tokens }
        return Array(tokens[..<(plus - 1)]) + tokens[plus...(plus + 1)] + tokens[(plus + 3)...]
    }

    /// `10\%\text{ of }50: 0.1\cdot 50 = 5` without what is asked for: the colon does not divide. Behind it, `20:5` would be a division if nothing were calculated.
    private static func introduction(_ tokens: [String]) -> [String] {
        guard let of = tokens.firstIndex(where: { $0.first == "\"" && Words.ofs.contains(String($0.dropFirst())) }), let colon = tokens[of...].firstIndex(of: ":"), let equals = tokens[colon...].firstIndex(of: "="), equals > colon + 2,
              colon > of + 1, !tokens[..<colon].contains(where: { Relation(rawValue: $0) != nil || $0 == "," }) else { return tokens }
        return ["\"part", ":"] + tokens[(colon + 1)...]
    }

    /// `\text{Let }x\text{ be the number. }2x+3 = 11` without the sentence.
    private static func sentence(_ tokens: [String]) -> [String] {
        guard tokens.count > 5, ["\"let", "\"sei", "\"seien", "\"soit", "\"sea", "\"sia", "\"seja"].contains(tokens[0]), ExpressionParser.isLetter(tokens[1]), tokens[2].first == "\"", !["\"and", "\"und", "\"or", "\"oder"].contains(tokens[2]),
              Relation(rawValue: tokens[3]) == nil, tokens[4...].contains(where: { Relation(rawValue: $0) != nil }) else { return tokens }
        return Array(tokens[3...])
    }

    /// `f:x\mapsto 3x+1` and `f:\mathbb{R}\to\mathbb{R}, x\mapsto 3x+1` as `f(x) = 3x+1`.
    private static func arrow(_ tokens: [String]) -> [String] {
        guard tokens.count > 4, tokens[1] == ":", ExpressionParser.isLetter(tokens[0]) else { return tokens }
        var rest = tokens[2...]
        // The sets in front of the rule
        if let to = rest.firstIndex(of: "\\rightarrow"), let end = rest[to...].firstIndex(where: { [",", ";", "\\quad"].contains($0) }), end + 3 < tokens.count, rest[..<end].contains(where: { $0.hasPrefix("\\mathbb{") }) { rest = tokens[(end + 1)...].drop { $0 == "\\quad" } }
        if rest.starts(with: [tokens[0], "("]) { return Array(rest) }
        guard rest.count > 2, let x = rest.first, ExpressionParser.isLetter(x), rest[rest.startIndex + 1] == "\\mapsto" else { return tokens }
        return [tokens[0], "(", x, ")", "="] + rest.dropFirst(2)
    }

    /// `f'(x) = 0: 2x-4 = 0`, `f(x) = g(x): 2x+1 = x+3` and `f(2) = 5: 2m+1 = 5` with an arrow for the colon: what is asked for, and what it means.
    private static func goal(_ tokens: [String]) -> [String] {
        // Behind words or the name of an exercise
        guard tokens.contains(":"), let equals = tokens.firstIndex(of: "=") else { return tokens }
        if let start = (0..<equals).dropFirst().first(where: { ([":", ")", "."].contains(tokens[$0 - 1]) || tokens[$0 - 1].first == "\"") && value(tokens[$0..<equals]) != nil }) { return tokens[..<start] + goal(Array(tokens[start...])) }
        guard let at = tokens[equals...].firstIndex(of: ":"), let x = value(tokens[..<equals]) else { return tokens }
        let right = tokens[(equals + 1)..<at], rest = tokens[(at + 1)...], number = right.first == "-" ? right.dropFirst() : right
        guard value(right) == x || number.count == 1 && ExpressionParser.isNumber(number.first!), rest.contains(where: { $0 == x || ExpressionParser.isNumber(x) && ExpressionParser.isLetter($0) }), rest.contains(where: { Relation(rawValue: $0) != nil }) else { return tokens }
        return tokens[..<at] + ["\\Rightarrow"] + rest
    }

    /// The `x` of `f(x)`, `f''(x)` or `f_{1}(x)`, the 2 of `f(2)`
    private static func value(_ tokens: ArraySlice<String>) -> String? {
        if let minus = tokens.dropLast(2).indices.last, tokens[minus] == "-", ExpressionParser.isNumber(tokens[minus + 1]) { return value(ArraySlice(tokens[..<minus] + tokens[(minus + 1)...])) }
        guard tokens.count > 3, tokens.last == ")", let x = tokens.dropLast().last, ExpressionParser.isLetter(x) || ExpressionParser.isNumber(x), tokens[tokens.endIndex - 3] == "(", ExpressionParser.isLetter(tokens.first!) else { return nil }
        return tokens.dropFirst().dropLast(3).allSatisfy { ["^", "_", "{", "}", "\\prime"].contains($0) || ExpressionParser.isNumber($0) } ? x : nil
    }

    /// The content of a script, and where it ends.
    private static func script(_ tokens: [String], _ at: Int) -> (content: [String], end: Int)? {
        guard at + 1 < tokens.count, tokens[at] == "_" || tokens[at] == "^" else { return nil }
        guard tokens[at + 1] == "{" else { return ([tokens[at + 1]], at + 2) }
        guard let end = tokens[(at + 2)...].firstIndex(of: "}"), end > at + 2, !tokens[(at + 2)..<end].contains("{") else { return nil }
        return (Array(tokens[(at + 2)..<end]), end + 1)
    }

    /// Where a script without a base starts, as in `{}^{5}`.
    private static func bare(_ tokens: [String], _ i: Int) -> Int { tokens[i...].starts(with: ["{", "}"]) ? i + 2 : i }

    private static func logarithm(_ tokens: [String], _ i: Int) -> ([String], Int)? {
        guard case let start = bare(tokens, i), start < tokens.count, tokens[start] == "^", start > i || i == 0 || tokens[i - 1] != "}", let base = script(tokens, start), base.end < tokens.count, tokens[base.end] == "\\log" else { return nil }
        return (["\\log", "_", "{"] + base.content + ["}"], base.end + 1)
    }

    private static func combination(_ tokens: [String], _ i: Int) -> ([String], Int)? {
        func isCount(_ token: String) -> Bool { ExpressionParser.isNumber(token) && !token.contains(".") || ["n", "k", "r"].contains(token) }
        let start = bare(tokens, i)
        if start > i || i == 0 || tokens[i - 1] != "}", let n = script(tokens, start), n.end < tokens.count, let k = script(tokens, n.end + 1) { return written(tokens[n.end], n.content, k.content).map { ($0, k.end) } }
        // 5C2, but 5C_{2} is a constant
        guard i + 2 < tokens.count, isCount(tokens[i]), isCount(tokens[i + 2]), !tokens[i].contains(","), !tokens[i + 2].contains(",") else { return nil }
        return written(tokens[i + 1], [tokens[i]], [tokens[i + 2]]).map { ($0, i + 3) }
    }

    private static func written(_ letter: String, _ n: [String], _ k: [String]) -> [String]? {
        let templates: [String: [String]] = ["C": ["\\binom", "{", "n", "}", "{", "k", "}"], "P": ["\\frac", "{", "(", "n", ")", "!", "}", "{", "(", "n", "-", "(", "k", ")", ")", "!", "}"]]
        return templates[letter]?.flatMap { $0 == "n" ? n : $0 == "k" ? k : [$0] }
    }
}
