import Foundation

/// The short verdict that stands behind a test or a solution: `3 = -3 \text{ f}`, `x = 2\ (\times)`, `x = 9\ \checkmark`, `x = 2 \text{ (valid)}`, and why there is no solution.
enum Verdicts {
    private static let end = #"(?=(\\[ ,;:!]|\s|~)*($|,|;|\\\\|\\vee|\\lor|\\wedge|\\land|\\quad|\\Rightarrow|\\text))"#
    private static let start = #"(?<=[0-9}])(\\[ ,;:!]|\\quad|\s|~)*(\\left)?"#
    private static let text = #"\\(text|mathrm|textrm|mbox)\{\s*"#
    /// `(\text{F})`, `\text{(F)}` and `\text{f}`, but `5\text{ F}` has a unit.
    private static func marks(_ small: String, _ all: String, _ signs: String) -> String {
        #"(\(\s*"# + text + "(" + all + #")\.?\s*\}\s*(\\right)?\)|"# + text + #"\(\s*("# + all + #")\.?\s*\)\s*\}|"# + text + "(" + small + #")\.?\s*\}|\(\s*("# + signs + #")\s*(\\right)?\))"#
    }
    private static let isFalse = expression(start + "(" + marks(#"f|fA|f\.\s?A"#, #"f|F|fA|FA|f\.\s?A"#, #"\\times|\\lightning|\\xmark|✗|✘|×|f"#) + #"|\\lightning|\\xmark|✗|✘)"# + end)
    private static let isTrue = expression(start + "(" + marks(#"w|wA|w\.\s?A"#, #"w|W|wA|WA|w\.\s?A|ok|OK"#, #"\\checkmark|✓|✔|w"#) + "|✓|✔)" + end)
    private static let isBareCross = expression(start + #"\\times"# + end), letters = expression(#"(?<![A-Za-z\\{])[fw](?![A-Za-z])"#)
    private static func expression(_ pattern: String) -> NSRegularExpression? { try? NSRegularExpression(pattern: pattern) }

    private static func replacing(_ pattern: NSRegularExpression?, in text: String, with new: String) -> String {
        pattern?.stringByReplacingMatches(in: text, range: NSRange(text.startIndex..., in: text), withTemplate: new) ?? text
    }

    /// With words for the letters f and w ("falsch", "wahr") and for ticks and crosses behind a number.
    static func spelledOut(_ latex: String) -> String {
        guard latex.utf8.contains(61), hasMark(latex) else { return latex }
        // F = 3(f) has a letter f.
        if ["(f)", "(w)"].contains(where: latex.contains), case let rest = latex.replacingOccurrences(of: "(f)", with: "").replacingOccurrences(of: "(w)", with: ""), replacing(letters, in: rest, with: "") != rest { return latex }
        let text = latex.contains("\\checkmark") || latex.contains("✓") ? replacing(isBareCross, in: latex, with: "\\\\text{ false}") : latex
        return replacing(isTrue, in: replacing(isFalse, in: text, with: "\\\\text{ false}"), with: "")
    }

    /// A quick look for one of the marks: a single f or w in brackets, or a sign for right or wrong.
    private static func hasMark(_ latex: String) -> Bool {
        var part = 0
        for byte in latex.utf8 {
            switch byte {
            case 40, 123: part = 1
            case 102, 119, 70, 87, 111, 79: part = part == 1 ? 2 : 0
            case 32: break
            case 65, 46, 107, 75: if part != 2 { part = 0 }
            case 41, 125: if part == 2 { return true } else { part = 0 }
            case 128...: if latex.contains(where: { "✓✔✗✘×".contains($0) }) { return true } else { part = 0 }
            default: part = 0
            }
        }
        return ["\\times", "\\checkmark", "\\lightning", "\\xmark"].contains(where: latex.contains)
    }

    /// Words that only say that a value is right.
    private static let confirmations: Set<String> = [
        "valid", "is valid", "works", "it works", "ok", "okay", "correct", "is correct", "true", "checks", "checks out", "holds", "accept", "accepted", "acceptable", "yes", "good",
        "wahr", "wahre aussage", "stimmt", "passt", "gültig", "richtig", "ist lösung", "ist eine lösung", "zulässig", "ja", "voldoet", "klopt", "geldig", "valide", "valable", "vrai", "convient", "oui", "válida", "válido", "sí", "cumple", "sirve", "verdadero", "accettabile", "vero", "va bene",
    ]
    private static let reasons = ["da", "weil", "denn", "wegen", "because", "since", "as", "due to", "car", "puisque", "parce que", "porque", "ya que", "perché", "poiché", "omdat", "want"]

    /// The tokens of a line without words that confirm a value, and "no solution" or "not possible" without the reason behind it: `\text{keine Lösung, da }x \neq 2`.
    static func plain(_ tokens: [String]) -> [String] {
        guard tokens.contains(where: { $0.first == "\"" }) else { return tokens }
        if let gap = gap(tokens) { return gap }
        if let at = tokens.first == "\\therefore" || tokens.first == "\\Rightarrow" ? 1 : 0, at + 1 < tokens.count, tokens[at].first == "\"", case let word = String(tokens[at].dropFirst()), case let isNone = Words.verdict(word) == .noSolution, isNone || Remarks.refuses(tokens, at: at) || isZeroBelow(tokens, at) {
            let rest = tokens[(at + 1)...], isStatement = rest.contains { Relation(rawValue: $0) != nil || $0 == "\\in" || $0 == "\\notin" }
            let hasReason = rest.first == "(" || reasons.contains { word.hasSuffix(" " + $0) || word.contains(" " + $0 + " ") } || rest.first.map { first in reasons.contains { first == "\"" + $0 || first.hasPrefix("\"" + $0 + " ") } } == true
            if hasReason && isStatement || rest.first == "(" && isNone { return tokens[..<at] + [isNone ? "\"no solution" : "\"not possible"] }
            if Array(rest) == ["0"] || Array(rest) == ["=", "0"] { return tokens[..<at] + ["\"rejected"] }
        }
        guard tokens.contains(where: { $0.first == "\"" && confirmations.contains(String($0.dropFirst())) }) else { return tokens }
        var result: [String] = [], i = 0
        func isEnd(_ i: Int) -> Bool { i >= tokens.count || [",", ";", "\\vee", "\\wedge", "\\quad"].contains(tokens[i]) || tokens[i].first == "\"" && (Words.or.contains(String(tokens[i].dropFirst())) || Words.and.contains(String(tokens[i].dropFirst()))) }
        while i < tokens.count {
            let isInside = tokens[i] == "(" && i + 2 < tokens.count && tokens[i + 2] == ")", at = isInside ? i + 1 : i
            if tokens[at].first == "\"", confirmations.contains(String(tokens[at].dropFirst())), isEnd(isInside ? i + 3 : i + 1), let last = result.last, ExpressionParser.isNumber(last) || last == "}", result.contains(where: { Relation(rawValue: $0) != nil }) { i = isInside ? i + 3 : i + 1 } else {
                result.append(tokens[i])
                i += 1
            }
        }
        return result
    }

    /// `\text{denominator} = 0: x = 2` names a gap of the domain, as `\text{excluded}: x = 2` does. An equation such as `x^{2}-4 = 0` behind these words is solved on its own.
    private static func gap(_ tokens: [String]) -> [String]? {
        guard let word = tokens.first, word.first == "\"", Remarks.namesDenominator(word) else { return nil }
        let isZero = ["zero", "null", "cero"].contains(where: word.hasSuffix), zero = isZero ? 1 : tokens.starts(with: [word, "=", "0"]) ? 3 : tokens.starts(with: [word, "0"]) ? 2 : word == "\"denominator" && tokens.suffix(2) == ["=", "0"] ? 1 : 0
        guard zero > 0 else { return nil }
        let rest = Array(tokens[zero...].drop { $0 == ":" || $0 == "," || $0 == "\\Rightarrow" || $0.first == "\"" })
        guard rest.count > 2, zero == 1 || rest.count < tokens.count - zero else { return nil }
        return (ExpressionParser.isName(rest[0]) && rest[1] == "=" ? ["\"excluded", ":"] : ["\"aside", ":"]) + rest
    }

    /// `\text{denominator} = 0`
    private static func isZeroBelow(_ tokens: [String], _ at: Int) -> Bool { tokens[(at + 1)...] == ["=", "0"] && Remarks.refuses([tokens[at], "0"], at: 0) }

    // MARK: The two sides

    static let leftSide = "\\mathbf{LHS}", rightSide = "\\mathbf{RHS}"

    /// One name for `LHS`, `\text{LS}:` and `\text{Check: left side}` in front of the value of one side.
    static func withSides(_ tokens: [String]) -> [String] {
        guard tokens.count > 2, tokens.contains(where: { $0 == "S" || $0 == leftSide || $0 == rightSide || $0.first == "\"" && ($0.last == "s" || $0.last == "e") }) else { return tokens }
        var result: [String] = [], i = 0
        func isNamed(_ end: Int) -> Bool { end < tokens.count && ["=", ":", "\\neq"].contains(tokens[end]) }
        while i < tokens.count {
            let isStart = i == 0 || [",", ";", "\\quad", "\\neq", ":", "="].contains(tokens[i - 1]) || tokens[i - 1].first == "\""
            if tokens[i] == leftSide || tokens[i] == rightSide {
                result.append(tokens[i])
                i += 1
            } else if isStart, tokens[i] == "L" || tokens[i] == "R", let end = tokens[i...].prefix(3).firstIndex(of: "S"), end == i + 2 && tokens[i + 1] == "H" || end == i + 1, isNamed(end + 1) || end + 1 == tokens.count && i > 0 {
                result.append(tokens[i] == "L" ? leftSide : rightSide)
                i = end + 1
            } else if tokens[i].first == "\"", isNamed(i + 1) || i + 1 == tokens.count && i > 0 && tokens[i - 1] == "\\neq", let side = Words.sides.first(where: { (" " + tokens[i].dropFirst().uppercased()).hasSuffix(" " + $0.key) }) {
                let words = tokens[i].dropLast(side.key.count + 1)
                result += (words.count > 1 ? [String(words), ":"] : []) + ["\\mathbf{\(side.value)}"]
                i += 1
            } else {
                result.append(tokens[i])
                i += 1
                continue
            }
            if i < tokens.count, tokens[i] == ":" {
                result.append("=")
                i += 1
            }
        }
        return result
    }
}
