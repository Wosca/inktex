import Foundation

/// Numbers with words behind them: `12\text{ percent}`, `5\text{ ‰}`, `3.5\text{ million}`, `2\text{ Dutzend}`.
enum SpokenNumbers {
    private static let percent: Set<String> = ["percent", "per cent", "pct", "prozent", "prozentpunkt", "prozentpunkte", "prozentpunkten", "percentage point", "percentage points", "pp", "pour cent", "por ciento", "per cento"]
    private static let perMille: Set<String> = ["promille", "per mille", "per mill", "permille", "pour mille", "por mil"]

    /// Words for hundredths and thousandths behind a number as `\%` and as a fraction: `5\text{ ‰}` is `\frac{5}{1000}`.
    static func shares(_ tokens: [String]) -> [String] {
        guard tokens.contains(where: { $0 == "\\permil" || $0.first == "\"" }) else { return tokens }
        var result: [String] = []
        for token in tokens {
            guard let last = result.last, ExpressionParser.isNumber(last), token == "\\permil" || token.first == "\"" else { result.append(token); continue }
            let words = token.dropFirst().split(separator: " ").map(String.init)
            // percent of
            let isWithOf = words.count > 1 && Words.ofs.contains(words[words.count - 1]), name = (isWithOf ? words.dropLast() : words).joined(separator: " ")
            if percent.contains(name) { result.append("\\%") } else if token == "\\permil" || perMille.contains(name) {
                result.replaceSubrange((result.count - 1)..., with: ["\\frac", "{", last, "}", "{", "1000", "}"])
            } else { result.append(token); continue }
            if isWithOf { result.append("\"" + words[words.count - 1]) }
        }
        return result
    }

    /// `\varnothing = \frac{2+3+1}{3} = 2` without the sign for an average, and `p\% = \frac{30}{200} = 15\%` with `p` as the share.
    static func named(_ tokens: [String]) -> [String] {
        guard tokens.count > 4, let equals = tokens.firstIndex(of: "="), (1...2).contains(equals) else { return tokens }
        if tokens[0] == "\\emptyset", equals == 1, tokens[2...].contains(where: { $0 == "=" || $0 == "+" }), tokens[2...].contains(where: { $0 == "\\frac" || $0 == ":" }) { return Array(tokens[2...]) }
        guard equals == 2, tokens[1] == "\\%", ExpressionParser.isLetter(tokens[0]), tokens.last == "\\%", tokens[3...].contains("=") else { return tokens }
        return [tokens[0]] + tokens[2...]
    }

    private static let large = [
        ("10^{3}", "Tsd|tausend|thousands?|T(?=€)"), ("10^{6}", "Mio|Mill|millions?|Millionen|millones|milioni"), ("10^{9}", "Mrd|Milliarden?|milliards?|miliardi|billions?|bn"), ("10^{12}", "trillions?|Billionen"),
        ("12", "Dutzend|dozens?"),
    ]

    private static let gap = #"(?:\\[,;: ]|[ ~])*"#, text = #"\\(?:text|mathrm|textrm|mbox)\{ *"#

    /// `3.5\text{ million}` as `3.5\cdot 10^{6}`; `nil` without such words.
    ///
    /// - Parameter isLongScale: A billion has twelve zeros, as in German.
    static func inFigures(_ latex: String, isLongScale: Bool = false) -> String? {
        guard latex.utf8.contains(92), ["io", "ill", "rd", "sd", "ousand", "ausend", "bn", "utzend", "ozen", "T€", "TEUR"].contains(where: latex.contains) else { return nil }
        var result = latex.replacingOccurrences(of: "TEUR", with: "T€")
        if isLongScale { result = result.replacingOccurrences(of: "\(text)[Bb]illion *\\}", with: "\\\\text{ Billionen}", options: .regularExpression) }
        for (factor, words) in large {
            // 2\text{ billion}:4\text{ million}
            result = result.replacingOccurrences(of: "(?i)(:|/|\\\\div)\(gap)([0-9][0-9.,{}]*)\(gap)\(text)(?:\(words))\\b\\.? *", with: "$1($2\\\\cdot \(factor))\\\\text{", options: .regularExpression)
            result = result.replacingOccurrences(of: "(?i)(?<=[0-9])\(gap)\(text)(?:\(words))\\b\\.? *", with: "\\\\cdot \(factor)\\\\text{", options: .regularExpression)
        }
        return result == latex ? nil : result.replacingOccurrences(of: "\\text{}", with: "")
    }

    /// `3\text{ d} = 72\text{ h}` with days, and `3\text{ a} = 300\text{ m}^{2}` with a hundred square metres each. On their own these letters are names.
    static func inLongUnits(_ latex: String) -> String? {
        func has(_ units: String) -> Bool { latex.range(of: "\(text)(?:\(units)) *\\}", options: .regularExpression) != nil }
        guard latex.utf8.contains(61), ["{d}", " d}", " d }", "{a}", " a}", " a }"].contains(where: latex.contains), !latex.contains("\\int"), !latex.contains("\\frac{\\") else { return nil }
        let end = #" *\}(?!\^|[a-zA-Z])"#
        if has("d"), has("h|min|s|Stunden|hours|Minuten|minutes|Wochen?|weeks?") {
            return latex.replacingOccurrences(of: "(?<=[0-9])\(gap)\(text)d\(end)", with: "\\\\text{ days}", options: .regularExpression)
        }
        guard has("a"), has("ha") || latex.range(of: "\(text)k?m *\\}\(gap)\\^\\{?2", options: .regularExpression) != nil else { return nil }
        return latex.replacingOccurrences(of: "(?<=[0-9])\(gap)\(text)a\(end)", with: "\\\\cdot 100\\\\text{ m}^{2}", options: .regularExpression)
    }

    /// The sides without spaces and units
    private static func sides(_ figures: String) -> [String] {
        figures.replacingOccurrences(of: "\\approx", with: "=").replacingOccurrences(of: #"\\text\{[^{}]*\}|\\[,;: ]|\\\$|[ ~{}]"#, with: "", options: .regularExpression).components(separatedBy: "=")
    }

    /// `8.4\cdot 10^{9} = 8.4\text{ billion}` says the same twice.
    static func isSame(_ figures: String) -> Bool {
        let all = sides(figures)
        return all.count > 1 && Set(all).count == 1
    }

    /// Whether every side has such a word or is a large number: only then the words cannot be left out, as in `2\cdot 1.03^{10} = 2.69\text{ million}`.
    static func isAboutSize(_ figures: String) -> Bool {
        let all = sides(figures), isDozen = figures.contains("\\cdot 12")
        // \frac{1.2\text{ billion}}{300\text{ million}} is a plain number.
        let isRatio = all.contains { $0.components(separatedBy: "\\cdot10^").count == 3 && ($0.hasPrefix("\\frac") || $0.contains(":(")) }
        return all.count > 1 && all.allSatisfy { side in
            if side.contains("\\cdot10^") || side.contains("\\cdot12") { return true }
            let digits = side.filter { $0 != "." && $0 != "," }
            return digits.count > (isDozen || isRatio ? 0 : 2) && digits.allSatisfy(\.isNumber)
        }
    }
}
