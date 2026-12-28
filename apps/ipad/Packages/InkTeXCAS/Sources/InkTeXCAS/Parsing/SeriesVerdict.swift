import Foundation

/// What words such as `\text{the series diverges by the ratio test}` say about a sum, an integral or a sequence.
struct SeriesVerdict: Equatable, Sendable {
    var converges: Bool
    /// "Absolutely": the sum of the sizes is meant.
    var isAbsolute = false
    /// "Conditionally": it converges, but the sum of the sizes does not.
    var isConditional = false
    var isAboutSequence = false
    /// "Converges to": the value stands behind it.
    var hasValue = false
    /// What it is about stands in front of it on the same line.
    var isBehind = false

    private static let yes: Set<String> = ["converges", "convergent", "converge", "konvergiert", "konvergent", "konvergieren", "convergente"]
    private static let no: Set<String> = ["diverges", "divergent", "diverge", "divergiert", "divergieren", "divergente"]
    private static let negations: Set<String> = ["not", "doesnt", "isnt", "nt", "cannot", "nicht", "no", "non", "pas"]
    private static let absolute: Set<String> = ["absolutely", "absolut", "absolument", "absolutamente"]
    private static let conditional: Set<String> = ["conditionally", "bedingt"]
    private static let sequences: Set<String> = ["sequence", "folge", "suite", "sucesión", "successione"]
    private static let ends: Set<String> = ["to", "gegen", "as", "since", "because", "weil", "da", "denn", "für", "for", "with", "mit"]
    /// Words next to it that leave no doubt about what is said.
    private static let others: Set<String> = [
        "the", "this", "series", "sum", "integral", "improper", "it", "is", "are", "does", "and", "so", "hence", "thus", "therefore", "then", "also", "which", "by", "using", "from", "of", "a", "test", "testing", "ratio", "root", "p", "ptest", "pseries", "pseriestest", "comparison", "direct", "limit",
        "geometric", "harmonic", "alternating", "power", "nth", "term", "nthterm", "leibniz", "leibnizs", "criterion", "integraltest", "divergence", "convergence", "dct", "lct", "ast", "both", "die", "das", "der", "dem", "ein", "eine", "reihe", "summe", "uneigentliche", "ist", "somit", "daher", "folglich", "nach", "quotientenkriterium",
        "wurzelkriterium", "majorantenkriterium", "minorantenkriterium", "leibnizkriterium", "geometrische", "harmonische", "alternierende", "la", "série", "serie", "lintégrale", "est", "donc", "intégrale", "es", "è", "quindi",
    ]

    init?(_ text: String) {
        guard text.contains("verg") else { return nil }
        let words = Words.normal(text).replacingOccurrences(of: "test for divergence", with: "test").split(separator: " ").map(String.init)
        func has(_ all: Set<String>) -> Bool { words.contains(where: all.contains) }
        guard words.filter({ Self.yes.contains($0) || Self.no.contains($0) }).count == 1, let last = words.last else { return nil }
        let isNamed = Self.ends.contains(last)
        guard words.dropLast(isNamed ? 1 : 0).allSatisfy({ word in [Self.yes, Self.no, Self.negations, Self.absolute, Self.conditional, Self.sequences, Self.others].contains { $0.contains(word) } }) else { return nil }
        converges = has(Self.yes) != has(Self.negations)
        (isAbsolute, isConditional, isAboutSequence, hasValue) = (has(Self.absolute), has(Self.conditional), has(Self.sequences), converges && (last == "to" || last == "gegen"))
        guard converges || !isConditional else { return nil }
    }

    /// What stands in front of the words and behind them: `\sum\frac{1}{n}` and `p = 1` for `\sum\frac{1}{n}\text{ diverges since }p = 1`.
    static func apart(_ whole: [String]) -> (before: [String], verdict: SeriesVerdict, after: [String])? {
        let tokens = lettered(whole)
        guard let at = tokens.firstIndex(where: { $0.first == "\"" && $0.contains("verg") }), var verdict = SeriesVerdict(String(tokens[at].dropFirst())) else { return nil }
        var before = tokens[..<at], after = tokens[(at + 1)...]
        while let last = before.last, idle.contains(last) || last.first == "\"" && isIdle(last) { before.removeLast() }
        while let first = after.first, idle.contains(first) || first.first == "\"" && isIdle(first) { after.removeFirst() }
        // "Diverges to \infty", "for n \to \infty"
        if after.contains("\\infty"), !after.contains(where: { Relation(rawValue: $0) != nil }) { after = [] }
        if after.isEmpty { verdict.hasValue = false }
        // "Converges for |x| < 1" says where.
        if !after.isEmpty, let last = tokens[at].split(separator: " ").last, ["for", "für"].contains(last) { return nil }
        if verdict.hasValue, after.contains(where: { Relation(rawValue: $0) != nil }) { return nil }
        verdict.isBehind = !before.isEmpty
        return (Array(before), verdict, Array(after))
    }

    private static let idle: Set<String> = [",", ";", ":", ".", "=", "\\quad", "\\Rightarrow", "\\rightarrow", "\\therefore", "\\Leftrightarrow", "\\because", "!"]
    private static func isIdle(_ token: String) -> Bool { let text = String(token.dropFirst()); return Words.conclusions.contains(text) || Words.fillers.contains(text) || ["because", "since", "and", "as", "weil", "da", "denn", "und"].contains(text) }

    /// The recogniser may write the word letter by letter: `\frac{1}{n}diverges`.
    private static func lettered(_ tokens: [String]) -> [String] {
        guard tokens.contains("v"), let v = tokens.indices.dropLast(3).first(where: { tokens[$0] == "v" && tokens[($0 + 1)...($0 + 3)] == ["e", "r", "g"] }) else { return tokens }
        for word in yes.union(no) {
            guard let offset = word.range(of: "verg").map({ word.distance(from: word.startIndex, to: $0.lowerBound) }), v >= offset, v - offset + word.count <= tokens.count, tokens[(v - offset)..<(v - offset + word.count)].joined().lowercased() == word else { continue }
            let end = v - offset + word.count
            guard end == tokens.count || !ExpressionParser.isLetter(tokens[end]) else { continue }
            return Array(tokens[..<(v - offset)]) + ["\"" + word] + Array(tokens[end...])
        }
        return tokens
    }
}
