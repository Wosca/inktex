import Foundation

/// `x < -1 \text{ or } x > 1`, `(-\infty,-1)\cup(1,\infty)`: a part of the number line, as it stands beside words about it.
struct Zone {
    private let parts: [Chain]
    private let letter: String
    /// `x > -1` and `x < 1` hold together, but `x < -1` and `x > 1` are two parts.
    private let isShared: Bool

    /// - Parameter parts: Inequalities as LaTeX. None at all means every number.
    init?(_ parts: [String], _ letter: String, isOr: Bool) {
        let chains = parts.compactMap { part -> Chain? in
            guard let line = try? LineParser.parse(part), line.steps.count == 1, line.steps[0].conditions.isEmpty, let chain = line.steps[0].claim.chain, chain.exprs.count == chain.sides.count, chain.sides.count > 1,
                  chain.relations.allSatisfy({ $0.isInequality || $0 == .unequal }), chain.exprs.reduce(Set(), { $0.union($1.variables) }) == [letter] else { return nil }
            return chain
        }
        guard chains.count == parts.count, parts.count < 5 else { return nil }
        (self.parts, self.letter) = (chains, letter)
        isShared = !isOr && chains.count > 1 && Self.places.contains { x in chains.allSatisfy { Self.holds($0, letter, x) } }
    }

    /// The numbers to try, those that are easy to work with first.
    static let places: [Double] = {
        let whole = (1...10).map(Double.init), halves = (0..<10).map { Double($0) + 0.5 }, tenths = (1..<100).filter { $0 % 5 != 0 }.map { Double($0) / 10 }
        let all = whole + halves + tenths + [20, 50, 100, 200, 500, 1000]
        return [0] + all.flatMap { [$0, -$0] }
    }()

    static func holds(_ chain: Chain, _ letter: String, _ x: Double) -> Bool {
        let values = chain.exprs.map { $0.number([letter: x]) }
        return chain.relations.indices.allSatisfy { i in
            let (a, b) = (values[i], values[i + 1])
            switch chain.relations[i] {
            case .less: return a < b
            case .lessOrEqual: return a <= b
            case .greater: return a > b
            case .greaterOrEqual: return a >= b
            default: return a != b
            }
        }
    }

    func contains(_ x: Double) -> Bool {
        isShared || parts.isEmpty ? parts.allSatisfy { Self.holds($0, letter, x) } : parts.contains { Self.holds($0, letter, x) }
    }

    /// The number of `places` nearest to the end of a zone with one end: 4 for `x > 3.9`
    var nearest: Double? {
        let inside = Self.places.filter(surrounds)
        guard let low = inside.min(), let high = inside.max(), (low == -1000) != (high == 1000) else { return nil }
        return low == -1000 ? high : low
    }

    /// Whether the numbers around it belong to it as well. The ends may be rounded.
    func surrounds(_ x: Double) -> Bool { [x - 0.04, x, x + 0.04].allSatisfy(contains) }
}

/// A line cut into words, arrows and the maths between them.
enum Piece: Equatable {
    case words([String])
    case maths(String)
    case arrow
    /// `\text{and}`, `,` or `\cup` between two parts
    case joint(isOr: Bool)

    private static let spelling = [
        (#"\\(?:left|right|displaystyle|limits)(?![a-zA-Z])"#, ""), (#"\\(?:leqslant|leq|le)(?![a-zA-Z])"#, "\\\\leq "), (#"\\(?:geqslant|geq|ge)(?![a-zA-Z])"#, "\\\\geq "), (#"\\lt(?![a-zA-Z])"#, "<"), (#"\\gt(?![a-zA-Z])"#, ">"),
        (#"\\(?:quad|qquad)(?![a-zA-Z])|\\[;:! ]|~"#, " "), (#"\\,"#, ""), (#"\^\{ ?\\prime ?\}|\^\\prime"#, "'"), (#"\^\{ ?\\prime ?\\prime ?\}"#, "''"), (#"\{,\}"#, "."),
    ]
    private static let cut = #"\\(?:text|mathrm|textrm|textbf|mbox)\{([^{}]*)\}|\\(Rightarrow|Longrightarrow|implies|rightarrow|longrightarrow|to|therefore|leadsto)(?![a-zA-Z])|\\(cup|lor|vee)(?![a-zA-Z])|(\\nearrow|\\searrow)(?![a-zA-Z])|([,;:]|\\(?:land|wedge)(?![a-zA-Z]))"#
    /// `(1,\infty)`, `x \in ]1;3[`
    private static let interval = #"(?:([a-z]) ?\\in ?)?([\(\[\]]) ?([^,;()\[\]<>=|']{1,20}?) ?[,;] ?([^,;()\[\]<>=|']{1,20}?) ?([\)\]\[])"#

    /// - Parameter letter: The letter that the intervals are about.
    static func all(_ latex: String, _ letter: String) -> [Piece]? {
        var text = spelling.reduce(latex) { $0.replacingOccurrences(of: $1.0, with: $1.1, options: .regularExpression) }
        for groups in matches(interval, in: text).reversed() {
            guard groups[1] == nil || groups[1] == letter, let from = groups[3], let to = groups[4] else { return nil }
            let part = (from == "-\\infty" ? "" : from + (groups[2] == "[" ? "\\leq " : "<")) + letter + (["\\infty", "+\\infty"].contains(to) ? "" : (groups[5] == "]" ? "\\leq " : "<") + to)
            text = text.replacingOccurrences(of: groups[0]!, with: part == letter ? letter + "\\in\\mathbb{R}" : part)
        }
        guard let expression = try? NSRegularExpression(pattern: cut) else { return nil }
        var pieces: [Piece] = [], end = text.startIndex
        func add(_ maths: Substring) {
            let maths = maths.trimmingCharacters(in: CharacterSet(charactersIn: " ."))
            if !maths.isEmpty { pieces.append(.maths(maths)) }
        }
        for match in expression.matches(in: text, range: NSRange(text.startIndex..., in: text)) {
            guard let range = Range(match.range, in: text) else { return nil }
            add(text[end..<range.lowerBound])
            end = range.upperBound
            func group(_ i: Int) -> String? { Range(match.range(at: i), in: text).map { String(text[$0]) } }
            if let words = group(1) {
                let all = Words.normal(words.replacingOccurrences(of: "-", with: " ")).split(separator: " ").map(String.init)
                if all.count == 1, Words.or.contains(all[0]) || ["and", "und", "et"].contains(all[0]) { pieces.append(.joint(isOr: Words.or.contains(all[0]))) } else if !all.isEmpty { pieces.append(.words(all)) }
            } else if group(2) != nil { pieces.append(.arrow) } else if group(3) != nil { pieces.append(.joint(isOr: true)) } else if let arrow = group(4) { pieces.append(.words([arrow])) } else if group(5) != ":" { pieces.append(.joint(isOr: false)) }
        }
        add(text[end...])
        return pieces
    }

    static func matches(_ pattern: String, in text: String) -> [[String?]] {
        guard let expression = try? NSRegularExpression(pattern: pattern) else { return [] }
        return expression.matches(in: text, range: NSRange(text.startIndex..., in: text)).map { match in
            (0..<match.numberOfRanges).map { Range(match.range(at: $0), in: text).map { String(text[$0]) } }
        }
    }
}
