import Foundation

/// Names of equations and notes about what is done with them: `(1)`, `II`, `R_{2}`, and `(1)+2\cdot(2)` in front of the result.
enum Labels {
    /// Where a name or a note at the start ends, and how many equations it names.
    private static func scan(_ tokens: ArraySlice<String>) -> (end: Int, names: Int, isOperation: Bool) {
        var i = tokens.startIndex, end = i, names = 0, isOperation = false
        if tokens.starts(with: ["i", "n"]) { i += 2 }
        while i < tokens.endIndex {
            if let length = name(tokens[i...]) {
                i += length
                names += 1
                end = i
            } else if let last = number(tokens[i...]) {
                i = last
                isOperation = true
                // (1)\cdot 3
                if names > 0, ["/", "\\cdot", "\\times"].contains(tokens[i - 2]) { end = i }
            } else if ["+", "-", "\\cdot", "\\times", "/", "\\cap", "\\parallel", "\\perp"].contains(tokens[i]) {
                isOperation = true
                i += 1
            } else if tokens[i].first == "\"", linking.contains(String(tokens[i].dropFirst())) {
                isOperation = true
                i += 1
            } else { break }
        }
        return (end, names, isOperation && names > 0)
    }

    /// Words in front of the name of an equation or between two of them
    private static let linking: Set<String> = ["in", "into", "and", "plus", "minus", "times", "from", "add", "subtract", "aus", "und", "mal", "de", "dans", "et"]

    private static func number(_ tokens: ArraySlice<String>) -> Int? {
        guard let first = tokens.first else { return nil }
        if ExpressionParser.isNumber(first) { return tokens.startIndex + 1 }
        guard first == "\\frac", tokens.count > 6, tokens[tokens.startIndex + 1] == "{", tokens[tokens.startIndex + 3] == "}", tokens[tokens.startIndex + 4] == "{", tokens[tokens.startIndex + 6] == "}",
              ExpressionParser.isNumber(tokens[tokens.startIndex + 2]), ExpressionParser.isNumber(tokens[tokens.startIndex + 5]) else { return nil }
        return tokens.startIndex + 7
    }

    /// The length of one name: `(1)`, `(II)`, `III`, `R_{1}`, `Eq. 2`
    private static func name(_ tokens: ArraySlice<String>) -> Int? {
        let start = tokens.startIndex
        guard let first = tokens.first else { return nil }
        func primes(_ at: Int) -> Int {
            var i = at
            while i < tokens.endIndex, tokens[i] == "\\prime" { i += 1 }
            if tokens[i...].starts(with: ["^", "{", "\\prime", "}"]) { i += 4 }
            return i - start
        }
        if first == "(" {
            guard let end = tokens.prefix(6).firstIndex(of: ")"), end > start + 1 else { return nil }
            let inner = tokens[(start + 1)..<end]
            guard inner.count == 1 && ExpressionParser.isNumber(inner.first!) && inner.first!.utf8.count < 3 || roman(inner) == inner.count || inner.count == 1 && ["\\cdot", "a", "b", "c"].contains(inner.first!) else { return nil }
            return primes(end + 1)
        }
        if let count = roman(tokens) { return primes(start + count) }
        // \text{Eq. 1}
        if ["\"eq", "\"eqn", "\"equation", "\"line", "\"row", "\"gl", "\"gleichung", "\"zeile"].contains(first) { return name(["E", "q"] + tokens.dropFirst()).map { $0 - 1 } }
        // Eq. 1, eqn (2)
        for word in [["e", "q", "n"], ["E", "q", "n"], ["e", "q"], ["E", "q"], ["G", "l"]] where tokens.starts(with: word) {
            let rest = tokens[(start + word.count)...]
            if let next = rest.first, ExpressionParser.isNumber(next), next.utf8.count < 3 { return word.count + 1 }
            return name(rest).map { $0 + word.count }
        }
        if ["R", "r", "G", "E", "L", "Z", "e"].contains(first), let end = index(tokens[(start + 1)...]) { return primes(end) }
        return nil
    }

    /// The end of an index with a number, `_1` or `_{12}`
    private static func index(_ tokens: ArraySlice<String>) -> Int? {
        let start = tokens.startIndex
        guard tokens.first == "_", tokens.count > 1 else { return nil }
        if ExpressionParser.isNumber(tokens[start + 1]) { return start + 2 }
        guard tokens.count > 3, tokens[start + 1] == "{", ExpressionParser.isNumber(tokens[start + 2]), tokens[start + 3] == "}" else { return nil }
        return start + 4
    }

    private static let romans = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]

    private static func roman(_ tokens: ArraySlice<String>) -> Int? {
        // \text{II}
        if let first = tokens.first, ["\"i", "\"ii", "\"iii", "\"iv", "\"vi"].contains(first) { return 1 }
        let run = tokens.prefix { $0 == "I" || $0 == "V" || $0 == "X" }
        return romans.contains(run.joined()) ? run.count : nil
    }

    private static func hasRelation(_ tokens: ArraySlice<String>) -> Bool { tokens.contains { Relation(rawValue: $0) != nil } }

    /// Whether this is nothing but a note, such as `(1)+(2)` or `II-3\cdot I`. `2(3)` is only one below an equation.
    static func isNote(_ tokens: [String], hasEquation: Bool) -> Bool {
        let found = scan(tokens[...])
        guard found.names > 0, found.end == tokens.count else { return false }
        // (2)(3), 5+2(3) and 7+4\cdot(4)-(2) are calculations.
        if tokens.split(whereSeparator: { $0 == "+" || $0 == "-" }).contains(where: { $0.count == 1 && ExpressionParser.isNumber($0.first!) }) { return false }
        let numbers = tokens.indices.filter { tokens[$0] == "(" }.map { tokens[$0 + 1] }
        if !numbers.isEmpty, Set(numbers).count < numbers.count || !numbers.allSatisfy({ (Int($0) ?? 1) < 5 }) || zip(tokens, tokens.dropFirst()).contains(where: { $0 == ")" && $1 == "(" }) { return false }
        return found.names > 1 || tokens.first != "(" && (hasEquation || numbers.isEmpty)
    }

    /// `(1)` in front of `\Rightarrow y = 7-2x`
    static func isName(_ tokens: [String]) -> Bool { name(tokens[...]) == tokens.count && !tokens.isEmpty }

    /// `R_{2} \rightarrow R_{2}-3R_{1}`, a line about rows rather than a formula.
    static func isRowOperation(_ tokens: [String]) -> Bool {
        let parts = tokens.split(whereSeparator: { ["\\rightarrow", "\\leftrightarrow", "=", ",", "\\Rightarrow", "\\Leftrightarrow"].contains($0) }).map(Array.init)
        guard tokens.contains(where: { ["R", "r", "Z", "L"].contains($0) }) || roman(tokens[...]) != nil, parts.count > 1 else { return false }
        return parts.allSatisfy { scan($0[...]).end == $0.count && scan($0[...]).names > 0 }
    }

    /// Whether the `II` at the start is a name without a colon, as in `II\ x-y = 1` and `I\ 2x+y = 7`. `I\ x+y = 5` may have the current I.
    private static func isRowName(_ tokens: [String], _ count: Int) -> Bool {
        guard count < tokens.count else { return false }
        return ExpressionParser.isNumber(tokens[count]) && tokens[count].first != "." || count > 1 && ExpressionParser.isLetter(tokens[count])
    }

    /// Without notes that a wide space sets apart: `7x = 21 \quad (1)+(2)`.
    static func trimmed(_ tokens: [String]) -> [String] {
        var tokens = tokens
        // \text{II: }
        if tokens.count > 1, tokens[0].first == "\"", roman(tokens[...]) == 1, tokens[1] != ":", scan(tokens[...]).end == 1, hasRelation(tokens[...]) { tokens.removeFirst() }
        // (II)\ x-y = 1 and I\ 2x+y = 7: nobody writes a factor like this.
        if hasRelation(tokens[...]) {
            if tokens[0] == "(", let end = tokens.prefix(6).firstIndex(of: ")"), end > 1, roman(tokens[1..<end]) == end - 1, end + 1 < tokens.count, ExpressionParser.isName(tokens[end + 1]) || ExpressionParser.isNumber(tokens[end + 1]) || tokens[end + 1] == "-" { tokens.removeSubrange(...end) }
            else if let count = roman(tokens[...]), isRowName(tokens, count) { tokens.removeFirst(count) }
        }
        // I. 2x = 6 is not one times 0.2x.
        if let count = roman(tokens[...]), count < tokens.count, tokens[count].first == ".", tokens[count].utf8.count > 1 { tokens.replaceSubrange(count...count, with: [")", String(tokens[count].dropFirst())]) }
        guard tokens.contains("\\quad") else { return tokens }
        if let at = tokens.firstIndex(of: "\\quad"), at > 0, scan(tokens[..<at]) == (at, scan(tokens[..<at]).names, scan(tokens[..<at]).isOperation), hasRelation(tokens[at...]) { tokens.removeSubrange(...at) }
        var result: [String] = [], i = 0
        while i < tokens.count {
            if tokens[i] == "\\quad", hasRelation(result[...]) {
                let rest = tokens[(i + 1)...], end = rest.firstIndex { $0 == "\\quad" || $0 == "\\\\" || $0.hasPrefix("\\end{") } ?? tokens.count
                if end > i + 1, isNaming(tokens[(i + 1)..<end]) {
                    i = end
                    continue
                }
            }
            result.append(tokens[i])
            i += 1
        }
        return result
    }

    /// `(1)+(2)`, or `(3) = 2\cdot(2)`
    private static func isNaming(_ tokens: ArraySlice<String>) -> Bool {
        let parts = tokens.split(separator: "=", omittingEmptySubsequences: false)
        return parts.count < 3 && parts.allSatisfy { part in !part.isEmpty && scan(part).end == part.endIndex && scan(part).names > 0 } && (parts.count == 1 || scan(parts[0]).names == 1 && !scan(parts[0]).isOperation)
    }

    /// The length of a name or note with a colon in front of an equation, such as `(1)+(2):`, `II:` or `E:`.
    /// - Parameter count: How many equations have numbers. For them the colon may be missing, as in `(1)-(2)\ 3y = 7`.
    static func prefix(_ tokens: [String], count: Int) -> (length: Int, isOperation: Bool)? {
        guard tokens.count > 3 else { return nil }
        let found = scan(tokens[...])
        if found.names > 1, found.isOperation, found.end + 2 < tokens.count, hasRelation(tokens[(found.end + 1)...]), !["(", "^", "/", "\\cdot", "\\times"].contains(tokens[found.end]), Relation(rawValue: tokens[found.end]) == nil {
            let numbers = tokens[..<found.end].indices.filter { tokens[$0] == "(" }.compactMap { Int(small: tokens[$0 + 1]) }
            // (I)+(II)\ 3x = 6
            if numbers.isEmpty ? roman(tokens.first == "(" ? tokens.dropFirst() : tokens[...]) != nil : numbers.allSatisfy({ $0 <= count }) && Set(numbers).count == numbers.count { return (found.end, true) }
        }
        if found.names > 0, found.end < tokens.count, tokens[found.end] == ":", hasRelation(tokens[found.end...]) || tokens.count > found.end + 1 && !tokens[(found.end + 1)...].contains(":") && found.isOperation {
            return (found.end + 1, found.isOperation)
        }
        if tokens.count > 6, ["\\cap", "\\parallel", "\\perp"].contains(tokens[1]), tokens[3] == ":", ExpressionParser.isLetter(tokens[0]), ExpressionParser.isLetter(tokens[2]), hasRelation(tokens[4...]) { return (4, true) }
        // A plane, line or circle: g: y = 2x+1. The ratio a:b = 2:3 is none.
        guard let end = letter(tokens) else { return nil }
        let rest = tokens[end...]
        guard let relation = rest.firstIndex(where: { Relation(rawValue: $0) != nil }), !rest.contains(":"), rest[..<relation].contains(where: { ["x", "y", "z", "\\vec{x}", "\\mathbf{x}", "\\vec{r}"].contains($0) }) else { return nil }
        return (end, false)
    }

    /// Behind the colon of `g:`, `g_{1}:` or `S_{x}:`
    private static func letter(_ tokens: [String]) -> Int? {
        guard ExpressionParser.isLetter(tokens[0]), !["x", "y", "z"].contains(tokens[0]), let at = tokens.prefix(8).firstIndex(of: ":") else { return nil }
        if at == 1 || index(tokens[1...]) == at { return at + 1 }
        let inside = tokens[1..<at].filter { $0 != "{" && $0 != "}" }, ends = tokens[0].first!.isUppercase ? tokens[..<at] : inside.first == "_" ? inside.dropFirst() : []
        // AB: y = 2x+1 and g_{AB}: y = 2x+1
        if ends.count == 2, Set(ends).count == 2, ends.allSatisfy({ $0.utf8.count == 1 && $0.first!.isUppercase }) { return at + 1 }
        return inside.count == 2 && inside[0] == "_" && ["x", "y", "z"].contains(inside[1]) ? at + 1 : nil
    }

    /// What an equation is called on the page: `i` in `I:\ x+y = 5` and in `I':\ y = 5-x`, `g` in `g:\ y = 2x+1`, `E1` in `E_{1}:\ x+z = 3`, `2` in `x-y = 1 \quad (2)`. `I+II:` only says where it comes from.
    static func equation(_ tokens: [String]) -> String? {
        guard let relation = tokens.firstIndex(where: { Relation(rawValue: $0) != nil }), relation > 0 else { return nil }
        func bare(_ part: ArraySlice<String>) -> String { part.filter { !["(", ")", "{", "}", "_", "^", "\\prime", "\\quad", "E", "q"].contains($0) || part.count == 1 }.joined().filter { $0 != "\"" }.lowercased() }
        let front = scan(tokens[...])
        // The minus in (1)\ -x-3y = 2 belongs to the equation.
        if front.names == 1, !scan(tokens[..<front.end]).isOperation, front.end < relation,
           [":", "\\quad"].contains(tokens[front.end]) || tokens[0] == "(" || tokens[0].first == "\"" || roman(tokens[...]) == front.end && isRowName(tokens, front.end) { return (tokens.starts(with: ["E", "_"]) ? "E" : "") + bare(tokens[..<front.end]) }
        if let end = letter(tokens), end <= relation { return tokens[..<(end - 1)].filter { !["{", "}", "_"].contains($0) }.joined() }
        guard tokens.last == ")", let start = tokens.lastIndex(of: "("), start > relation + 1, ExpressionParser.isNumber(tokens[start - 1]) || ["\\quad", ","].contains(tokens[start - 1]) else { return nil }
        let end = scan(tokens[start...])
        return end.end == tokens.count && end.names == 1 && !end.isOperation ? bare(tokens[start...]) : nil
    }

    /// The number of an equation in brackets behind it, `(2)` or `(II)`. A single `I` may also be a letter.
    static func number(atEnd tokens: [String]) -> (start: Int, number: Int?, isPlain: Bool)? {
        guard tokens.last == ")", let start = tokens.lastIndex(of: "("), start > 2, tokens.contains(where: { Relation(rawValue: $0) != nil }) else { return nil }
        let inner = tokens[(start + 1)...].dropLast()
        if inner.count == 1, ExpressionParser.isNumber(inner.first!) || inner.first == "\\ldots" { return (start, Int(small: inner.first!), true) }
        guard roman(inner) == inner.count, !inner.isEmpty else { return nil }
        let name = inner.count > 1 ? inner.joined() : inner.first!.filter { $0 != "\"" }.uppercased()
        return (start, romans.firstIndex(of: name).map { $0 + 1 }, name.count > 1 || ExpressionParser.isNumber(tokens[start - 1]))
    }

    /// Where a note at the end starts: `7x = 21 (1)+(2)`. Without numbers of equations, `2(5)+2(3)` is a calculation.
    static func suffix(_ tokens: [String], hasNumbers: Bool) -> Int? {
        guard tokens.last == ")", let relation = tokens.lastIndex(where: { Relation(rawValue: $0) != nil }) else { return nil }
        for i in tokens.indices where i > relation + 1 && tokens[i] == "(" {
            let found = scan(tokens[i...])
            if !hasNumbers, tokens[i + 1] != "1", ExpressionParser.isNumber(tokens[i + 1]), ExpressionParser.isNumber(tokens[i - 1]) { return nil }
            if found.end == tokens.count, found.names > 1 { return i }
            // 5y = 15 (I-3\cdot II)
            let inner = tokens[(i + 1)...].dropLast()
            if inner.contains(where: { $0 == "I" || $0 == "\"i" }) && scan(inner).end == inner.endIndex && scan(inner).names > 1 { return i }
        }
        return nil
    }
}
