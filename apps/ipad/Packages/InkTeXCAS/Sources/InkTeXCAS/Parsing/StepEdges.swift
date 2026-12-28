import Foundation

/// What stands around the claim of a step: words, labels, and the note of the operation that comes next.
extension LineParser {
    // MARK: In front

    /// - Returns: Whether a case was named, as in `\text{Case 1: }x > 0`.
    mutating func takeFront(_ tokens: inout [String], _ step: inout Step) throws -> Bool {
        var isIntroduced = false, isNamedCase = false
        while let first = tokens.first {
            if let label = Labels.prefix(tokens, count: context.number) {
                tokens.removeFirst(label.length)
                if label.isOperation { step.isDerived = true }
            } else if first.first == "\"" {
                let text = String(first.dropFirst())
                if Remarks.refuses(text) { return isNamedCase }
                if Words.exercises.contains(text), tokens.count < 2 || Relation(rawValue: tokens[1]) == nil {
                    tokens.removeFirst()
                    step.isLabelled = true
                    // \text{Question} 2:
                    if let next = tokens.first, ExpressionParser.isNumber(next), tokens.count == 1 || tokens[1] == ":" { tokens.removeFirst(min(2, tokens.count)) }
                    continue
                }
                if Words.cases.contains(text) || Words.isCaseName(text) { step.isCase = true }
                if let task = Words.calculus(text) { step.asked = task }
                let role = Remarks.countsRoots(text) ? .remark : Words.role(text)
                if role != .operation, Words.starts.contains(text) { step.isGiven = true }
                else if Words.domains.contains(text) { step.isDomain = true }
                else if Words.labels.contains(text) || Words.isCaseName(text) {}
                else if Words.fillers.contains(text) || Words.or.contains(text) || Words.and.contains(text) || Words.conclusions.contains(text) { step.isDerived = true }
                else {
                    guard tokens.count > 1, Words.verdict(text) == nil else { return isNamedCase }
                    if Relation(rawValue: tokens[1]) != nil {
                        // `\text{Area} = 5\cdot 3`
                        tokens[0] = "\\text{\(text)}"
                        return isNamedCase
                    }
                    step.isTried = step.isTried || Words.isTrial(text)
                    let isSentence = text.contains(" ") || tokens[1] == ":" || step.isTried
                    switch role {
                    case .task: step.isGiven = true
                    case .remark: step.isDerived = true
                    case .operation: step.isNoted = true
                    case .quantity: (step.isNoted, step.isNamed) = (true, true)
                    case .function, .unknown:
                        // `\text{Var}(X)`
                        guard isSentence else { throw ParseFailure.unsupported }
                        (step.isNoted, step.isNamed) = (true, role == .unknown)
                    // `\text{Rest: }1-\frac{2}{5}` is a heading.
                    case .change where ["rest", "remainder"].contains(text): step.isNoted = true
                    case .change: throw ParseFailure.unsupported
                    }
                }
                tokens.removeFirst()
                isIntroduced = true
                if Words.isCaseName(text) {
                    isNamedCase = true
                    tokens.removeFirst(Self.caseLength(tokens))
                    tokens = Self.unwrapped(tokens)
                }
                // `\text{Expand by }4: \frac{2}{3}`
                if tokens.count > 2, tokens[1] == ":", ExpressionParser.isNumber(tokens[0]), let last = text.split(separator: " ").last, Words.beforeNumbers.contains(String(last)) { tokens.removeFirst(2) }
                if role == .operation || role == .remark, let count = Self.operand(tokens) { tokens.removeFirst(count) }
                // `\text{subtract }3` on its own
                if Words.isArithmetic(text), !tokens.isEmpty, tokens.allSatisfy({ ExpressionParser.isNumber($0) || ExpressionParser.isName($0) || $0.first == "\"" }) { tokens = [] }
            } else if isIntroduced, let count = Self.targets(tokens) ?? Self.wanted(tokens) {
                tokens.removeFirst(count)
            } else if let (name, length) = Self.testedName(tokens, isIntroduced: isIntroduced) {
                step.tested = name
                tokens.removeFirst(length)
            } else if let length = Self.labelLength(tokens) {
                tokens.removeFirst(length)
                step.isLabelled = true
            } else if let (length, isDomain) = Self.setLabel(tokens) {
                step.isDomain = isDomain
                tokens.removeFirst(length)
            } else if [":", ",", ";", "\\cdot"].contains(first) {
                tokens.removeFirst()
            } else {
                break
            }
        }
        return isNamedCase
    }

    /// `x \geq 1` for `(x \geq 1)`, and `x \geq 1: x-1 = 3` for `(x \geq 1): x-1 = 3`
    private static func unwrapped(_ tokens: [String]) -> [String] {
        guard tokens.first == "(", let end = tokens.firstIndex(of: ")"), end + 1 == tokens.count || tokens[end + 1] == ":", !tokens[1..<end].contains("("), tokens[1..<end].contains(where: { Relation(rawValue: $0) != nil }) else { return tokens }
        return Array(tokens[1..<end] + tokens[(end + 1)...])
    }

    /// `x:` in `\text{Solve for }x: 3x = 12`
    private static func targets(_ tokens: [String]) -> Int? {
        var i = 0
        while i < tokens.count, ExpressionParser.isName(tokens[i]) {
            i += 1
            guard i + 1 < tokens.count, tokens[i] == "," || tokens[i] == "\"and", ExpressionParser.isName(tokens[i + 1]) else { break }
            i += 1
        }
        guard i > 0, i < tokens.count, [":", ",", "\"auf"].contains(tokens[i]), tokens[i...].contains(where: { Relation(rawValue: $0) != nil }) else { return nil }
        return i + 1
    }

    /// `x \text{ if}` in `\text{Find }x\text{ if }2x+1 = 7`. `\text{Find }x\text{ if }y = 3` puts in a value for something above.
    private static func wanted(_ tokens: [String]) -> Int? {
        guard let end = tokens.firstIndex(where: { $0.first == "\"" }), (1...3).contains(end), end + 3 < tokens.count, Words.besideTargets.contains(String(tokens[end].dropFirst())), tokens[..<end].allSatisfy({ ExpressionParser.isName($0) || $0 == "," }) else { return nil }
        let rest = tokens[(end + 1)...]
        guard let relation = rest.firstIndex(where: { Relation(rawValue: $0) != nil }), relation > end + 2 || tokens[..<end].contains(rest.first!) || rest[relation...].contains(where: ExpressionParser.isName) else { return nil }
        return end + 1
    }

    /// `3 \text{ from both sides:}` in `\text{Subtract }3\text{ from both sides: }2x = 8`, and `2:` in `\text{Divide by }2: x = 4`
    private static func operand(_ tokens: [String]) -> Int? {
        guard let relation = tokens.firstIndex(where: { Relation(rawValue: $0) != nil }), let end = tokens[..<relation].firstIndex(where: { $0 == ":" || $0.first == "\"" }), (1...6).contains(end) else { return nil }
        if tokens[end] == ":" { return tokens[(end + 1)..<relation].contains(where: ExpressionParser.isName) ? end + 1 : nil }
        return Words.role(String(tokens[end].dropFirst())) == .remark ? end + 1 : nil
    }

    /// `x_{1}:` in front of `\sqrt{4} = 2`. In `x_{1}:2 = 3` it is divided.
    private static func testedName(_ tokens: [String], isIntroduced: Bool) -> (String, Int)? {
        guard tokens.count > 5, ExpressionParser.isLetter(tokens[0]), tokens[1] == "_", let end = tokens.prefix(6).firstIndex(of: ":") else { return nil }
        let index = tokens[2..<end].filter { $0 != "{" && $0 != "}" }, rest = tokens[(end + 1)...]
        guard index.count == 1, Int(index[0]) != nil, let relation = rest.firstIndex(where: { Relation(rawValue: $0) != nil }), !rest.contains(where: { ExpressionParser.isName($0) || $0 == ":" }) else { return nil }
        return isIntroduced || relation > end + 2 || tokens[relation] != "=" ? ("\(tokens[0])_{\(index[0])}", end + 1) : nil
    }

    /// `a)`, `1)`, `ii)`: a bracket that was never opened.
    static func labelLength(_ tokens: [String]) -> Int? {
        guard tokens.count > 1, let end = tokens.prefix(4).firstIndex(of: ")"), end > 0, tokens.prefix(end).allSatisfy({ ExpressionParser.isLetter($0) || ExpressionParser.isNumber($0) }) else { return nil }
        return end + 1
    }

    // MARK: Behind

    mutating func takeBack(_ tokens: inout [String], _ step: inout Step) throws {
        step.hasOperation = cutNote(&tokens, &step.factor)
        while let last = tokens.last, tokens.count > 1 {
            if last.first == "\"" {
                let text = String(last.dropFirst())
                if Relation(rawValue: tokens[tokens.count - 2]) != nil || Remarks.refuses(text) { return }
                if Words.factors.contains(text), !tokens.contains(where: { Relation(rawValue: $0) != nil }) {
                    step.isTried = true
                    tokens.replaceSubrange((tokens.count - 1)..., with: ["=", "0"])
                    return
                }
                if !Words.fillers.contains(text), !Words.units.contains(text), !Words.conclusions.contains(text) {
                    if Words.or.contains(text) || Words.and.contains(text) || Words.verdict(text) != nil { return }
                    switch Remarks.isAside(text) || step.count != nil && RootCount(text) != nil ? .remark : Words.role(text) {
                    case .remark, .operation: break
                    case .change, .function, .task: throw ParseFailure.unsupported
                    case .unknown where Self.isUnit(text, behind: tokens[tokens.count - 2]): throw ParseFailure.unsupported
                    case .quantity, .unknown: step.isNoted = true
                    }
                }
                tokens.removeLast()
            } else if last == "=" {
                // `2(x+3) - x =` goes on in the next line. `x =` is not finished yet.
                guard !Self.isLoneName(tokens.dropLast()) else { return }
                tokens.removeLast()
                step.isOpen = true
            } else if last == ":" {
                // `x > 0:` opens a case.
                step.isCase = true
                tokens.removeLast()
            } else if last == "," || last == ";" || last == "\\square" || last == "\\ldots" && (tokens[tokens.count - 2] == ")" || Self.isListOfNumbers(tokens.dropLast())) {
                tokens.removeLast()
            } else if ExpressionParser.isName(last), let at = tokens.lastIndex(where: { $0.first == "\"" }), at > 0, Words.namesFollow.contains(String(tokens[at].dropFirst())), tokens[(at + 1)...].allSatisfy({ ExpressionParser.isName($0) || $0 == "," }) {
                // `\text{ for }x`
                tokens.removeSubrange(at...)
            } else if let at = tokens.lastIndex(where: { $0.first == "\"" }), let relation = tokens.firstIndex(where: { Relation(rawValue: $0) != nil }), at > relation + 1, [.operation, .remark].contains(Words.role(String(tokens[at].dropFirst()))), !Remarks.refuses(tokens, at: at),
                      !tokens[at...].contains(where: { Relation(rawValue: $0) != nil || $0 == "," }) {
                // `\text{divide by }3`
                tokens.removeSubrange(at...)
            } else {
                return
            }
        }
    }

    /// `4, 7, 10,` in front of dots
    private static func isListOfNumbers(_ tokens: ArraySlice<String>) -> Bool {
        guard tokens.last == "," || tokens.last == ";", tokens.filter({ $0 == "," || $0 == ";" }).count > 2 else { return false }
        return tokens.allSatisfy { !ExpressionParser.isName($0) && Relation(rawValue: $0) == nil && !["(", "[", "\\{", "|"].contains($0) }
    }

    /// `5\text{ kHz}`: a unit with a size of its own. What the number means is not clear without it.
    private static func isUnit(_ word: String, behind token: String) -> Bool {
        (ExpressionParser.isNumber(token) || token == "}") && !word.contains(" ") && (word.count < 4 || Words.units.contains(String(word.dropFirst())))
    }

    /// `x`, `x_{1}`, `f(x)`, `y^{\prime}`
    private static func isLoneName(_ tokens: ArraySlice<String>) -> Bool {
        guard let first = tokens.first, ExpressionParser.isName(first) else { return false }
        return tokens.count == 1 || tokens.count < 9 && ["_", "(", "^", "\\prime"].contains(tokens[tokens.startIndex + 1]) && !tokens.contains { ["+", "-", "\\cdot", "/", ":", "="].contains($0) }
    }

    // MARK: The next operation

    private static let operators: Set<String> = ["+", "-", "\\cdot", "\\times", "\\div", ":", "/"]

    /// Takes off the note of what is done to both sides next: `2x+3 = 11 \quad |-3`, `2x = 8 \quad (:2)`, `x-3 = 4 \leftarrow +3`.
    private mutating func cutNote(_ tokens: inout [String], _ factor: inout Rational?) -> Bool {
        guard tokens.count > 4, let relation = tokens.firstIndex(where: { Relation(rawValue: $0) != nil }) else { return false }
        Self.joinBars(&tokens, behind: relation)
        var depth = 0, bars: [Int] = [], pairs: [Int] = [], groups: [Int] = [], start: Int?, end = tokens.count
        for (i, token) in tokens.enumerated() {
            if ExpressionParser.opening.contains(token) { depth += 1; if depth == 1 { groups.append(i) } }
            if ExpressionParser.closing.contains(token) { depth -= 1 }
            guard depth == 0 else { continue }
            if token == "|" { bars.append(i) } else if token == "\\|" || token == "\\parallel" { pairs.append(i) }
            guard i > relation, start == nil else { continue }
            if token == "\\leftarrow" { start = i }
            if token == "/", i + 1 < tokens.count, Self.operators.contains(tokens[i + 1]), tokens[i + 1] != "-" || Self.takesAway(tokens, (i + 1)..<tokens.count) || choose(.noteAtEnd) { start = i }
            if token == "\\quad", !choose(.gapIsNothing) { start = i }
        }
        for all in [bars, pairs] where all.count % 2 == 1 && start == nil {
            let at = all.last!
            // | \cdot x, x \neq 0
            if at > relation, let comma = tokens[at...].firstIndex(of: ","), comma > at + 1, tokens[comma...].contains(where: { Relation(rawValue: $0) != nil }) { end = comma }
            if at > relation, Self.isOperation(tokens[(at + 1)..<end], behind: tokens[..<at]) { start = at } else { end = tokens.count }
        }
        // y' = 6x-1 = 6x-1+1 goes on, nothing is done to both sides.
        let isChain = tokens.reduce(0) { $0 + ($1 == "=" ? 1 : 0) } > 1 && !tokens.contains(",")
        // 7|-x|-3 may be two notes or an absolute value. It is a note if there is an x to take away.
        for all in [bars, pairs] where start == nil && all.count > 1 && all.count % 2 == 0 {
            if let i = all.firstIndex(where: { $0 > relation }), case let at = all[i], at > relation + 1, i + 1 < all.count, !Self.operators.contains(tokens[at - 1]), Self.operators.contains(tokens[at + 1]), Self.takesAway(tokens, (at + 1)..<all[i + 1]) || choose(.noteAtEnd) { start = at }
        }
        if start == nil, let open = groups.last, open > relation + 1, tokens[open] == "(" || tokens[open] == "[", tokens.last == ")" || tokens.last == "]", open + 2 < tokens.count, Self.operators.contains(tokens[open + 1]), !["\\vee", ",", ";"].contains(tokens[open - 1]), tokens[open - 1].first != "\"" {
            // 11(-3) may also be a product.
            if !["+", "-"].contains(tokens[open + 1]) || tokens[..<relation].contains(where: ExpressionParser.isName) && !isChain && choose(.noteAtEnd) { start = open }
        }
        // Nothing is left to do for x = 15:3, and 5+3 = 8\cdot 2 is no equation.
        if start == nil, !isChain, relation > 1, tokens[..<relation].contains(where: ExpressionParser.isName), let at = Self.lastOperator(tokens) ?? Self.lastSign(tokens, relation), at > relation + 1, choose(.noteAtEnd) { start = at }
        let hasNote = start.map { $0 > relation + 1 } ?? false
        if hasNote {
            factor = Self.factor(tokens[start!..<max(start!, end)])
            tokens.removeSubrange(start!..<max(start!, end))
        }
        tokens.removeAll { $0 == "\\quad" }
        return hasNote
    }

    /// 2 for `|\cdot 2`, -3 for `|\cdot(-3)`, and \frac{1}{2} for `|:2`
    private static func factor(_ note: ArraySlice<String>) -> Rational? {
        let all = note.filter { !["|", "\\|", "\\parallel", "\\leftarrow", "\\quad", "(", ")", "[", "]"].contains($0) }
        guard let sign = all.first, all.count == 2 || all.count == 3 && all[1] == "-", let number = Rational(decimal: all.last!), !number.isZero else { return nil }
        let value = all.count == 3 ? -number : number
        return ["\\cdot", "\\times", "*"].contains(sign) ? value : [":", "/", "\\div"].contains(sign) ? Rational.one.divided(by: value) : nil
    }

    /// `7 ||-x ||-2` with one token for each double bar, unless it is `||-3||`.
    private static func joinBars(_ tokens: inout [String], behind relation: Int) {
        let bars = tokens.indices.filter { tokens[$0] == "|" }
        guard bars.count > 1, bars.count % 2 == 0, bars[0] > relation + 1, stride(from: 0, to: bars.count, by: 2).allSatisfy({ bars[$0 + 1] == bars[$0] + 1 && bars[$0] + 2 < tokens.count && operators.contains(tokens[bars[$0] + 2]) }) else { return }
        for i in stride(from: bars.count - 2, through: 0, by: -2) { tokens.replaceSubrange(bars[i]...(bars[i] + 1), with: ["\\|"]) }
    }

    /// Whether a bar says "divides", as in `3 \mid 12`, and is not the one of `3x = 15 \mid :3`.
    static func hasDivides(_ latex: String) -> Bool {
        guard latex.replacingOccurrences(of: "\\middle", with: "").contains("\\mid"), !latex.contains("\\{") else { return false }
        // P(1 \mid 2) is a point.
        guard let tokens = Lexer.tokens(latex).map(Points.normal) else { return true }
        let relation = tokens.firstIndex(where: { Relation(rawValue: $0) != nil }) ?? tokens.count
        return tokens.indices.contains { tokens[$0] == "|" && ($0 < relation || $0 + 1 == tokens.count || !(operators.contains(tokens[$0 + 1]) || ["(", "\\sqrt"].contains(tokens[$0 + 1]))) }
    }

    private static func isOperation(_ tokens: ArraySlice<String>, behind equation: ArraySlice<String>) -> Bool {
        guard let first = tokens.first, !Labels.isNote(Array(tokens), hasEquation: true) else { return true }
        // | T and | TU stand for "Termumformung", | pq for the formula.
        if tokens.count < 4, tokens.allSatisfy({ ExpressionParser.isLetter($0) && !equation.contains($0) }) { return true }
        // \ln x = 2 | e^{x}, and \lg x = 2 | 10^{x}
        if ["e", "10"].contains(first), tokens.dropFirst().first == "^", tokens.count < 8, equation.contains(where: { ["\\ln", "\\log"].contains($0) }) { return true }
        // | e^{( )}, | e^{\square}, | \square^{2}
        if ["e", "\\square"].contains(first), tokens.dropFirst().first == "^" { return tokens.contains("\\square") || !tokens.dropFirst().contains(where: { ExpressionParser.isNumber($0) || ExpressionParser.isName($0) }) }
        guard !tokens.contains(where: { Relation(rawValue: $0) != nil }) else { return false }
        if first == "\\pm", tokens.dropFirst().first == "\\sqrt" { return true }
        return operators.contains(first) || first.first == "\"" || ["(", "[", "\\sqrt", "\\ln", "\\log", "\\exp", "\\sin", "\\cos", "\\tan"].contains(first) || first == "^" && !tokens.contains("_")
    }

    /// The `: 2` or `\cdot 6` at the very end.
    private static func lastOperator(_ tokens: [String]) -> Int? {
        let at = tokens.last == ")" ? tokens.lastIndex(of: "(").map { $0 - 1 } : tokens.count - 2
        guard let at, at > 0, ["\\div", ":", "/", "\\cdot", "\\times"].contains(tokens[at]), tokens[(at + 1)...].allSatisfy({ ExpressionParser.isNumber($0) || ["(", ")", "-"].contains($0) }) else { return nil }
        return at
    }

    /// The `-5` in `3x+5 = 20 -5`, which takes a term away that is there.
    private static func lastSign(_ tokens: [String], _ relation: Int) -> Int? {
        guard let at = tokens.lastIndex(where: { $0 == "+" || $0 == "-" }), at > relation + 1, Relation(rawValue: tokens[at - 1]) == nil else { return nil }
        return takesAway(tokens, at..<tokens.count) ? at : nil
    }

    /// Whether a term with its sign, such as `-5`, takes something away that stands in front of it.
    private static func takesAway(_ tokens: [String], _ range: Range<Int>) -> Bool {
        let at = range.lowerBound, term = tokens[(at + 1)..<range.upperBound]
        guard ["+", "-"].contains(tokens[at]), !term.isEmpty, term.allSatisfy({ ExpressionParser.isNumber($0) || ExpressionParser.isName($0) || ["\\frac", "{", "}", "^"].contains($0) }) else { return false }
        /// Whether the term is there with this sign.
        func has(_ sign: String) -> Bool {
            tokens[..<at].indices.contains { i in
                guard i + term.count <= at, tokens[i..<at].starts(with: term) else { return false }
                let before = i > 0 ? tokens[i - 1] : "=", after = tokens[i + term.count]
                return (before == sign || sign == "+" && Relation(rawValue: before) != nil) && (after == "+" || after == "-" || Relation(rawValue: after) != nil)
            }
        }
        // In 3x+5-5 = 20-5 it is done on both sides already.
        return has(tokens[at] == "+" ? "-" : "+") && !has(tokens[at])
    }

    // MARK: Remainders

    /// `17 : 5 = 3 R 2` as `3 + \frac{2}{5}`, and `(x^{2}+3x+5):(x+1) = x+2 R 3` as `x+2+\frac{3}{x+1}`.
    static func withRemainder(_ tokens: [String], dividing: [String]) throws -> [String]? {
        guard tokens.count > 2, let at = tokens.lastIndex(where: { ["R", "r", "\"r", "\"remainder", "\"rest", "\"rem", "\"reste", "\"resto"].contains($0) }), at > 0, at + 1 < tokens.count else { return nil }
        let parts = split(dividing, at: [":", "\\div", "/"])
        // \frac{x^{2}+3x+5}{x+1} ends with the divisor as well.
        let isWord = tokens[at].hasPrefix("\"") || dividing.contains(":") || dividing.contains("\\div"), isFraction = parts.count == 1 && dividing.first == "\\frac" && dividing.last == "}", ends = isFraction ? ["{", "}"] : ["(", ")"]
        if isWord, let end = parts.last?.tokens, parts.count == 2 || isFraction, end.last == ends[1], let start = end.lastIndex(of: ends[0]), start + 3 < end.count, end.contains(where: ExpressionParser.isLetter), !dividing.contains(tokens[at]) {
            let divisor = Array(end[(start + 1)...].dropLast()), rest = Array(tokens[(at + 1)...])
            var sum = Array(tokens[..<at])
            sum += ["+", "\\frac", "{"] + rest + ["}", "{"]
            return sum + divisor + ["}"]
        }
        guard tokens.count == 3, ExpressionParser.isNumber(tokens[0]), ExpressionParser.isNumber(tokens[2]) else { return nil }
        // \frac{17}{5}
        let below = parts.count == 2 ? Array(parts[1].tokens) : isFraction && dividing.count == 7 ? [dividing[5]] : []
        guard below.count == 1, let divisor = below.first, ExpressionParser.isNumber(divisor) else { throw ParseFailure.unsupported }
        // 17:5 = 2 R 7 is not finished.
        if let rest = Int(tokens[2]), let size = Int(divisor), rest >= size { throw ParseFailure.unsupported }
        return [tokens[0], "+", "\\frac", "{", tokens[2], "}", "{", divisor, "}"]
    }
}
