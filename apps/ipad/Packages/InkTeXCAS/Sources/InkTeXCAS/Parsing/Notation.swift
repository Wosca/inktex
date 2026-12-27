import Foundation

/// Brings the raw tokens of a line into the form that the parser knows: without the number of the exercise, with every comma either
/// inside a number or between two, and with points gone.
struct Notation {
    let context: NameContext
    let reading: Reading
    /// Choices that came up, whichever way they were made.
    private(set) var seen: Reading = []
    /// The number of an exercise stood in front.
    private(set) var isLabelled = false
    /// A comma stood for the decimal point.
    private(set) var hasDecimalComma = false

    init(context: NameContext, reading: Reading) { (self.context, self.reading) = (context, reading) }

    mutating func plain(_ raw: [String]) -> [String] { numbers(points(closed(marks(allUnlabelled(Events.named(Self.shortened(raw))))))) }

    /// `I.F. = e^{2x}` is about the integrating factor.
    private static func shortened(_ tokens: [String]) -> [String] {
        guard tokens.starts(with: ["I", ".", "F"]), tokens.count > 5, tokens[3] == ".", tokens[4] == "=" else { return tokens }
        return [Words.integratingFactor] + tokens[4...]
    }

    private mutating func choose(_ choice: Reading) -> Bool {
        seen.insert(choice)
        return reading.contains(choice)
    }

    private static func isRelation(_ token: String) -> Bool { Relation(rawValue: token) != nil }
    private static func startsFactor(_ token: String) -> Bool {
        ExpressionParser.isNumber(token) || ExpressionParser.isName(token) || token == "(" || token == "[" || token == "|" || token.first == "\\" && (["\\frac", "\\sqrt", "\\pi", "\\int", "\\lim", "\\sum"].contains(token) || Lexer.functionNames.contains(String(token.dropFirst())))
    }
    private static func endsFactor(_ token: String) -> Bool {
        ExpressionParser.isNumber(token) || ExpressionParser.isName(token) || [")", "]", "}", "\\pi"].contains(token)
    }

    // MARK: Labels

    private static let prefixes = [["Q"], ["E", "x"], ["N", "o"], ["N", "r"], ["A", "u", "f", "g"], ["#"], ["\\#"]]
    private static let closers: Set<String> = [")", ".", ":"]

    /// How many tokens at the start may be the number of an exercise: `4`, `4a`, `b`, `iii`.
    private static func number(_ tokens: ArraySlice<String>) -> Int? {
        guard let first = tokens.first else { return nil }
        let rest = tokens.dropFirst()
        if first.utf8.count < 3, Int(first) != nil { return rest.count > 1 && ("a"..."h").contains(rest.first!) && closers.contains(rest.dropFirst().first!) ? 2 : 1 }
        let roman = tokens.prefix { $0 == "i" || $0 == "v" || $0 == "x" }
        if roman.count > 1 { return Words.romans.contains(roman.joined()) ? roman.count : nil }
        return first.utf8.count == 1 && ("a"..."l").contains(first) ? 1 : nil
    }

    /// Without `2.`, `b.`, `(iii)`, `(a)` or `Q3` in front.
    private mutating func unlabelled(_ tokens: [String]) -> [String] {
        let rest = withoutLabel(tokens)
        guard rest != tokens else { return tokens }
        if tokens[1] != "\\cdot" { isLabelled = true }
        // 2. a) ...
        return unlabelled(rest)
    }

    /// `1.\ 3+4 = 7 \quad 2.\ 5-9 = -4`: behind the first number there may be others on the same line.
    private mutating func allUnlabelled(_ tokens: [String]) -> [String] {
        let rest = unlabelled(tokens)
        guard isLabelled, rest.contains(where: { [",", ";", "\\quad"].contains($0) }) else { return rest }
        var result: [String] = [], part: [String] = [], depth = 0
        for token in rest {
            depth += ExpressionParser.opening.contains(token) ? 1 : ExpressionParser.closing.contains(token) ? -1 : 0
            guard depth <= 0, [",", ";", "\\quad"].contains(token) else { part.append(token); continue }
            result += (result.isEmpty ? part : withoutLabel(part)) + [token]
            (part, depth) = ([], 0)
        }
        return result + withoutLabel(part)
    }

    /// How far a mark such as `[1]`, `\langle 2\rangle`, `1.)`, `1-)`, `\alpha)`, `1^{\circ})`, `1.1 \quad` or `\S 3` goes.
    private static func mark(_ tokens: [String]) -> Int? {
        guard tokens.count > 4 else { return nil }
        func isMark(_ token: String) -> Bool { Int(token).map { $0 > 0 && $0 < 100 } ?? (ExpressionParser.isLetter(token) || ["\\alpha", "\\beta", "\\gamma", "\\delta", "\\epsilon", "\\varepsilon"].contains(token)) }
        if tokens[0] == "[" && tokens[2] == "]" || tokens[0] == "\\langle" && tokens[2] == "\\rangle" { return isMark(tokens[1]) && startsFactor(tokens[3]) ? 3 : nil }
        if tokens[0] == "\\S", Int(tokens[1]) != nil { return [".", ":", "\\quad"].contains(tokens[2]) ? 3 : 2 }
        guard isMark(tokens[0]) || isSection(tokens[0]) else { return nil }
        var i = 1
        for degree in [["^", "{", "\\circ", "}"], ["^", "\\circ"]] where tokens[1...].starts(with: degree) { i += degree.count }
        guard i + 2 < tokens.count else { return nil }
        if tokens[i] == ")" { return i + 1 }
        if tokens[i] == "." || tokens[i] == "-", tokens[i + 1] == ")" { return i + 2 }
        return isSection(tokens[0]) && tokens[1] == "\\quad" ? 2 : nil
    }

    /// How far the number of a part goes: `5(a)`, `(b)(ii)`, `5(b)(ii)`.
    private static func part(_ tokens: [String]) -> Int? {
        var i = 0, names = 0
        if let number = Int(tokens[0]), number > 0, number < 100 { (i, names) = (1, 1) }
        while i < tokens.count, tokens[i] == "(", let close = tokens[i...].prefix(6).firstIndex(of: ")"), close > i + 1, number(tokens[(i + 1)...close]) == close - i - 1, names == 0 || Int(tokens[i + 1]) == nil { (i, names) = (close + 1, names + 1) }
        guard names > 1, i + 1 < tokens.count, startsFactor(tokens[i]) || tokens[i].first == "\"" || tokens[i] == "-" && Int(tokens[0]) == nil else { return nil }
        return tokens[i] == "(" ? nil : i
    }

    /// `1.2`, the second part of the first section
    private static func isSection(_ token: String) -> Bool {
        let parts = token.split(separator: ".", omittingEmptySubsequences: false)
        return parts.count == 2 && parts.allSatisfy { (1...20).contains(Int($0) ?? 0) && $0.first != "0" }
    }

    private mutating func withoutLabel(_ tokens: [String]) -> [String] {
        guard tokens.count > 2 else { return tokens }
        let first = tokens[0]
        if let length = Self.mark(tokens) { return Array(tokens[length...]) }
        // iii) 3+4 = 7
        if first == "i" || first == "v", let end = Self.number(tokens[...]), end > 1, end + 1 < tokens.count, tokens[end] == ")" { return Array(tokens[(end + 1)...]) }
        // 3(a)b = 3ab has a factor in brackets.
        if let length = Self.part(tokens), tokens[length...].contains(tokens[length - 2]) ? choose(.labelAtStart) : !choose(.labelIsFactor) { return Array(tokens[length...]) }
        // `1/ 3x+2 = 11` may be the first exercise, and so may `1.1: 3x+2 = 11`. `3:4 = x:20` has ratios.
        if tokens.count > 4, tokens[1] == "/" || !tokens[2...].contains(":"), Int(first).map({ (1..<30).contains($0) }) ?? Self.isSection(first), tokens[1] == "/" || tokens[1] == ":", Self.startsFactor(tokens[2]), tokens.contains(where: Self.isRelation), tokens.contains(where: ExpressionParser.isName), choose(.labelAtStart) {
            return Array(tokens[2...])
        }
        // `I\ x+y = 5`
        if first == "I", ExpressionParser.isLetter(tokens[1]), tokens[1].first!.isLowercase, tokens[1] != "d", !tokens[1...].contains("I"), tokens.contains("+") || tokens.contains("-"), tokens.contains(where: Self.isRelation), choose(.labelAtStart) { return Array(tokens[1...]) }
        // `II. x+y = 5`
        if let dot = tokens.prefix(5).firstIndex(of: "."), dot > 0, dot + 2 < tokens.count, tokens[..<dot].allSatisfy({ ["I", "V", "X"].contains($0) }) { return Array(tokens[(dot + 1)...]) }
        if let end = Self.number(tokens[...]), end + 2 < tokens.count, tokens[end] == "." {
            return isLabel(tokens, end) ? Array(tokens[(end + 1)...]) : tokens
        }
        // `2.3x+1` may be exercise 2 with 3x+1.
        if let point = first.firstIndex(of: "."), let number = Int(first[..<point]), number > 0, number < 100, first.last != ")", Self.startsFactor(tokens[1]) || ["+", "-"].contains(tokens[1]), !tokens[1...].contains(where: { $0.contains(".") && ExpressionParser.isNumber($0) }), choose(.decimalIsLabel) {
            return [String(first[first.index(after: point)...])] + tokens[1...]
        }
        if first == "(", let close = tokens.prefix(6).firstIndex(of: ")"), close > 1, close + 2 < tokens.count, case let next = tokens[close + 1], Self.startsFactor(next) || next.first == "\"" || next.hasPrefix("\\begin{") && Int(tokens[1]) == nil {
            // (1) and (2) in turn are the names of equations.
            if close == 2, let number = Int(small: tokens[1]), number == 1 || number == context.number + 1 { return tokens }
            // (2)(x+1) is a product, (2)x = 6 may be one. (b)x = 6 is none, as long as b is nowhere else.
            let isLetter = Int(tokens[1]) == nil && !tokens[(close + 1)...].contains(tokens[1])
            let isNamed = Self.number(tokens[1...close]) == close - 1 && (next != "(" || isLetter) && (ExpressionParser.isNumber(next) || isLetter || !choose(.labelIsFactor))
            if isNamed || tokens[1..<close] == ["\\cdot"] { return Array(tokens[(close + 1)...]) }
        }
        for prefix in Self.prefixes where tokens.starts(with: prefix) {
            var rest = tokens[prefix.count...]
            if rest.first == "." { rest.removeFirst() } else if let next = rest.first, next.first == "." { rest[rest.startIndex].removeFirst() }
            guard let length = Self.number(rest), Int(rest.first!) != nil else { return tokens }
            rest = rest.dropFirst(length)
            // `#5 \quad 3x = 12`
            let isClosed = rest.first.map { Self.closers.contains($0) || $0 == "\\quad" } == true
            if isClosed { rest.removeFirst() }
            guard rest.count > 1, let next = rest.first, isClosed || Self.startsFactor(next) || next.first == "\"" else { return tokens }
            return Array(rest)
        }
        return tokens
    }

    /// Whether the point behind `2` or `a` ends the number of an exercise. In `2.(x+1)` and `2.x+3.y` it is a low dot for "times".
    private mutating func isLabel(_ tokens: [String], _ dot: Int) -> Bool {
        let next = tokens[dot + 1]
        if ExpressionParser.isNumber(next) || dot > 1 && Int(tokens[0]) == nil { return true }
        if next == "(" {
            var depth = 0
            let close = tokens.indices.dropFirst(dot).first { i in
                depth += tokens[i] == "(" ? 1 : tokens[i] == ")" ? -1 : 0
                return i > dot && depth == 0
            }
            // Nobody puts x+1 on its own in brackets, but (x+1)(x-2) = 0 may be question 2.
            guard let close, close + 1 < tokens.count, tokens[close + 1] == "^" || Self.startsFactor(tokens[close + 1]) else { return false }
            return choose(.labelAtStart)
        }
        let hasMore = tokens.indices.dropFirst(dot + 1).dropLast().contains { tokens[$0] == "." && Self.endsFactor(tokens[$0 - 1]) && Self.startsFactor(tokens[$0 + 1]) }
        return hasMore ? choose(.labelAtStart) : !choose(.labelIsFactor)
    }

    /// Small signs that mean something else than they seem to: `x = 4!`, `60^{0}` and `x = 3/-3`.
    private mutating func marks(_ tokens: [String]) -> [String] {
        var tokens = tokens
        if tokens.last == "!", tokens.count > 3, ExpressionParser.isNumber(tokens[tokens.count - 2]), Self.isRelation(tokens[tokens.count - 3]), choose(.factorialIsMark) { tokens.removeLast() }
        if case let n = tokens.count, n > 4, tokens[n - 2] == "-", tokens[n - 3] == "/", tokens[n - 1] == tokens[n - 4], Self.isRelation(tokens[n - 5]) || tokens[n - 5] == "+" { tokens[n - 3] = "," }
        if tokens.contains("0"), tokens.contains("^") {
            var result: [String] = [], i = 0
            while i < tokens.count {
                let length = tokens[i...].starts(with: ["^", "{", "0", "}"]) ? 4 : tokens[i...].starts(with: ["^", "0"]) ? 2 : 0
                // 8\cdot 10^{0} is a power of ten.
                let isStandardForm = result.last == "10" && result.count > 1 && ["\\cdot", "\\times", "*"].contains(result[result.count - 2])
                if length > 0, !isStandardForm, let last = result.last, let value = Double(last), value >= 10, choose(.zeroIsDegree) {
                    result += ["^", "{", "\\circ", "}"]
                    i += length
                } else {
                    result.append(tokens[i])
                    i += 1
                }
            }
            return result
        }
        return tokens
    }

    // MARK: Brackets and points

    /// `\left.F(x)\right]_{0}^{2}`: a bracket that only closes is the bar for the bounds.
    private func closed(_ tokens: [String]) -> [String] {
        guard tokens.contains("]") else { return tokens }
        var result = tokens, depth = 0
        for (i, token) in tokens.enumerated() {
            if ExpressionParser.opening.contains(token) || token.hasPrefix("\\begin{") { depth += 1 }
            if ExpressionParser.closing.contains(token) || token.hasPrefix("\\end{") {
                if depth == 0, token == "]", i + 1 < tokens.count, tokens[i + 1] == "_" || tokens[i + 1] == "^" { result[i] = "|" } else { depth -= 1 }
            }
        }
        return result
    }

    /// A point between two factors is a low dot for "times", behind the words of a task it is a colon, and elsewhere it only ends something.
    private func points(_ tokens: [String]) -> [String] {
        guard tokens.contains(where: { $0.first == "." }) else { return tokens }
        var result: [String] = []
        for (i, token) in tokens.enumerated() {
            if token != ".", token.first == ".", let last = result.last, ExpressionParser.isNumber(last), last.filter({ $0 == "." }).count == 1, !last.contains("(") {
                // 2.3.4 is a product of three numbers.
                result.removeLast()
                result += [last.replacingOccurrences(of: ".", with: " ").split(separator: " ").map(String.init), [String(token.dropFirst())]].flatMap { $0 }.reduce(into: []) { $0 += $0.isEmpty ? [$1] : ["\\cdot", $1] }
                continue
            }
            guard token == "." else { result.append(token); continue }
            guard let last = result.last, i + 1 < tokens.count else { continue }
            if result[0].first == "\"", result.count > 1, result.dropFirst().allSatisfy(ExpressionParser.isName) { result.append(":"); continue }
            guard Self.endsFactor(last), Self.startsFactor(tokens[i + 1]) else { continue }
            // x = 2. y = 3
            let isSentence = result.contains(where: Self.isRelation) && i + 2 < tokens.count && ExpressionParser.isName(tokens[i + 1]) && Self.isRelation(tokens[i + 2])
            result.append(isSentence ? "," : "\\cdot")
        }
        return result
    }

    // MARK: Commas in numbers

    /// What a comma between two digits can be at some place.
    private enum Place: Equatable {
        /// Only part of a number: a list makes no sense in `0,5x`.
        case number
        case list
        case either(prefersList: Bool)
    }

    private enum Meaning {
        case decimal, thousands, list
        var choice: Reading { self == .decimal ? .commaInNumber : self == .thousands ? .commaIsThousands : .commaIsList }
    }

    /// `1,200` or `12.000`
    private func isGrouped(_ parts: [Substring]) -> Bool { parts.count > 1 && (1...3).contains(parts[0].utf8.count) && parts[0].first != "0" && parts.dropFirst().allSatisfy { $0.utf8.count == 3 && $0.utf8.last != 41 } }

    private mutating func numbers(_ tokens: [String]) -> [String] {
        var found: [Int: (parts: [Substring], place: Place)] = [:], hasPoint = false, hasGroup = false
        for (i, token) in tokens.enumerated() where ExpressionParser.isNumber(token) && token.utf8.count > 2 {
            if token.utf8.contains(44) {
                let isBraced = token.utf8.contains(123), parts = token.filter { $0 != "{" && $0 != "}" }.split(separator: ",")
                // a = 0,05: no whole number starts with a zero. And 0 and 25 are only solutions below an equation.
                let isDecimal = isBraced || token.last == ")" || parts.count == 2 && parts[1].utf8.count > 1 && !isGrouped(parts) && (parts[1].first == "0" || parts[0] == "0" && !context.hasEquation && tokens.first != "(")
                found[i] = (parts, isDecimal ? .number : place(of: i, in: tokens))
            } else if token.utf8.contains(46) {
                if isGrouped(token.split(separator: ".")) { hasGroup = true } else { hasPoint = true }
            }
        }
        // 3.4 = 12 has a low dot for "times", but 1.5+2 = 1.7 has not. 3.4+5.6 may have one, if = 12+30 comes next.
        if hasPoint, !tokens.contains(where: { ExpressionParser.isName($0) || ["\\cdot", "\\times", "\\lfloor", "\\lceil"].contains($0) }), case let sides = tokens.split(whereSeparator: { Relation(rawValue: $0) != nil }), reading.contains(.pointIsTimes) || sides.count == 1 && tokens.count > 1 && sides[0].count == tokens.count || sides.contains(where: { side in !side.isEmpty && !side.contains { $0.utf8.contains(46) || $0.first == "\"" } }), choose(.pointIsTimes) {
            return tokens.flatMap { token -> [String] in
                let parts = ExpressionParser.isNumber(token) ? token.split(separator: ".") : []
                return parts.count == 2 && parts.allSatisfy { Int($0) != nil && $0.first != "0" } ? [String(parts[0]), "\\cdot", String(parts[1])] : [token]
            }
        }
        guard !found.isEmpty || hasGroup else { return tokens }
        var isKnown = context.hasDecimalComma
        for (parts, place) in found.values where place == .number && parts.count == 2 && !isGrouped(parts) { isKnown = true }
        var result: [String] = []
        for (i, token) in tokens.enumerated() {
            guard let (parts, place) = found[i] else {
                // 1.000 is a thousand where decimals have commas.
                let isThousands = hasGroup && ExpressionParser.isNumber(token) && isGrouped(token.split(separator: ".")) && (isKnown || choose(.pointIsThousands))
                result.append(isThousands ? token.filter { $0 != "." } : token)
                continue
            }
            var meanings: [Meaning] = []
            switch place {
            case .list: meanings = [.list]
            case _ where parts.count > 2: meanings = isGrouped(parts) && (place != .either(prefersList: true) || parts.dropFirst().contains { $0.first == "0" }) ? [.thousands] : [.list]
            case .number: meanings = !isGrouped(parts) ? [.decimal] : isKnown ? [.decimal, .thousands] : hasPoint ? [.thousands] : [.thousands, .decimal]
            case .either(let prefersList):
                meanings = isGrouped(parts) ? isKnown ? [.decimal, .thousands] : [.thousands, .decimal] : [.decimal]
                if hasPoint { meanings.removeAll { $0 == .decimal } }
                if prefersList && !isKnown || meanings.isEmpty { meanings.insert(.list, at: 0) } else if prefersList || !isKnown { meanings.append(.list) }
            }
            for other in meanings.dropFirst() { seen.insert(other.choice) }
            switch meanings.first(where: { reading.contains($0.choice) }) ?? meanings[0] {
            case .decimal:
                result.append(parts[0] + "." + parts[1])
                hasDecimalComma = true
            case .thousands: result.append(parts.joined())
            case .list:
                for (k, part) in parts.enumerated() {
                    if k > 0 { result.append(",") }
                    result.append(String(part))
                }
            }
        }
        return result
    }

    private static let separators: Set<String> = [",", ";", "\\quad", "\\\\", "&", "\\vee", "\\wedge", "\\Rightarrow", "\\Leftrightarrow", "\\rightarrow", "\\therefore", "\\because"]

    private func place(of i: Int, in tokens: [String]) -> Place {
        // x \equiv 2,5 \pmod{6}: remainders are whole numbers.
        if tokens.contains("\\pmod") || tokens.contains("\\bmod") { return .list }
        var open = i - 1, close = i + 1, depth = 0
        while open >= 0 {
            if ExpressionParser.closing.contains(tokens[open]) || tokens[open].hasPrefix("\\end{") { depth += 1 }
            if ExpressionParser.opening.contains(tokens[open]) || tokens[open].hasPrefix("\\begin{") { depth -= 1 }
            if depth < 0 || depth == 0 && isSeparator(tokens[open]) { break }
            open -= 1
        }
        let isInside = depth < 0
        // (1,2,-1): whoever writes decimal commas puts something else between the numbers.
        let inList = context.hasDecimalComma || isGrouped(tokens[i].split(separator: ",")) ? Place.either(prefersList: true) : .list
        // (1/2,-1/2,1): between two commas inside of brackets there is one more number.
        if !isInside, open >= 0, tokens[open] == ",", isInBrackets(open, tokens) { return inList }
        depth = 0
        while close < tokens.count {
            if ExpressionParser.opening.contains(tokens[close]) || tokens[close].hasPrefix("\\begin{") { depth += 1 }
            if ExpressionParser.closing.contains(tokens[close]) || tokens[close].hasPrefix("\\end{") { depth -= 1 }
            if depth < 0 || depth == 0 && isSeparator(tokens[close]) { break }
            close += 1
        }
        let next = i + 1 < close ? tokens[i + 1] : nil, before = tokens[(open + 1)..<i]
        // x = -2,-1,0 and x = \frac{5}{2},1,0
        if !isInside, open > 0, tokens[open] == ",", ExpressionParser.isNumber(tokens[open - 1]) || tokens[open - 1] == "}", next == nil, before.isEmpty || before.elementsEqual(["-"]) { return .either(prefersList: true) }
        // n = 50, p = 0,3: here a comma with a name behind it separates.
        if !isInside, open > 2, [",", ";", "\\quad"].contains(tokens[open]), tokens[..<open].contains("="), next == nil, before.last == "=", before.first.map(ExpressionParser.isName) == true, !context.hasTwoValues, !context.hasEquation { return .either(prefersList: false) }
        guard isInside else { return place(behind: before, before: next, rest: tokens[(i + 1)..<close]) }
        let isAlone = close - open == 2, outer = open > 0 ? tokens[open - 1] : nil, after = close + 1 < tokens.count ? tokens[close + 1] : nil
        switch tokens[open] {
        // \log_{0,5}
        case "{": return outer == "_" && (open < 2 || tokens[open - 2] != "\\log") ? .list : .number
        case "(", "[":
            // (2,5;3)
            if close < tokens.count, tokens[close] == ";" { return .number }
            if close < tokens.count, tokens[close] == "," { return inList }
            // f(2,5) depends on what f takes.
            if let outer, context.functions[outer] != nil { return context.several[outer] != nil ? .list : .number }
            // D(1,1) next to f(x,y)
            if let outer, !context.several.isEmpty, !context.hasDecimalComma, ExpressionParser.isName(outer) || outer == "\\Delta" { return .list }
            // \left.\frac{dy}{dx}\right|_{(3,4)}
            if outer == "_" || outer == "{" && open > 1 && tokens[open - 2] == "_" { return .list }
            // (3,4): 6+8y' = 0
            if outer == nil, after == ":", tokens[close...].contains("="), tokens[close...].contains(where: ExpressionParser.isName) { return .list }
            // \nabla f = (2x+3,3x)
            if !context.hasDecimalComma, outer == "=", tokens[..<open].contains("\\nabla") { return .list }
            // (x,y) = (2,3), \{(3,4),(4,-3)\}, (-3,3)
            if close - open == (tokens[open + 1] == "-" ? 3 : 2), isEdge(outer), isEdge(after) { return .list }
            // A(1,2) \text{ and } P_{1}(4,6): nobody writes a letter times 1.2 on its own.
            if !context.hasDecimalComma, isEdge(after), !tokens[open..<close].contains("|"), let start = name(before: open, tokens), tokens[start].first?.isUppercase == true, start == 0 || isEdge(tokens[start - 1]) || tokens[start - 1] == "\\text" { return .list }
            if let outer, outer.first == "\\", Lexer.functionNames.contains(String(outer.dropFirst())), !["\\gcd", "\\lcm", "\\max", "\\min"].contains(outer) { return .number }
            if isAlone || outer.map({ ExpressionParser.isName($0) || $0.first == "\\" && $0 != "\\cdot" && $0 != "\\times" && $0 != "\\div" && !Self.isRelation($0) }) == true { return .either(prefersList: true) }
            let isFactor = after == "^" || after.map(Self.startsFactor) == true || outer.map { Self.endsFactor($0) || ["+", "-", "\\cdot", "\\times", "\\div", "/", ":"].contains($0) } == true
            return isFactor ? .number : .either(prefersList: tokens[(open + 1)..<close].filter { ExpressionParser.isNumber($0) && $0.utf8.contains(44) }.count == 1)
        case "\\langle" where close < tokens.count && tokens[close] == ",": return inList
        case "\\{", "\\langle": return .either(prefersList: true)
        default: return .number
        }
    }

    /// Where the `A` or `P_{1}` in front of the bracket at `open` starts.
    private func name(before open: Int, _ tokens: [String]) -> Int? {
        guard open > 0 else { return nil }
        if tokens[open - 1].utf8.count == 1, tokens[open - 1].first!.isLetter, open < 2 || tokens[open - 2] != "_" { return open - 1 }
        guard let mark = tokens[..<open].lastIndex(of: "_"), mark > 0, open - mark < 5, tokens[mark - 1].utf8.count == 1, tokens[mark - 1].first!.isLetter else { return nil }
        return tokens[mark + 1] == "{" ? tokens[open - 1] == "}" ? mark - 1 : nil : open - mark == 2 ? mark - 1 : nil
    }

    /// Whether the comma at `i` stands inside of brackets.
    private func isInBrackets(_ i: Int, _ tokens: [String]) -> Bool {
        var depth = 0
        for token in tokens[..<i].reversed() {
            if ExpressionParser.closing.contains(token) || token.hasPrefix("\\end{") { depth += 1 }
            if ExpressionParser.opening.contains(token) || token.hasPrefix("\\begin{") { depth -= 1 }
            if depth < 0 { return ["(", "[", "\\{", "\\langle"].contains(token) }
        }
        return false
    }

    /// In `x = 2,3` and the like, outside of all brackets.
    private func place(behind before: ArraySlice<String>, before next: String?, rest: ArraySlice<String>) -> Place {
        // \sin x = 1,0 \leq x < 2\pi and \cos x = \frac12,0 \leq x < 2\pi
        if before.suffix(2).first == "\\frac" || before.contains("="), rest.first.flatMap(Relation.init)?.isInequality == true, rest.contains(where: ExpressionParser.isName) { return .list }
        // m = 2,7\cdot 10 = 27
        if before.filter(Self.isRelation) == ["="], before.last == "=", before.count < 4, let next, ["+", "-", "\\cdot", "\\times", ":", "\\div", "/"].contains(next), rest.filter(Self.isRelation).count == 1, !rest.contains(where: ExpressionParser.isName) { return .either(prefersList: false) }
        // x+3y = 5,2x-y = 3
        if rest.contains(where: Self.isRelation), !rest.first.map(Self.isRelation)!, before.last.map(Self.isRelation) == true, before.contains(where: ExpressionParser.isName) { return .either(prefersList: true) }
        // 6+1 = 7,6\cdot 1 = 6
        if before.contains(where: Self.isRelation), rest.contains(where: Self.isRelation), !rest.contains(where: ExpressionParser.isName) { return .either(prefersList: false) }
        if rest.contains(where: Self.isRelation) || next.map(ExpressionParser.isName) == true || next == "(" { return .number }
        // ]-2,3[
        if before.first == "]", rest.first == "[" || rest.first == "]" { return .list }
        var front = before.last == "-" || before.last == "\\pm" ? before.dropLast() : before
        // y = 0: x = 2,3
        if let colon = front.lastIndex(of: ":"), front[colon...].contains(where: Self.isRelation) { front = front[(colon + 1)...] }
        guard let relation = front.last else { return rest.isEmpty ? .either(prefersList: false) : .number }
        // x+1,5
        guard Self.isRelation(relation), relation != "\\approx" else { return .number }
        let left = front.prefix { !Self.isRelation($0) }, isChain = front.filter(Self.isRelation).count > 1
        if left.isEmpty || isChain { return context.hasTwoValues || front.contains("\\pm") ? .either(prefersList: true) : .number }
        // Two values only come out for a letter.
        if rest.contains(where: ExpressionParser.isName) || !left.contains(where: { ExpressionParser.isName($0) || $0.first == "\"" || $0 == "\\pm" || $0 == "\\{" }) { return .number }
        let isUnknown = left.first.map { ExpressionParser.isName($0) && $0.first?.isUppercase != true } == true && (left.count == 1 || left.dropFirst().first == "_")
        return .either(prefersList: isUnknown && rest.isEmpty && !context.hasOneValue)
    }

    /// Whether something that stands on its own can start or end here.
    private func isEdge(_ token: String?) -> Bool {
        guard let token else { return true }
        return Self.isRelation(token) || isSeparator(token) || ["\\{", "\\}", "\\in"].contains(token)
    }

    private func isSeparator(_ token: String) -> Bool { token.first == "\"" || Self.separators.contains(token) }
}
