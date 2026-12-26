import Foundation

/// Reads one written line: claims in order, joined by arrows.
struct LineParser {
    private let context: NameContext
    private let reading: Reading
    private var seen: Reading = []

    static func parse(_ latex: String, context: NameContext = .init(), reading: Reading = []) throws -> Line {
        guard let tokens = Lexer.tokens(latex) else { throw ParseFailure.incomplete }
        return try parse(tokens, context: context, reading: reading)
    }

    static func parse(_ tokens: [String], context: NameContext, reading: Reading) throws -> Line {
        var context = context
        let tokens = primed(try spaced(tokens))
        // `y[n] = ...` is a function of whole numbers, and so is every other letter with square brackets behind it.
        if tokens.count > 4, tokens[1] == "[", ExpressionParser.isName(tokens[0]), let end = tokens.firstIndex(of: "]"), end + 1 < tokens.count, Relation(rawValue: tokens[end + 1]) != nil { context.hasIndexBrackets = true }
        // H(0) = H(1) = 0: values of one function
        if tokens.count > 5, tokens[1] == "(", tokens[3] == ")", Relation(rawValue: tokens[4]) != nil, ExpressionParser.isName(tokens[0]), context.functions[tokens[0]] == nil, tokens[5...].indices.dropLast().contains(where: { tokens[$0] == tokens[0] && tokens[$0 + 1] == "(" }),
           ExpressionParser.isNumber(tokens[2]) || ExpressionParser.isName(tokens[2]) { context.functions[tokens[0]] = "x" }
        // `i = 5` makes it a letter like any other.
        if tokens.count > 2, tokens[0] == "i", tokens[1] == "=" { context.variables.insert("i") }
        var parser = LineParser(context: context, reading: reading)
        let steps = try parser.rows(Words.found(in: tokens))
        guard !steps.isEmpty else { throw ParseFailure.incomplete }
        return Line(steps: steps, ambiguities: parser.seen)
    }

    private init(context: NameContext, reading: Reading) { (self.context, self.reading) = (context, reading) }

    /// `\int f(x')\,dx'`: the prime makes another letter, not a derivative.
    private static func primed(_ tokens: [String]) -> [String] {
        func length(_ at: Int) -> Int? {
            if at < tokens.count, tokens[at] == "\\prime" { return 1 }
            if at + 3 < tokens.count, tokens[at] == "^", tokens[at + 1] == "{", tokens[at + 2] == "\\prime", tokens[at + 3] == "}" { return 4 }
            return at + 1 < tokens.count && tokens[at] == "^" && tokens[at + 1] == "\\prime" ? 2 : nil
        }
        // x' = \gamma(x-vt), t' = ...: no derivative, for nothing is differentiated by itself.
        if let t = tokens.indices.dropLast().first(where: { tokens[$0] == "t" && ($0 == 0 || tokens[$0 - 1] != "d") && length($0 + 1) != nil }), t + 1 + length(t + 1)! >= tokens.count || tokens[t + 1 + length(t + 1)!] != "(" {
            var result: [String] = [], i = 0
            while i < tokens.count {
                if ExpressionParser.isName(tokens[i]), let n = length(i + 1) { result.append("\\primed{\(tokens[i])}"); i += 1 + n } else { result.append(tokens[i]); i += 1 }
            }
            return result
        }
        guard tokens.contains("\\int"), let d = tokens.indices.dropLast(2).first(where: { i in tokens[i] == "d" && ExpressionParser.isName(tokens[i + 1]) && length(i + 2).map { n in i + 2 + n >= tokens.count || tokens[i + 2 + n] != "(" } == true }) else { return tokens }
        let name = tokens[d + 1]
        var result: [String] = [], i = 0
        while i < tokens.count {
            if tokens[i] == name, let n = length(i + 1) {
                result.append("\\primed{\(name)}")
                i += 1 + n
            } else {
                result.append(tokens[i])
                i += 1
            }
        }
        return result
    }

    /// A wide space between two statements parts them like a comma: `X(z) = \frac{1}{1-z} \quad |z| < 1`.
    private static func spaced(_ tokens: [String]) throws -> [String] {
        guard tokens.contains("\\quad") else { return tokens }
        func isStatement(_ part: ArraySlice<String>) -> Bool { part.contains { Relation(rawValue: $0) != nil || $0 == "\\in" || arrows.contains($0) } }
        var result: [String] = [], depth = 0, start = 0
        for (i, token) in tokens.enumerated() {
            if ExpressionParser.opening.contains(token) || token.hasPrefix("\\begin{") { depth += 1 }
            if ExpressionParser.closing.contains(token) || token.hasPrefix("\\end{") { depth -= 1 }
            guard token == "\\quad" else { result.append(token); continue }
            // [b \quad Ab] puts columns side by side.
            if depth > 0, result.contains("[") { throw ParseFailure.unsupported }
            let rest = tokens[(i + 1)...], end = rest.firstIndex(of: "\\quad") ?? tokens.count
            if depth == 0, isStatement(tokens[start..<i]), isStatement(tokens[(i + 1)..<end]), let last = result.last, last != ",", last != ";", !arrows.contains(last), let next = rest.first, next != ",", !arrows.contains(next), next.first != "\"" {
                result.append(",")
                start = i + 1
            }
        }
        return result
    }

    // MARK: Rows and arrows

    private static let layouts: Set<String> = ["aligned", "align", "alignedat", "gathered", "gather", "split", "eqnarray", "array", "equation"]
    private static let arrows: Set<String> = ["\\Rightarrow", "\\Leftrightarrow", "\\therefore", "\\rightarrow", "\\because", "\\leftrightarrow", "\\vdash", "\\models"]

    private mutating func rows(_ tokens: [String]) throws -> [Step] {
        guard !tokens.isEmpty else { throw ParseFailure.incomplete }
        // A layout around the whole line, or plain line breaks: rows are steps.
        if let name = Self.environment(tokens[0], "\\begin{"), Self.layouts.contains(name), tokens.last == "\\end{\(name)}", tokens.count > 2,
           name != "array" || tokens.contains(where: { Relation(rawValue: $0) != nil }) {
            return try steps(ofRows: Array(tokens[1..<(tokens.count - 1)]))
        }
        if Self.split(tokens, at: ["\\\\"]).count > 1 { return try steps(ofRows: tokens) }
        if let system = try system(tokens) { return [Step(claim: .all(system), latex: Lexer.latex(tokens))] }

        var result: [Step] = [], isDerived = false
        for piece in Self.split(tokens, at: Self.arrows) {
            // `x \rightarrow 2` is where something goes, not a conclusion.
            if piece.separator == "\\rightarrow" || piece.separator == "\\leftrightarrow" {
                let isStep = piece.tokens.contains { Relation(rawValue: $0) != nil } || result.last?.claim.contains(where: \.isMatrixLike) == true
                    || result.last?.claim.chain?.sides.count == 1 && result.last?.claim.exprs.first?.name == nil
                // |x-x_{n}| \rightarrow 0
                let isGoal = piece.tokens.count <= 2 && (ExpressionParser.isNumber(piece.tokens.last ?? "") || piece.tokens.last == "\\infty")
                guard isStep, !isGoal else { throw ParseFailure.unsupported }
            }
            if piece.separator != nil { isDerived = true }
            if piece.tokens.isEmpty { continue }
            var step = try self.step(piece.tokens)
            step.isDerived = step.isDerived || isDerived
            step.isLoose = piece.separator == "\\rightarrow" || piece.separator == "\\leftrightarrow"
            result.append(step)
        }
        return result
    }

    private mutating func steps(ofRows tokens: [String]) throws -> [Step] {
        var result: [Step] = []
        for row in Self.split(tokens, at: ["\\\\"]) {
            let tokens = row.tokens.filter { $0 != "&" }
            if tokens.isEmpty { continue }
            result += try rows(tokens)
        }
        return result
    }

    private static func environment(_ token: String, _ prefix: String) -> String? {
        token.hasPrefix(prefix) ? String(token.dropFirst(prefix.count).dropLast()) : nil
    }

    /// `\begin{cases}...\end{cases}` with a relation in every row, or an open brace before an array.
    private mutating func system(_ tokens: [String]) throws -> [Claim]? {
        var inner = tokens[...]
        if inner.first == "\\{", let second = inner.dropFirst().first, Self.environment(second, "\\begin{") != nil, !inner.contains("\\}") { inner.removeFirst() }
        guard let first = inner.first, let name = Self.environment(first, "\\begin{"), inner.last == "\\end{\(name)}", name == "cases" || inner.startIndex > 0 else { return nil }
        let rows = Self.split(Array(inner.dropFirst().dropLast()), at: ["\\\\"]).map(\.tokens).filter { !$0.isEmpty }
        guard !rows.isEmpty, rows.allSatisfy({ $0.contains { Relation(rawValue: $0) != nil } }) else { return nil }
        return try rows.map { try step($0.filter { $0 != "&" }).claim }
    }

    // MARK: Steps

    private mutating func step(_ tokens: [String]) throws -> Step {
        var tokens = tokens, step = Step(claim: .noSolution)
        // Words and labels at both ends say nothing about the maths.
        while let first = tokens.first {
            if first.first == "\"" {
                let word = String(first.dropFirst())
                if Words.starts.contains(word) { step.isGiven = true } else if Words.fillers.contains(word) || Words.or.contains(word) || Words.and.contains(word) { step.isDerived = true } else { break }
                tokens.removeFirst()
            } else if let length = Self.labelLength(tokens) {
                tokens.removeFirst(length)
            } else if [":", ",", ";", "\\cdot"].contains(first) {
                tokens.removeFirst()
            } else {
                break
            }
        }
        while let last = tokens.last {
            if last.first == "\"", Words.fillers.contains(String(last.dropFirst())) || Words.units.contains(String(last.dropFirst())) && tokens.count > 1 { tokens.removeLast() }
            else if ["\\ldots", ",", ";", "\\square"].contains(last), tokens.count > 1, last != "\\ldots" || Self.isLabelled(tokens) { tokens.removeLast() }
            else { break }
        }
        if tokens.count > 3, tokens[tokens.count - 1] == ")", tokens[tokens.count - 3] == "(", ExpressionParser.isNumber(tokens[tokens.count - 2]) || tokens[tokens.count - 2] == "\\ldots",
           tokens.contains(where: { Relation(rawValue: $0) != nil }) {
            let isDotted = tokens[tokens.count - 4] == "\\ldots"
            seen.insert(.labelAtEnd)
            if isDotted || reading.contains(.labelAtEnd) { tokens.removeLast(isDotted ? 4 : 3) }
        }
        if tokens.count > 4, tokens[0] == "(", tokens[2] == ")", ExpressionParser.isLetter(tokens[1]) || ExpressionParser.isNumber(tokens[1]) {
            seen.insert(.labelAtStart)
            if reading.contains(.labelAtStart) { tokens.removeFirst(3) }
        }
        guard !tokens.isEmpty else { throw ParseFailure.incomplete }
        // `0 \leq t < 1: y(t) = ...` holds for these values only.
        var before: [Claim] = []
        let parts = Self.split(tokens, at: [":"])
        if parts.count == 2, parts.allSatisfy({ $0.tokens.contains { Relation(rawValue: $0) != nil } }) {
            before = [try claim(parts[0].tokens).0]
            tokens = parts[1].tokens
        }
        step.latex = Lexer.latex(tokens)
        (step.claim, step.conditions) = try claim(tokens)
        step.conditions += before
        return step
    }

    /// `a)`, `1)`, `ii)`: a bracket that was never opened.
    private static func labelLength(_ tokens: [String]) -> Int? {
        guard tokens.count > 2, let end = tokens.prefix(4).firstIndex(of: ")"), end > 0, tokens.prefix(end).allSatisfy({ ExpressionParser.isLetter($0) || ExpressionParser.isNumber($0) }) else { return nil }
        return end + 1
    }

    private static func isLabelled(_ tokens: [String]) -> Bool { tokens.count > 1 && tokens[tokens.count - 2] == ")" }

    private mutating func claim(_ tokens: [String]) throws -> (Claim, [Claim]) {
        let alternatives = Self.split(tokens, at: ["\\vee"], words: Words.or)
        if alternatives.count > 1 {
            var claims: [Claim] = []
            for piece in alternatives where !piece.tokens.isEmpty {
                let claim = try completed(list(piece.tokens).0, after: claims.last)
                if case .any(let more) = claim { claims += more } else { claims.append(claim) }
            }
            return (.any(claims), [])
        }
        return try list(tokens)
    }

    /// `2` behind `x = 1` is `x = 2`.
    private func completed(_ claim: Claim, after previous: Claim?) -> Claim {
        guard case .chain(let chain) = claim, chain.sides.count == 1, let side = chain.sides[0], case .chain(let first)? = previous, first.sides.count == 2, let left = first.left,
              first.relations[0].claimsEquality else { return claim }
        return .chain(Chain([left, side], first.relations))
    }

    /// Parts between commas and "and".
    private mutating func list(_ tokens: [String]) throws -> (Claim, [Claim]) {
        var pieces = Self.split(tokens, at: [",", ";", "\\wedge", "\\forall"], words: Words.and).filter { !$0.tokens.isEmpty }
        guard !pieces.isEmpty else { throw ParseFailure.incomplete }
        // `3,5` and `1,000` may be single numbers.
        if pieces.count > 1 {
            var at = 1
            while at < pieces.count {
                if pieces[at].separator == ",", let last = pieces[at - 1].tokens.last, let first = pieces[at].tokens.first, last.utf8.allSatisfy({ $0 >= 48 && $0 <= 57 }), first.utf8.allSatisfy({ $0 >= 48 && $0 <= 57 }) {
                    let isThousands = first.utf8.count == 3 && last.utf8.count <= 3
                    seen.insert(.commaInNumber)
                    if reading.contains(.commaInNumber) || isThousands && first.first == "0" {
                        pieces[at - 1].tokens = pieces[at - 1].tokens.dropLast() + [last + (isThousands ? "" : ".") + first] + pieces[at].tokens.dropFirst()
                        pieces.remove(at: at)
                        continue
                    }
                }
                at += 1
            }
        }
        if pieces.count == 1 { return (try single(pieces[0].tokens), []) }
        var claims: [Claim] = [], conditions: [Claim] = []
        for piece in pieces {
            var tokens = piece.tokens
            while let first = tokens.first, first.first == "\"", Words.fillers.contains(String(first.dropFirst())) { tokens.removeFirst() }
            if tokens.isEmpty { continue }
            let claim = completed(try single(tokens), after: claims.last)
            if let first = claims.first, Self.isCondition(claim), !Self.isCondition(first) { conditions.append(claim) } else { claims.append(claim) }
        }
        guard let first = claims.first else { throw ParseFailure.incomplete }
        if claims.count == 1 { return (first, conditions) }
        // `x = 1, x = 2` are alternatives, `x = 1, y = 2` belong together.
        let names = Set(claims.map { $0.chain?.left?.expr })
        let isAnd = pieces.contains { $0.separator == "\\wedge" || $0.separator.map { $0.first == "\"" } == true }
        if names.count == 1, !claims.contains(where: { $0.chain == nil || $0.chain!.sides.count == 1 || $0.contains(where: \.isMatrixNode) }), claims.allSatisfy({ $0.chain!.relations.allSatisfy(\.claimsEquality) }) { return (.any(claims), conditions) }
        if !isAnd, claims.count == 2, claims.allSatisfy({ $0.contains(where: \.isInequality) }), !Self.overlap(claims[0], claims[1]) { return (.any(claims), conditions) }
        return (.all(claims), conditions)
    }

    private static func isCondition(_ claim: Claim) -> Bool {
        switch claim {
        case .chain(let chain): return !chain.relations.isEmpty && chain.relations.allSatisfy { $0 == .unequal || $0.isInequality }
        case .member(_, .integers, _), .member(_, .naturals, _), .member(_, .reals, _), .member(_, .rationals, _), .allReals: return true
        default: return false
        }
    }

    /// Whether two simple inequalities can hold together.
    private static func overlap(_ a: Claim, _ b: Claim) -> Bool {
        func bound(_ claim: Claim) -> (value: Double, isUpper: Bool)? {
            guard let chain = claim.chain, chain.sides.count == 2, chain.left?.expr.name != nil, let value = chain.right?.expr.rational?.double else { return nil }
            return (value, chain.relations[0] == .less || chain.relations[0] == .lessOrEqual)
        }
        guard let a = bound(a), let b = bound(b), a.isUpper != b.isUpper else { return true }
        return a.isUpper ? a.value > b.value : b.value > a.value
    }

    // MARK: Single claims

    private mutating func single(_ tokens: [String]) throws -> Claim {
        let words = tokens.filter { $0.first == "\"" }
        if tokens.count == words.count, let verdict = Words.verdict(words.map { $0.dropFirst() }.joined()) {
            return verdict == .noSolution ? .noSolution : verdict == .allReals ? .allReals : .undefined
        }
        if tokens == ["\\emptyset"] || tokens == ["\\{", "\\}"] { return .noSolution }
        let parts = Self.split(tokens, at: ["\\in", "\\notin", "\\ni"])
        if parts.count == 2 {
            let expr = try side(parts[0].tokens), set = try self.set(parts[1].tokens)
            return .member(expr, set, isNot: parts[1].separator == "\\notin")
        }
        if Self.looksLikeSet(tokens) { return .solutionSet(try set(tokens)) }
        if let equals = Self.split(tokens, at: ["="]).last, tokens.count > 3, tokens[1] == "=", ExpressionParser.isName(tokens[0]), equals.tokens.count == tokens.count - 2, Self.looksLikeSet(equals.tokens) {
            // `x = \{1, 2\}` and `S = \{1, 2\}`
            return .member(try side([tokens[0]]), try set(equals.tokens), isNot: false)
        }
        return .chain(try chain(tokens))
    }

    private mutating func side(_ tokens: [String], isLeft: Bool = false) throws -> Side {
        Side(try ExpressionParser.parse(tokens, context: context, reading: reading, isLeft: isLeft, seen: &seen), latex: Lexer.latex(tokens))
    }

    private mutating func chain(_ tokens: [String]) throws -> Chain {
        var tokens = tokens, modulus: Expr?
        if tokens.contains("\\equiv") || tokens.contains("\\pmod"), let at = tokens.lastIndex(where: { $0 == "\\pmod" || $0 == "\\bmod" }) {
            var inner = Array(tokens[(at + 1)...])
            var start = at
            if start > 0, tokens[start - 1] == "(", inner.last == ")" {
                start -= 1
                inner.removeLast()
            }
            if inner.first == "{", inner.last == "}" { inner = Array(inner.dropFirst().dropLast()) }
            modulus = try side(inner).expr
            tokens = Array(tokens[..<start])
        }
        var pieces = Self.split(tokens, at: Set(["=", "<", ">", "\\leq", "\\geq", "\\neq", "\\approx", "\\equiv", "\\sim"]))
        // (\frac{3}{7}) = -(\frac{7}{3}) and (\frac{2}{p}) = (-1)^{...} are Legendre symbols, not fractions.
        // (123)(12) = (13) are permutations.
        func isCycle(_ tokens: [String]) -> Bool { tokens.count == 3 && tokens[0] == "(" && ExpressionParser.isNumber(tokens[1]) && tokens[2] == ")" }
        if pieces.count > 1, pieces.contains(where: { isCycle($0.tokens) }), pieces.contains(where: { $0.tokens.count > 5 && isCycle(Array($0.tokens.prefix(3))) && $0.tokens[3] != "^" }) { throw ParseFailure.unsupported }
        if pieces.count > 1, pieces[0].tokens.prefix(2) == ["(", "\\frac"], pieces[0].tokens.last == ")", pieces.dropFirst().contains(where: { $0.tokens.starts(with: ["(", "-", "1", ")", "^"]) }) { throw ParseFailure.unsupported }
        if pieces.count > 1, pieces.dropFirst().contains(where: { $0.tokens.contains("(") || $0.tokens == ["1"] || $0.tokens == ["-", "1"] }), Self.isBracketedFraction(pieces[0].tokens) { throw ParseFailure.unsupported }
        if let at = pieces.indices.dropFirst().first(where: { pieces[$0].separator != "=" }), at > 1, let cut = Self.condition(in: pieces[at - 1].tokens) {
            // `y = \sqrt{x} x \geq 0`: what is behind the formula may be its condition.
            seen.insert(.conditionBehind)
            if reading.contains(.conditionBehind) {
                pieces[at - 1].tokens = Array(pieces[at - 1].tokens[..<cut])
                pieces.removeSubrange(at...)
            }
        }
        var sides: [Side?] = [], relations: [Relation] = []
        for (at, piece) in pieces.enumerated() {
            if let separator = piece.separator { relations.append(Relation(rawValue: separator)!) }
            if piece.tokens.isEmpty {
                guard at == 0, pieces.count > 1 else { throw ParseFailure.incomplete }
                sides.append(nil)
            } else if pieces.count > 1, let verdict = Self.verdict(piece.tokens) {
                // `= \text{undefined}`
                guard verdict == .undefined, at == pieces.count - 1 else { throw ParseFailure.unsupported }
                sides.append(Side(.quotient(.one, .zero), latex: Lexer.latex(piece.tokens)))
            } else {
                sides.append(try side(piece.tokens, isLeft: at == 0 && pieces.count > 1))
            }
        }
        return Chain(sides, relations, modulus: modulus)
    }

    /// `(\frac{3}{7})`
    private static func isBracketedFraction(_ tokens: [String]) -> Bool {
        tokens.count == 9 && tokens[0] == "(" && tokens[1] == "\\frac" && ExpressionParser.isNumber(tokens[3]) && ExpressionParser.isNumber(tokens[6]) && tokens[8] == ")"
            || tokens.count == 5 && tokens[0] == "(" && tokens[1] == "\\frac" && tokens[4] == ")"
    }

    /// Where a condition such as `|z|` or `0` may start at the end of a formula.
    private static func condition(in tokens: [String]) -> Int? {
        guard let last = tokens.last, tokens.count > 1 else { return nil }
        var start = tokens.count - 1
        if last == "|" {
            guard let open = tokens[..<start].lastIndex(of: "|"), open > 0 else { return nil }
            start = open
        } else if !ExpressionParser.isName(last), !ExpressionParser.isNumber(last) { return nil }
        guard start > 0, !["+", "-", "\\cdot", "\\times", "/", "\\div", "^", "_", "\\sqrt", "\\frac", "d"].contains(tokens[start - 1]), !ExpressionParser.opening.contains(tokens[start - 1]) else { return nil }
        return start
    }

    private static func verdict(_ tokens: [String]) -> Words.Verdict? {
        guard tokens.count == 1, tokens[0].first == "\"" else { return nil }
        return Words.verdict(String(tokens[0].dropFirst()))
    }

    // MARK: Sets

    private static let named: [String: SetExpr] = [
        "\\mathbb{R}": .reals, "\\mathbb{Z}": .integers, "\\mathbb{N}": .naturals, "\\mathbb{Q}": .rationals, "\\mathbb{C}": .complexes, "\\emptyset": .empty, "R": .reals, "\\Re": .reals, "Z": .integers, "N": .naturals,
    ]

    private static func looksLikeSet(_ tokens: [String]) -> Bool {
        guard let first = tokens.first, let last = tokens.last else { return false }
        if tokens.contains("\\cup") || tokens.contains("\\cap") || tokens.contains("\\setminus") { return true }
        if tokens.count == 1 { return first.hasPrefix("\\mathbb{") && named[first] != nil || first == "\\emptyset" }
        if first == "\\{", last == "\\}" { return split(Array(tokens.dropFirst().dropLast()), at: ["=", "<", ">", "\\leq", "\\geq"]).count == 1 }
        // `(-\infty, 2]` and `(3, \infty)` are intervals; `(1, 2)` is a point.
        guard first == "(" || first == "[", last == ")" || last == "]" else { return false }
        let parts = split(Array(tokens.dropFirst().dropLast()), at: [","])
        return parts.count == 2 && (first == "[" && last == ")" || first == "(" && last == "]" || tokens.contains("\\infty"))
    }

    private mutating func set(_ tokens: [String]) throws -> SetExpr {
        for (symbol, make) in [("\\cup", SetExpr.union), ("\\cap", SetExpr.intersection)] {
            let parts = Self.split(tokens, at: [symbol])
            if parts.count > 1 { return make(try parts.map { try set($0.tokens) }) }
        }
        let parts = Self.split(tokens, at: ["\\setminus"])
        if parts.count == 2 { return .without(try set(parts[0].tokens), try set(parts[1].tokens)) }
        guard let first = tokens.first, let last = tokens.last else { throw ParseFailure.incomplete }
        if tokens.count == 1, let known = Self.named[first] { return known }
        if first == "\\mathbb{R}", tokens.count > 1 {
            // \mathbb{R}^{+}, \mathbb{R}_{>0}
            guard tokens.contains("+") || tokens.contains(">") else { throw ParseFailure.unsupported }
            return .interval(.zero, .infinity, isLeftClosed: false, isRightClosed: false)
        }
        if first == "\\{", last == "\\}" {
            let inner = Array(tokens.dropFirst().dropLast())
            if inner.isEmpty { return .empty }
            return .finite(try Self.split(inner, at: [",", ";"]).map { try side($0.tokens).expr })
        }
        if first == "(" || first == "[" || first == "]", last == ")" || last == "]" || last == "[" {
            let parts = Self.split(Array(tokens.dropFirst().dropLast()), at: [",", ";"])
            guard parts.count == 2 else { throw ParseFailure.unsupported }
            let from = try side(parts[0].tokens).expr, to = try side(parts[1].tokens).expr
            return .interval(from, to, isLeftClosed: first == "[", isRightClosed: last == "]")
        }
        throw ParseFailure.unsupported
    }

    // MARK: Splitting

    /// Splits at separators that are not inside brackets. `separator` is the one before the piece.
    static func split(_ tokens: [String], at separators: Set<String>, words: Set<String> = []) -> [(separator: String?, tokens: [String])] {
        var pieces: [(separator: String?, tokens: [String])] = [(nil, [])], depth = 0
        for token in tokens {
            // Half-open intervals such as `(0, 1]` close with the other bracket, so all kinds count together.
            if ExpressionParser.opening.contains(token) || token.hasPrefix("\\begin{") { depth += 1 }
            if ExpressionParser.closing.contains(token) || token.hasPrefix("\\end{") { depth -= 1 }
            if depth <= 0, separators.contains(token) || token.first == "\"" && words.contains(String(token.dropFirst())) {
                pieces.append((token, []))
            } else {
                pieces[pieces.count - 1].tokens.append(token)
            }
        }
        return pieces
    }
}

extension Words {
    /// The recogniser writes words as single letters: `x=1orx=2`. This finds the ones that matter and marks them.
    static func found(in tokens: [String]) -> [String] {
        guard tokens.contains(where: { $0.utf8.count == 1 && "oOaAlLnNsSdDuUtThHfFgGwWiIrReEpPcCmM".contains($0) }) else { return tokens }
        var result: [String] = [], i = 0
        while i < tokens.count {
            guard ExpressionParser.isLetter(tokens[i]) else {
                result.append(tokens[i])
                i += 1
                continue
            }
            var end = i
            while end < tokens.count, ExpressionParser.isLetter(tokens[end]) { end += 1 }
            var run = Array(tokens[i..<end]), function: String?
            // max(a, b), det[...]
            if end < tokens.count, ["(", "[", "\\{", "|"].contains(tokens[end]) || tokens[end].hasPrefix("\\begin{"), run.count >= 3, let name = ["max", "min", "det", "gcd", "lcm"].first(where: { $0 == run.suffix(3).joined() }) {
                run.removeLast(3)
                function = "\\" + name
            } else if end < tokens.count, tokens[end] == "(", run == ["R", "e"] || run == ["I", "m"], tokens.contains("i") || tokens.contains("z") {
                function = "\\" + run.joined()
                run = []
            }
            result += split(run, isAtStart: i == 0, before: tokens[..<i], after: tokens[end...])
            if let function { result.append(function) }
            i = end
        }
        return result
    }

    private static func split(_ run: [String], isAtStart: Bool, before: ArraySlice<String>, after: ArraySlice<String>) -> [String] {
        guard run.count >= 2 else { return run }
        let text = run.joined().lowercased()
        func hasRelation(_ tokens: ArraySlice<String>) -> Bool { tokens.contains { Relation(rawValue: $0) != nil || $0 == "\\in" } }
        if verdict(text) != nil, run.count > 2 { return ["\"" + text] }
        if text.contains("const") { return ["\"const"] }
        if let range = text.range(of: "mol") {
            let at = text.distance(from: text.startIndex, to: range.lowerBound)
            return Array(run[..<at]) + ["\\mathrm{mol}"] + Array(run[(at + 3)...])
        }
        if text == "lhs" || text == "rhs" { return ["\\mathbf{\(text.uppercased())}"] }
        for word in ["or", "and", "for", "where", "with", "when", "if", "since", "because"] {
            // Between two statements, as in `x=1orx=2`, or at least `x=1or2`.
            guard hasRelation(before), let range = text.range(of: word) else { continue }
            let at = text.distance(from: text.startIndex, to: range.lowerBound), length = word.count
            let hasNumberNext = at + length == run.count && after.first.map { ExpressionParser.isNumber($0) || $0 == "-" || $0 == "\\frac" || $0 == "\\sqrt" } == true
            let startsStatement = at + length < run.count && hasRelation(after)
            guard at <= 1, hasNumberNext && word == "or" || startsStatement || at + length == run.count && hasRelation(after) else { continue }
            return Array(run[..<at]) + ["\"" + word] + Array(run[(at + length)...])
        }
        if isAtStart {
            for word in ["therefore", "differentiate", "integrate", "evaluate", "simplify", "expand", "factorise", "factorize", "factor", "suppose", "solution", "answer", "given", "solve", "hence", "since", "check", "prove", "proof", "show",
                         "find", "then", "thus", "let", "ans", "so", "if"] where text.hasPrefix(word) && (run.count > word.count || !after.isEmpty) {
                if word.count == 2, !hasRelation(after) { continue }
                return ["\"" + word] + Array(run[word.count...])
            }
        }
        return run
    }
}
