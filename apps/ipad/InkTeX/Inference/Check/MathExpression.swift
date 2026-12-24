import Foundation

/// School maths as a tree that can be evaluated. Made from the LaTeX the recogniser writes.
indirect enum MathExpression: Equatable, Sendable {
    case number(Double)
    /// `\pi` or `e`.
    case constant(String)
    case variable(String)
    /// The sign of `\pm`: 1 or -1, the same everywhere in a statement.
    case plusMinus
    case sum([MathExpression])
    case product([MathExpression])
    case quotient(MathExpression, MathExpression)
    case power(MathExpression, MathExpression)
    case negative(MathExpression)
    case function(String, MathExpression)
    /// `f(x)`, `f'(x)`: a function the page defines, with the number of primes.
    case apply(String, Int, MathExpression)
    case derivative(MathExpression, String)
    case integral(MathExpression, String, from: MathExpression?, to: MathExpression?)

    /// Values and definitions that an evaluation can use.
    struct Scope {
        var values: [String: Double] = [:]
        var functions: [String: Definition] = [:]
        var sign = 1.0
    }

    struct Definition: Equatable, Sendable {
        let parameter: String
        let body: MathExpression
    }

    // MARK: Structure

    var children: [MathExpression] {
        switch self {
        case .number, .constant, .variable, .plusMinus: return []
        case .sum(let all), .product(let all): return all
        case .quotient(let a, let b), .power(let a, let b): return [a, b]
        case .negative(let a), .function(_, let a), .apply(_, _, let a), .derivative(let a, _): return [a]
        case .integral(let a, _, let from, let to): return [a] + [from, to].compactMap { $0 }
        }
    }

    func contains(where matches: (MathExpression) -> Bool) -> Bool {
        matches(self) || children.contains { $0.contains(where: matches) }
    }

    /// Unknowns whose value matters. The variable of a definite integral does not.
    var variables: Set<String> {
        switch self {
        case .variable(let name): return [name]
        case .integral(let body, let name, let from, let to):
            var inner = body.variables
            if from != nil { inner.remove(name) }
            return [from, to].compactMap { $0 }.reduce(inner) { $0.union($1.variables) }
        default: return children.reduce(into: []) { $0.formUnion($1.variables) }
        }
    }

    var usesCalculus: Bool {
        contains {
            switch $0 {
            case .derivative, .integral: return true
            case .apply(_, let primes, _): return primes > 0
            default: return false
            }
        }
    }

    var usesDecimals: Bool {
        contains { if case .number(let value) = $0 { return value != value.rounded() } else { return false } }
    }

    // MARK: Evaluation

    /// NaN where the expression has no real value or cannot be evaluated.
    func value(_ scope: Scope) -> Double {
        switch self {
        case .number(let value): return value
        case .constant(let name): return name == "e" ? M_E : .pi
        case .variable(let name): return scope.values[name] ?? .nan
        case .plusMinus: return scope.sign
        case .sum(let all): return all.reduce(0) { $0 + $1.value(scope) }
        case .product(let all): return all.reduce(1) { $0 * $1.value(scope) }
        case .negative(let a): return -a.value(scope)
        case .quotient(let a, let b):
            let divisor = b.value(scope)
            return divisor == 0 ? .nan : a.value(scope) / divisor
        case .power(let a, let b): return Self.power(a.value(scope), b, scope)
        case .function(let name, let a): return Self.call(name, a.value(scope))
        case .apply(let name, let primes, let a):
            guard let definition = scope.functions[name] else { return .nan }
            var inner = scope
            inner.functions[name] = nil  // a definition in terms of itself has no value
            return Self.slope(primes, at: a.value(scope)) { x in
                inner.values[definition.parameter] = x
                return definition.body.value(inner)
            }
        case .derivative(let a, let name):
            var inner = scope
            return Self.slope(1, at: scope.values[name] ?? .nan) { x in
                inner.values[name] = x
                return a.value(inner)
            }
        case .integral(let a, let name, let from?, let to?):
            var inner = scope
            let low = from.value(scope), high = to.value(scope), steps = 400
            guard low.isFinite, high.isFinite else { return .nan }
            let width = (high - low) / Double(steps)
            return (0...steps).reduce(0) { sum, i in
                inner.values[name] = low + width * Double(i)
                return sum + a.value(inner) * (i == 0 || i == steps ? 1 : i % 2 == 1 ? 4 : 2)
            } * width / 3
        case .integral: return .nan
        }
    }

    private static func power(_ base: Double, _ exponent: MathExpression, _ scope: Scope) -> Double {
        let n = exponent.value(scope)
        if base == 0, n <= 0 { return n == 0 ? 1 : .nan }
        // The real cube root of a negative number, which `pow` does not give.
        if base < 0, n != n.rounded(), case .quotient(.number(let top), .number(let bottom)) = exponent,
           bottom.truncatingRemainder(dividingBy: 2) != 0 {
            let root = -pow(-base, 1 / bottom)
            return pow(root, top)
        }
        return pow(base, n)
    }

    private static func call(_ name: String, _ x: Double) -> Double {
        switch name {
        case "sin": return sin(x)
        case "cos": return cos(x)
        case "tan": return abs(cos(x)) < 1e-9 ? .nan : tan(x)
        case "sec": return 1 / cos(x)
        case "csc": return 1 / sin(x)
        case "cot": return cos(x) / sin(x)
        case "arcsin": return asin(x)
        case "arccos": return acos(x)
        case "arctan": return atan(x)
        case "sinh": return sinh(x)
        case "cosh": return cosh(x)
        case "tanh": return tanh(x)
        case "exp": return exp(x)
        case "ln": return x > 0 ? log(x) : .nan
        case "log": return x > 0 ? log10(x) : .nan
        case "abs": return abs(x)
        case "factorial": return x >= 0 && x == x.rounded() && x < 100 ? tgamma(x + 1).rounded() : .nan
        default: return .nan
        }
    }

    /// The n-th derivative by differences.
    private static func slope(_ order: Int, at x: Double, _ f: (Double) -> Double) -> Double {
        guard order > 0 else { return f(x) }
        guard x.isFinite, order <= 3 else { return .nan }
        let h = [1e-3, 1e-2, 3e-2][order - 1] * max(1, abs(x))
        func inner(_ at: Double) -> Double { slope(order - 1, at: at, f) }
        return (inner(x - 2 * h) - 8 * inner(x - h) + 8 * inner(x + h) - inner(x + 2 * h)) / (12 * h)
    }
}

/// One line of maths: sides joined by `=` or an inequality.
struct MathStatement: Sendable {
    enum Relation: String, Sendable { case equal = "=", less = "<", greater = ">", approximately = "\\approx", unequal = "\\ne" }

    struct Side: Sendable {
        let expression: MathExpression
        let latex: String
    }

    /// The first side is `nil` in a line that starts with `=`.
    var sides: [Side?]
    var relations: [Relation]

    var isEquation: Bool { sides.count == 2 && relations == [.equal] && sides[0] != nil }
    var left: Side? { sides.first ?? nil }
    var right: Side? { sides.count > 1 ? sides[sides.count - 1] : nil }
    var expressions: [MathExpression] { sides.compactMap { $0?.expression } }
    var variables: Set<String> { expressions.reduce(into: []) { $0.formUnion($1.variables) } }
    var hasPlusMinus: Bool { expressions.contains { $0.contains { $0 == .plusMinus } } }
    var usesDecimals: Bool { expressions.contains(where: \.usesDecimals) }
}

/// A parsed line: statements in order (`a \Rightarrow b` has two), each a list of alternatives (`x=2, x=3`).
struct MathLine: Sendable {
    var steps: [[MathStatement]]

    /// `nil` if the line has anything this checker does not know. Guessing would accuse correct work.
    init?(latex: String) {
        guard let tokens = MathTokens.split(latex) else { return nil }
        let arrows: Set<String> = [
            "\\Rightarrow", "\\Longrightarrow", "\\implies", "\\therefore", "\\Leftrightarrow", "\\iff", "\\rightarrow", "\\to",
        ]
        var steps: [[MathStatement]] = []
        for part in tokens.split(whereSeparator: arrows.contains) {
            var alternatives: [MathStatement] = []
            for piece in MathTokens.topLevel(Array(part), at: [",", "\\vee", "or"]) {
                guard let statement = MathParser.statement(piece.tokens) else { return nil }
                // `x = 2, 3`
                if let first = alternatives.first, first.isEquation, statement.sides.count == 1, let side = statement.sides[0] {
                    alternatives.append(MathStatement(sides: [first.sides[0], side], relations: [.equal]))
                } else {
                    alternatives.append(statement)
                }
            }
            guard !alternatives.isEmpty else { return nil }
            steps.append(alternatives)
        }
        guard !steps.isEmpty else { return nil }
        self.steps = steps
    }
}

enum MathTokens {
    private static let ignored: Set<String> = [
        "\\left", "\\right", "\\displaystyle", "\\,", "\\;", "\\:", "\\!", "\\ ", "\\quad", "\\qquad", "~", "\\limits",
        "\\big", "\\Big", "\\bigg", "\\Bigg",
    ]
    private static let renamed = [
        "\\lbrace": "\\{", "\\rbrace": "\\}", "\\vert": "|", "\\lvert": "|", "\\rvert": "|", "\\neq": "\\ne", "\\leq": "\\le",
        "\\geq": "\\ge", "\\leqslant": "\\le", "\\geqslant": "\\ge", "\\lt": "<", "\\gt": ">", "\\dfrac": "\\frac",
        "\\tfrac": "\\frac", "\\ast": "\\cdot", "*": "\\cdot", "'": "\\prime", "−": "-", "\\lor": "\\vee", "\\simeq": "\\approx",
    ]

    static func split(_ latex: String) -> [String]? {
        let text = Array(latex)
        var tokens: [String] = [], i = 0
        while i < text.count {
            let start = i
            i += 1
            if text[start].isWhitespace { continue }
            if text[start] == "\\" {
                guard i < text.count else { return nil }
                if text[i].isASCII, text[i].isLetter {
                    while i < text.count, text[i].isASCII, text[i].isLetter { i += 1 }
                } else {
                    i += 1
                }
            } else if text[start].isNumber {
                func digits() { while i < text.count, text[i].isNumber { i += 1 } }
                digits()
                if i + 1 < text.count, text[i] == ".", text[i + 1].isNumber {
                    i += 1
                    digits()
                }
            }
            let token = String(text[start..<i])
            if ["\\mathrm", "\\operatorname", "\\text", "\\mbox", "\\mathit", "\\textrm"].contains(token) {
                while i < text.count, text[i].isWhitespace || text[i] == "*" { i += 1 }
                guard i < text.count, text[i] == "{", let end = text[i...].firstIndex(of: "}") else { return nil }
                let word = String(text[(i + 1)..<end]).filter { !$0.isWhitespace }
                i = end + 1
                if word == "or" || word == "and" { tokens.append("or") }
                else if MathParser.functions.contains(word) { tokens.append("\\" + word) }
                else if word.count == 1 { tokens.append(word) }
                else { return nil }
            } else if !ignored.contains(token) {
                tokens.append(renamed[token] ?? token)
            }
        }
        // A full stop after the formula is not part of it.
        while let last = tokens.last, last == "." || last == "," { tokens.removeLast() }
        return tokens
    }

    static func join(_ tokens: some Sequence<String>) -> String {
        var text = ""
        for token in tokens {
            if let last = text.last, last.isLetter, token.first?.isLetter == true, text.range(of: #"\\[A-Za-z]+$"#, options: .regularExpression) != nil {
                text += " "
            }
            text += token
        }
        return text
    }

    /// Splits at separators that are not inside brackets. `separator` is the one before the piece.
    static func topLevel(_ tokens: [String], at separators: Set<String>) -> [(separator: String?, tokens: [String])] {
        var pieces: [(separator: String?, tokens: [String])] = [(nil, [])], depth = 0
        for token in tokens {
            if ["{", "(", "[", "\\{"].contains(token) { depth += 1 }
            if ["}", ")", "]", "\\}"].contains(token) { depth -= 1 }
            if depth == 0, separators.contains(token) {
                pieces.append((token, []))
            } else {
                pieces[pieces.count - 1].tokens.append(token)
            }
        }
        return pieces
    }
}

/// Recursive descent over tokens. Every method throws on input it does not know.
struct MathParser {
    private struct Unsupported: Error {}

    static let functions: Set<String> = [
        "sin", "cos", "tan", "sec", "csc", "cot", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "exp", "ln", "log",
    ]
    /// Letters read as function names in front of a bracket.
    private static let functionNames: Set<String> = ["f", "g", "h", "F", "G"]
    private static let greek: Set<String> = [
        "\\alpha", "\\beta", "\\gamma", "\\delta", "\\epsilon", "\\varepsilon", "\\theta", "\\vartheta", "\\lambda", "\\mu",
        "\\nu", "\\rho", "\\sigma", "\\tau", "\\phi", "\\varphi", "\\omega", "\\psi", "\\xi", "\\eta", "\\kappa",
    ]
    private static let relations: [String: MathStatement.Relation] = [
        "=": .equal, "\\equiv": .equal, "<": .less, "\\le": .less, ">": .greater, "\\ge": .greater, "\\approx": .approximately, "\\ne": .unequal,
    ]

    private var tokens: ArraySlice<String>
    private var bars = 0

    static func statement(_ tokens: [String]) -> MathStatement? {
        let pieces = MathTokens.topLevel(tokens, at: Set(relations.keys))
        var sides: [MathStatement.Side?] = []
        for (i, piece) in pieces.enumerated() {
            if piece.tokens.isEmpty, i == 0, pieces.count > 1 {
                sides.append(nil)
            } else {
                guard let expression = expression(piece.tokens) else { return nil }
                sides.append(.init(expression: expression, latex: MathTokens.join(piece.tokens)))
            }
        }
        return MathStatement(sides: sides, relations: pieces.compactMap { $0.separator.flatMap { relations[$0] } })
    }

    static func expression(latex: String) -> MathExpression? { MathTokens.split(latex).flatMap(expression) }

    private static func expression(_ tokens: [String]) -> MathExpression? {
        var parser = MathParser(tokens: tokens[...])
        guard let result = try? parser.sum(), parser.tokens.isEmpty else { return nil }
        return result
    }

    private init(tokens: ArraySlice<String>) { self.tokens = tokens }

    private var next: String? { tokens.first }

    private mutating func take(_ token: String) -> Bool {
        guard next == token else { return false }
        tokens.removeFirst()
        return true
    }

    private mutating func expect(_ token: String) throws { if !take(token) { throw Unsupported() } }

    private mutating func sum() throws -> MathExpression {
        var terms: [MathExpression] = []
        repeat {
            var sign: MathExpression?
            if take("-") { sign = .number(-1) } else if take("\\pm") { sign = .plusMinus }
            else if take("\\mp") { sign = .negative(.plusMinus) } else if !take("+"), !terms.isEmpty { break }
            let term = try product()
            switch sign {
            case nil: terms.append(term)
            case .number: terms.append(.negative(term))
            case let sign?: terms.append(.product([sign, term]))
            }
        } while ["+", "-", "\\pm", "\\mp"].contains(next ?? "")
        return terms.count == 1 ? terms[0] : .sum(terms)
    }

    private var startsFactor: Bool {
        guard let next else { return false }
        if next == "|" { return bars == 0 }
        if next.first!.isNumber || next == "(" || next == "[" || next == "{" || next == "\\{" { return true }
        if next.count == 1 { return next.first!.isASCII && next.first!.isLetter }
        return next == "\\frac" || next == "\\sqrt" || next == "\\pi" || next == "\\int" || Self.greek.contains(next)
            || Self.functions.contains(String(next.dropFirst()))
    }

    private mutating func product() throws -> MathExpression {
        var factors = [try signedFactor()], divided = false
        while true {
            if take("\\cdot") || take("\\times") {
                factors.append(try signedFactor())
                divided = false
            } else if take("/") || take("\\div") || take(":") {
                let top: MathExpression = factors.count == 1 ? factors[0] : .product(factors)
                factors = [.quotient(top, try signedFactor())]
                divided = true
            } else if startsFactor {
                // `1/2x` can mean two things.
                if divided { throw Unsupported() }
                if case .number = factors[factors.count - 1], next!.first!.isNumber { throw Unsupported() }
                factors.append(try factor())
            } else {
                return factors.count == 1 ? factors[0] : .product(factors)
            }
        }
    }

    private mutating func signedFactor() throws -> MathExpression {
        take("-") ? .negative(try factor()) : try factor()
    }

    private mutating func factor() throws -> MathExpression {
        var base = try self.base()
        while true {
            if take("^") {
                let exponent = try argument()
                if exponent == .variable("T") { throw Unsupported() }  // a transposed matrix
                base = .power(base, exponent)
            } else if take("!") {
                base = .function("factorial", base)
            } else {
                return base
            }
        }
    }

    /// `{...}` or a single token.
    private mutating func argument() throws -> MathExpression {
        if take("{") {
            let result = try grouped { try $0.sum() }
            try expect("}")
            return result
        }
        guard let token = next else { throw Unsupported() }
        // In `x^12` only the 1 belongs to the power, but nobody writes it like that by hand.
        if token.first!.isNumber || token.count == 1 && token.first!.isLetter || token == "\\pi" || Self.greek.contains(token) {
            tokens.removeFirst()
            var parser = MathParser(tokens: [token])
            return try parser.base()
        }
        return try base()
    }

    /// Inside brackets a `|` opens again.
    private mutating func grouped<T>(_ parse: (inout MathParser) throws -> T) throws -> T {
        let outer = bars
        bars = 0
        defer { bars = outer }
        return try parse(&self)
    }

    private mutating func base() throws -> MathExpression {
        guard let token = next else { throw Unsupported() }
        tokens.removeFirst()
        for (open, close) in [("(", ")"), ("[", "]"), ("{", "}"), ("\\{", "\\}")] where token == open {
            let result = try grouped { try $0.sum() }
            try expect(close)
            return result
        }
        switch token {
        case "|":
            bars += 1
            let result = try sum()
            bars -= 1
            try expect("|")
            return .function("abs", result)
        case "\\frac": return try fraction()
        case "\\sqrt":
            var index = MathExpression.number(2)
            if take("[") {
                index = try grouped { try $0.sum() }
                try expect("]")
            }
            return .power(try argument(), .quotient(.number(1), index))
        case "\\int": return try integral()
        case "\\pi": return .constant("\\pi")
        case "e": return .constant("e")
        // The checker only knows real numbers.
        case "i": throw Unsupported()
        default: break
        }
        if token.first!.isNumber {
            guard let value = Double(token) else { throw Unsupported() }
            return .number(value)
        }
        if token.hasPrefix("\\"), Self.functions.contains(String(token.dropFirst())) { return try call(String(token.dropFirst())) }
        guard token.count == 1 && token.first!.isASCII && token.first!.isLetter || Self.greek.contains(token) else { throw Unsupported() }
        return try name(token)
    }

    private mutating func name(_ letter: String) throws -> MathExpression {
        var name = letter
        if take("_") {
            if take("{") {
                var index = ""
                while let part = next, part != "}" {
                    guard part.allSatisfy({ $0.isLetter || $0.isNumber }) else { throw Unsupported() }
                    index += part
                    tokens.removeFirst()
                }
                try expect("}")
                name += "_{\(index)}"
            } else if let part = next, part.count == 1 || part.first!.isNumber {
                tokens.removeFirst()
                name += "_{\(part)}"
            } else {
                throw Unsupported()
            }
        }
        let primes = takePrimes()
        if Self.functionNames.contains(letter), next == "(" {
            tokens.removeFirst()
            let argument = try grouped { try $0.sum() }
            try expect(")")
            return .apply(name, primes, argument)
        }
        // `y'` is the derivative of the `y` the page defines.
        if primes > 0 { return .apply(name, primes, .variable("x")) }
        return .variable(name)
    }

    /// `'`, `^{\prime}`, `^{\prime\prime}`.
    private mutating func takePrimes() -> Int {
        var count = 0
        while true {
            if take("\\prime") { count += 1; continue }
            guard next == "^" else { return count }
            var rest = tokens.dropFirst(), found = 0
            let isGroup = rest.first == "{"
            if isGroup { rest.removeFirst() }
            while rest.first == "\\prime" {
                rest.removeFirst()
                found += 1
                if !isGroup { break }
            }
            guard found > 0, !isGroup || rest.first == "}" else { return count }
            if isGroup { rest.removeFirst() }
            tokens = rest
            count += found
        }
    }

    private mutating func call(_ function: String) throws -> MathExpression {
        var exponent: MathExpression?, base: MathExpression?
        while next == "^" || next == "_" {
            if take("^") { exponent = try argument() } else if take("_") { base = try argument() }
        }
        if base != nil, function != "log" { throw Unsupported() }
        var name = function
        if let power = exponent, power == .negative(.number(1)) {
            guard ["sin", "cos", "tan"].contains(function) else { throw Unsupported() }
            name = "arc" + function
            exponent = nil
        }
        let inner: MathExpression
        if next == "(" || next == "[" || next == "{" || next == "|" && bars == 0 {
            inner = try self.base()
            // `\sin(x)^2` can mean two things.
            if next == "^" { throw Unsupported() }
        } else {
            // `\sin 2x \cos x`: the argument ends at the next function, sign or operator.
            var factors: [MathExpression] = []
            while startsFactor, next != "(", next != "[", !(next!.hasPrefix("\\") && Self.functions.contains(String(next!.dropFirst()))) {
                factors.append(try factor())
            }
            guard !factors.isEmpty else { throw Unsupported() }
            inner = factors.count == 1 ? factors[0] : .product(factors)
        }
        var result = MathExpression.function(name, inner)
        if let base { result = .quotient(.function("ln", inner), .function("ln", base)) }
        return exponent.map { .power(result, $0) } ?? result
    }

    private mutating func fraction() throws -> MathExpression {
        // \frac{d}{dx} f and \frac{dy}{dx}
        if let (top, afterTop) = rawGroup(tokens), let (bottom, rest) = rawGroup(afterTop), bottom.count == 2, bottom.first == "d", top.first == "d" {
            let name = bottom.last!
            if top.count == 1 {
                tokens = rest
                return .derivative(try product(), name)
            }
            if top.count == 2 {
                tokens = rest
                return .apply(top.last!, 1, .variable(name))
            }
        }
        let top = try argument()
        return .quotient(top, try argument())
    }

    private func rawGroup(_ from: ArraySlice<String>) -> ([String], ArraySlice<String>)? {
        guard from.first == "{", let end = from.firstIndex(of: "}") else { return nil }
        return (Array(from[(from.startIndex + 1)..<end]), from[(end + 1)...])
    }

    private mutating func integral() throws -> MathExpression {
        var from: MathExpression?, to: MathExpression?
        while next == "_" || next == "^" {
            if take("_") { from = try argument() } else if take("^") { to = try argument() }
        }
        guard (from == nil) == (to == nil) else { throw Unsupported() }
        // The integrand ends at the `d` that is followed by a letter.
        var end: Int?, depth = 0
        for i in tokens.indices {
            if ["{", "(", "["].contains(tokens[i]) { depth += 1 }
            if ["}", ")", "]"].contains(tokens[i]) { depth -= 1 }
            if depth == 0, tokens[i] == "d", i + 1 < tokens.endIndex, tokens[i + 1].last!.isLetter { end = i; break }
        }
        guard let end else { throw Unsupported() }
        let name = tokens[end + 1]
        let body = tokens[tokens.startIndex..<end]
        guard let integrand = body.isEmpty ? .number(1) : Self.expression(Array(body)) else { throw Unsupported() }
        tokens = tokens[(end + 2)...]
        return .integral(integrand, name, from: from, to: to)
    }
}
