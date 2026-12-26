import Foundation

/// How to read notation that can mean two things. The empty set is the usual reading.
public struct Reading: OptionSet, Hashable, Sendable {
    public let rawValue: Int
    public init(rawValue: Int) { self.rawValue = rawValue }

    /// `1/2x` is one over `2x`.
    static let slashTakesProduct = Reading(rawValue: 1 << 0)
    /// `\frac{d}{dx}`, `\lim` and `\sum` reach further, or less far, than the first guess.
    static let otherOperatorScope = Reading(rawValue: 1 << 1)
    /// `\sin x y` is `y` times the sine of `x`.
    static let functionTakesFirst = Reading(rawValue: 1 << 2)
    /// `\sin x e^{x}` is the sine of all of it.
    static let functionTakesAll = Reading(rawValue: 1 << 3)
    /// `\sin(x)^{2}` is the sine of `x^{2}`.
    static let powerInsideFunction = Reading(rawValue: 1 << 4)
    /// `\sin x/2` is the sine of a half `x`.
    static let slashInsideFunction = Reading(rawValue: 1 << 5)
    /// `\log` is the natural logarithm.
    static let naturalLog = Reading(rawValue: 1 << 6)
    /// `f(x+1)` is a product.
    static let nameIsFactor = Reading(rawValue: 1 << 7)
    /// `2\frac{1}{3}` is two thirds.
    static let mixedNumberIsProduct = Reading(rawValue: 1 << 8)
    /// `3,5` is three and a half, `1,000` is a thousand.
    static let commaInNumber = Reading(rawValue: 1 << 9)
    static let iIsVariable = Reading(rawValue: 1 << 10)
    /// `(2)` behind an equation is its number.
    static let labelAtEnd = Reading(rawValue: 1 << 11)
    /// `(a)` or `(1)` in front is the number of the question.
    static let labelAtStart = Reading(rawValue: 1 << 12)
    /// `x+1|_{0}^{2}` only takes the last term.
    static let barTakesTerm = Reading(rawValue: 1 << 13)
    /// `dx` is a product.
    static let dIsVariable = Reading(rawValue: 1 << 14)
    static let binomialIsVector = Reading(rawValue: 1 << 15)
    /// `\sin^{-1}x` is one over the sine.
    static let inverseIsReciprocal = Reading(rawValue: 1 << 16)
    static let eIsVariable = Reading(rawValue: 1 << 17)
    /// `P(x)` and `v(2)` are values of a function, not products.
    static let nameIsFunction = Reading(rawValue: 1 << 18)
    /// `[a, b]` and `\langle a, b\rangle` are a commutator or an inner product, not a vector.
    static let bracketIsProduct = Reading(rawValue: 1 << 19)
    /// Two entries in round brackets are "n choose k".
    static let vectorIsBinomial = Reading(rawValue: 1 << 20)
    /// `j` is the imaginary unit, as engineers write it.
    static let jIsImaginary = Reading(rawValue: 1 << 21)
    /// `y = \sqrt{x} x \geq 0` ends with a condition.
    static let conditionBehind = Reading(rawValue: 1 << 22)
    /// `\log` has base two.
    static let binaryLog = Reading(rawValue: 1 << 23)
    /// `x(2) = 6` is a product.
    static let valueIsFactor = Reading(rawValue: 1 << 24)
    /// `[xy]_{0}^{1}` runs over the other letter.
    static let otherBoundVariable = Reading(rawValue: 1 << 25)
    /// `I` is the identity matrix.
    static let iIsIdentity = Reading(rawValue: 1 << 26)

    /// `[x]` is the whole part of `x`.
    static let bracketIsFloor = Reading(rawValue: 1 << 27)

    /// The single choices in this set.
    var choices: [Reading] { (0..<28).map { Reading(rawValue: 1 << $0) }.filter(contains) }
}

/// What the rest of the page says about names.
struct NameContext: Equatable, Sendable {
    /// Letters that are functions, with the letter of their variable.
    var functions: [String: String] = [:]
    /// Letters that are variables although they usually mean something else, such as `i`.
    var variables: Set<String> = []
    /// Letters with square brackets behind them are functions: `x[n-1]`.
    var hasIndexBrackets = false
}

enum ParseFailure: Error, Equatable {
    /// The line stops in the middle, as in `2x+`.
    case incomplete
    /// Something this parser does not know. Guessing would accuse correct work.
    case unsupported
}

/// Recursive descent over the tokens of one expression. Every method throws on input it does not know.
struct ExpressionParser {
    private let tokens: [String]
    private var i: Int
    private var end: Int
    private let context: NameContext
    private let reading: Reading
    /// Choices that came up, whichever way they were made.
    private(set) var seen: Reading = []
    private var bars = 0
    private var bound: Set<String> = []
    /// Indices of the sums around this place.
    private var indices: Set<String> = []
    private var depth = 0

    private init(_ tokens: [String], _ range: Range<Int>, _ context: NameContext, _ reading: Reading) {
        (self.tokens, i, end, self.context, self.reading) = (tokens, range.lowerBound, range.upperBound, context, reading)
    }

    /// Whether this is the left side of a relation, where `v(t)` introduces a function.
    private var isLeft = false

    static func parse(_ tokens: [String], context: NameContext = .init(), reading: Reading = [], isLeft: Bool = false, seen: inout Reading) throws -> Expr {
        var parser = ExpressionParser(tokens, tokens.indices, context, reading)
        parser.isLeft = isLeft
        defer { seen.formUnion(parser.seen) }
        return try parser.all()
    }

    // MARK: Tokens

    private var next: String? { i < end ? tokens[i] : nil }
    private func peek(_ offset: Int) -> String? { i + offset < end ? tokens[i + offset] : nil }

    private mutating func take(_ token: String) -> Bool {
        guard next == token else { return false }
        i += 1
        return true
    }

    private mutating func expect(_ token: String) throws { if !take(token) { throw failure } }

    private var failure: ParseFailure { i >= end ? .incomplete : .unsupported }

    /// Notes a choice and tells which way it goes.
    private mutating func choose(_ choice: Reading) -> Bool {
        seen.insert(choice)
        return reading.contains(choice)
    }

    private mutating func all() throws -> Expr {
        guard i < end else { throw ParseFailure.incomplete }
        let result = try sum()
        guard i == end else { throw ParseFailure.unsupported }
        return result
    }

    /// Parses a part of the tokens on its own.
    private mutating func part(_ range: Range<Int>) throws -> Expr {
        guard !range.isEmpty else { throw ParseFailure.incomplete }
        let (outer, outerEnd, outerBars) = (i, end, bars)
        (i, end, bars) = (range.lowerBound, range.upperBound, 0)
        defer { (i, end, bars) = (outer, outerEnd, outerBars) }
        return try all()
    }

    /// The end of the bracket that opens at `start`.
    private func close(of start: Int) throws -> Int {
        var depth = 0, at = start
        while at < end {
            if Self.opening.contains(tokens[at]) || tokens[at].hasPrefix("\\begin{") { depth += 1 }
            if Self.closing.contains(tokens[at]) || tokens[at].hasPrefix("\\end{") { depth -= 1 }
            if depth == 0 { return at }
            at += 1
        }
        throw ParseFailure.incomplete
    }

    static let opening: Set<String> = ["{", "(", "[", "\\{", "\\lfloor", "\\lceil", "\\langle"]
    static let closing: Set<String> = ["}", ")", "]", "\\}", "\\rfloor", "\\rceil", "\\rangle"]

    /// The tokens of `{...}`, or the next one, and moves past them.
    private mutating func rawArgument() throws -> Range<Int> {
        guard let token = next else { throw ParseFailure.incomplete }
        if token == "{" {
            let last = try close(of: i)
            defer { i = last + 1 }
            return (i + 1)..<last
        }
        i += 1
        return (i - 1)..<i
    }

    // MARK: Names

    static let greek: Set<String> = [
        "\\alpha", "\\beta", "\\gamma", "\\delta", "\\epsilon", "\\zeta", "\\eta", "\\theta", "\\iota", "\\kappa", "\\lambda", "\\mu", "\\nu", "\\xi", "\\rho", "\\sigma", "\\tau", "\\upsilon", "\\phi", "\\chi", "\\psi",
        "\\omega", "\\Gamma", "\\Delta", "\\Theta", "\\Lambda", "\\Xi", "\\Sigma", "\\Upsilon", "\\Phi", "\\Psi", "\\Omega", "\\ell", "\\hbar", "\\Pi",
    ]
    static let decorated = ["\\vec{", "\\mathbf{", "\\hat{", "\\widehat{", "\\bar{", "\\tilde{", "\\widetilde{", "\\mathcal{", "\\mathfrak{", "\\mathscr{", "\\mathsf{", "\\mathrm{", "\\overrightarrow{", "\\primed{"]
    static let defaultFunctions: Set<String> = ["f", "g", "h", "F", "G"]
    /// Greek letters that are often functions.
    static let functionLetters: Set<String> = ["\\Pi", "\\Phi", "\\Psi", "\\Gamma", "\\psi", "\\phi", "\\chi", "\\zeta", "\\sigma", "\\delta", "\\Theta", "\\Lambda", "\\Xi", "\\pi", "\\Delta", "\\eta", "\\gamma"]
    /// Function names written letter by letter, longest first.
    private static let spelled: [Character: [[String]]] = Dictionary(
        grouping: ["arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "sin", "cos", "tan", "sec", "csc", "cot", "ln", "log", "exp", "lim"].map { $0.map(String.init) }, by: { $0[0].first! })
    private static let functions: [String: MathFunction] = {
        var result = Dictionary(uniqueKeysWithValues: MathFunction.allCases.map { ("\\" + $0.rawValue, $0) })
        for name in ["\\abs", "\\factorial", "\\conjugate"] { result[name] = nil }
        (result["\\asin"], result["\\acos"], result["\\atan"]) = (.arcsin, .arccos, .arctan)
        return result
    }()
    private static let otherStarts: Set<String> = [
        "\\frac", "\\sqrt", "\\pi", "\\infty", "\\int", "\\sum", "\\prod", "\\lim", "\\binom", "\\det", "\\max", "\\min", "\\gcd", "\\lcm", "\\angle", "\\dot", "\\ddot", "\\overline", "\\lfloor", "\\lceil", "\\langle", "\\|", "\\{",
        "(", "[", "{",
    ]

    static func isLetter(_ token: String) -> Bool { token.utf8.count == 1 && token.utf8.first.map { $0 >= 65 && $0 <= 90 || $0 >= 97 && $0 <= 122 } == true }
    static func isNumber(_ token: String) -> Bool { token.utf8.first.map { $0 >= 48 && $0 <= 57 || $0 == 46 } == true }
    static func isName(_ token: String) -> Bool { isLetter(token) || greek.contains(token) || isDecorated(token) }
    static func isDecorated(_ token: String) -> Bool { token.hasSuffix("}") && token.first == "\\" && decorated.contains(where: token.hasPrefix) }

    private var startsFactor: Bool {
        guard let next else { return false }
        if next == "|" { return bars == 0 && peek(1) != "_" && peek(1) != "^" }
        if Self.isNumber(next) || Self.isLetter(next) { return true }
        return Self.otherStarts.contains(next) || Self.greek.contains(next) || Self.functions[next] != nil || Self.isDecorated(next)
            || next.hasPrefix("\\begin{") && next.hasSuffix("matrix}") || next == "\\begin{array}" || next == "\\begin{cases}"
    }

    private var startsOperator: Bool {
        guard let next else { return false }
        return Self.functions[next] != nil || ["\\int", "\\sum", "\\prod", "\\lim", "\\det"].contains(next) || spelledFunction != nil
    }

    private var spelledFunction: [String]? {
        guard let next, let first = next.first, next.utf8.count == 1, let names = Self.spelled[first] else { return nil }
        return names.first { name in i + name.count <= end && name.indices.allSatisfy { tokens[i + $0] == name[$0] } }
    }

    // MARK: Sums

    private mutating func sum() throws -> Expr {
        depth += 1
        defer { depth -= 1 }
        guard depth < 60 else { throw ParseFailure.unsupported }
        var terms: [Expr] = []
        while true {
            var isNegative = false, sign: Expr?
            if take("-") { isNegative = true } else if take("\\pm") { sign = .plusMinus } else if take("\\mp") { sign = .negative(.plusMinus) }
            else if !take("+"), !terms.isEmpty { break }
            while next == "-" || next == "+" {
                if next == "-" { isNegative.toggle() }
                i += 1
            }
            var term = try product()
            if let sign { term = .product([sign] + term.factors) }
            terms.append(isNegative ? .negative(term) : term)
            // F(x)|_{a}^{b}
            while bars == 0, next == "|", peek(1) == "_" || peek(1) == "^" {
                i += 1
                if terms.count > 1, choose(.barTakesTerm) { terms.append(try evaluated(terms.removeLast())) } else { terms = [try evaluated(.total(terms))] }
            }
            guard let next, ["+", "-", "\\pm", "\\mp"].contains(next) else { break }
        }
        return .total(terms)
    }

    /// The bounds behind `F(x)|` or `[F(x)]`.
    private mutating func evaluated(_ inner: Expr, isBracket: Bool = false) throws -> Expr {
        let names = inner.variables.sorted()
        var from: Expr?, to: Expr?, name = inner.mainVariable ?? "x", isNamed = false
        while next == "_" || next == "^" {
            let isLower = next == "_"
            i += 1
            var range = try rawArgument()
            if range.count > 2, tokens[range.lowerBound + 1] == "=" {
                name = tokens[range.lowerBound]
                isNamed = true
                range = (range.lowerBound + 2)..<range.upperBound
            }
            if isLower { from = try part(range) } else { to = try part(range) }
        }
        // [A]_{jk} is an entry of a matrix.
        guard let from, to != nil || isNamed || !isBracket else { throw ParseFailure.unsupported }
        if !isNamed, name.contains("_") { throw ParseFailure.unsupported }
        if !isNamed, names.count > 1 {
            // [u u_{x}]_{0}^{L}: which letter the bounds belong to is not said.
            guard ["x", "t", "u", "\\theta", "z", "y", "s", "r"].contains(name), !names.contains(where: { $0.hasPrefix(name + "_{") }) else { throw ParseFailure.unsupported }
            if choose(.otherBoundVariable) { name = names.last { $0 != name }! }
        }
        return to.map { .evaluated(inner, by: name, from: from, to: $0) } ?? .evaluated(inner, by: name, from: nil, to: from)
    }

    // MARK: Products

    private mutating func product() throws -> Expr {
        var factors = [try signedFactor()]
        while true {
            if take("\\cdot") {
                factors.append(try signedFactor())
            } else if take("\\times") {
                let factor = try signedFactor()
                if let last = factors.last, last.isVector, factor.isVector { factors[factors.count - 1] = .cross(last, factor) } else { factors.append(factor) }
            } else if next == "/" || next == "\\div" || next == ":" {
                let isSlash = next == "/"
                i += 1
                var divisor = [try signedFactor()]
                // `1/2x` can mean two things.
                if isSlash, startsFactor, choose(.slashTakesProduct) { while startsFactor { divisor.append(try factor()) } }
                factors = [.quotient(.times(factors), .times(divisor))]
            } else if take("\\bmod") {
                factors = [.list(.mod, [.times(factors), try signedFactor()])]
            } else if try skipUnit() {
                continue
            } else if startsFactor {
                if let next, Self.isNumber(next), let last = factors.last, last.rational != nil { throw ParseFailure.unsupported }
                if next == "\\frac", factors.count == 1, let mixed = try mixedNumber(factors[0]) {
                    factors = [mixed]
                    continue
                }
                factors.append(try factor())
            } else {
                return .times(factors)
            }
        }
    }

    /// `2\frac{1}{3}`
    private mutating func mixedNumber(_ whole: Expr) throws -> Expr? {
        guard case .number(let value) = whole, value.isInteger, !value.isZero else { return nil }
        let start = i
        i += 1
        let top = try rawArgument(), bottom = try rawArgument()
        guard top.count == 1, bottom.count == 1, let t = Int(tokens[top.lowerBound]), let b = Int(tokens[bottom.lowerBound]), t > 0, t < b, !choose(.mixedNumberIsProduct) else {
            i = start
            return nil
        }
        return .sum([whole, .quotient(Expr(t), Expr(b))])
    }

    /// `\text{cm}`, `\text{m}/\text{s}^2`: a unit changes nothing about the number.
    private mutating func skipUnit() throws -> Bool {
        guard let token = next, token.first == "\"", Words.units.contains(String(token.dropFirst())) else { return false }
        i += 1
        if take("^") { _ = try rawArgument() }
        if next == "/", peek(1)?.first == "\"" { i += 1 }
        return true
    }

    private mutating func signedFactor() throws -> Expr {
        if take("-") { return .negative(try signedFactor()) }
        if take("+") { return try signedFactor() }
        if take("\\pm") { return .product([.plusMinus] + (try factor()).factors) }
        return try factor()
    }

    private mutating func factor() throws -> Expr {
        let isBracket = next == "(" || next == "["
        var base = try base()
        // (1, 2)^{T} is the column that (1, 2) already stands for.
        let isTuple = isBracket && base.isVector && tokens[i - 1] != "}"
        while true {
            if next == "^" {
                if let primes = takePrimes() {
                    guard let name = base.mainVariable, base.name == nil else { throw ParseFailure.unsupported }
                    base = .derivative(base, by: name, order: primes)
                    continue
                }
                i += 1
                let range = try rawArgument(), first = tokens[range.lowerBound..<range.upperBound].first
                // E_{n}^{(1)} and A^{(2)} are names, not powers.
                if range.count == 3, first == "(", tokens[range.lowerBound + 2] == ")", let name = base.name, Self.isNumber(tokens[range.lowerBound + 1]) || Self.isLetter(tokens[range.lowerBound + 1]) && (name.contains("_") || name.utf8.count == 1 && name.first!.isUppercase) {
                    base = .variable(name + "^{(\(tokens[range.lowerBound + 1]))}")
                    continue
                }
                if range.count == 1, first == "T" || first == "\\top", !isTuple, !base.isMatrixLike, base != .e, base.rational == nil, base.name != nil || tokens.contains(where: { $0.utf8.count == 1 && $0.first!.isUppercase && $0 != "T" }) || tokens.indices.dropLast(2).filter({ tokens[$0] == "^" && (tokens[$0 + 1] == "T" || tokens[$0 + 2] == "T") }).count > 1 {
                    // x^{T}Ax with a vector x
                    base = .transpose(base)
                    continue
                }
                if range.count == 1, first == "\\circ" || first == "\\degree" {
                    // \Delta G^{\circ} is a standard value, not an angle.
                    if let name = base.name, name.contains("_") || name.hasPrefix("\\Delta ") || name.utf8.count == 1 && name.first!.isUppercase && !["A", "B", "C"].contains(name) { base = .variable(name + "^{\\circ}") } else { base = .degrees(base) }
                }
                else if range.count == 1, first == "T" || first == "\\top", isTuple { continue }
                else if range.count == 1, first == "T" || first == "\\top", base.isMatrixLike { base = .transpose(base) }
                else { base = .power(base, try part(range)) }
            } else if take("!") {
                if next == "!" { throw ParseFailure.unsupported }
                base = .function(.factorial, base)
            } else if take("\\degree") || base.rational != nil && take("\\deg") {
                base = .degrees(base)
            } else if next == "\\%" || next == "%" {
                // Y\% is the name of a quantity.
                if base.name != nil { throw ParseFailure.unsupported }
                i += 1
                base = .quotient(base, .number(100))
            } else if next == "\\prime", let primes = takePrimes() {
                guard let name = base.mainVariable, base.name == nil else { throw ParseFailure.unsupported }
                base = .derivative(base, by: name, order: primes)
            } else {
                return base
            }
        }
    }

    /// `{...}` or a single symbol.
    private mutating func argument() throws -> Expr { try part(try rawArgument()) }

    /// Inside brackets a `|` opens again.
    private mutating func grouped(until close: String) throws -> Expr {
        let outer = bars
        bars = 0
        defer { bars = outer }
        if next == close || next == nil { throw ParseFailure.incomplete }
        let result = try sum()
        if next != close, next != ",", next != "\\choose", next != "\\over" { throw failure }
        return result
    }

    // MARK: Atoms

    private mutating func base() throws -> Expr {
        guard let token = next else { throw ParseFailure.incomplete }
        if Self.closing.contains(token) || token == "+" || token == "&" { throw ParseFailure.incomplete }
        if Self.isNumber(token) {
            i += 1
            return try number(token)
        }
        if let letters = spelledFunction {
            i += letters.count
            let name = "\\" + letters.joined()
            return name == "\\lim" ? try limit() : try call(Self.functions[name]!)
        }
        if let function = Self.functions[token] {
            i += 1
            return try call(function)
        }
        if Self.isName(token) { return try name() }
        i += 1
        switch token {
        case "(", "[", "{", "\\{":
            let close = token == "(" ? ")" : token == "[" ? "]" : token == "{" ? "}" : "\\}"
            if token == "(", let composed = try composition() { return composed }
            let inner = try grouped(until: close)
            if take("\\choose") {
                let lower = try grouped(until: close)
                try expect(close)
                return .binomial(inner, lower)
            }
            if take("\\over") {
                let lower = try grouped(until: close)
                try expect(close)
                return .quotient(inner, lower)
            }
            if next == ",", token == "(" || token == "[" {
                var parts = [inner]
                while take(",") { parts.append(try grouped(until: close)) }
                try expect(close)
                if token == "[", choose(.bracketIsProduct) { return .apply("[", primes: 0, parts) }
                return .matrix(parts.map { [$0] })
            }
            try expect(close)
            // \{\begin{matrix}n\\k\end{matrix}\} are Stirling numbers.
            if token == "\\{", case .matrix = inner { throw ParseFailure.unsupported }
            if token == "(", case .matrix(let rows) = inner, rows.count == 2, rows[0].count == 1, choose(.vectorIsBinomial) { return .binomial(rows[0][0], rows[1][0]) }
            if token != "{", next == "_" { return try evaluated(inner, isBracket: true) }
            if token == "[", inner.name != nil || inner.rational != nil, choose(.bracketIsFloor) { return .function(.floor, inner) }
            // [b Ab A^{2}b] are the columns of a matrix.
            if token == "[", depth == 1, i == tokens.count, tokens[0] == "[" || tokens[0] == "\\det", case .product(let all) = inner, all.count > 1, all.allSatisfy({ $0.name != nil || { if case .power(let a, _) = $0 { return a.name != nil } else { return false } }($0) }) { throw ParseFailure.unsupported }
            return inner
        case "|", "\\|":
            bars += token == "|" ? 1 : 0
            let result = try sum()
            bars -= token == "|" ? 1 : 0
            try expect(token)
            return .function(.abs, result)
        case "\\lfloor", "\\lceil":
            let inner = try grouped(until: token == "\\lfloor" ? "\\rfloor" : "\\rceil")
            try expect(token == "\\lfloor" ? "\\rfloor" : "\\rceil")
            return .function(token == "\\lfloor" ? .floor : .ceil, inner)
        case "\\langle":
            var parts = [try grouped(until: "\\rangle")]
            while take(",") { parts.append(try grouped(until: "\\rangle")) }
            try expect("\\rangle")
            guard parts.count > 1 else { throw ParseFailure.unsupported }
            return choose(.bracketIsProduct) ? .apply("\\langle", primes: 0, parts) : .matrix(parts.map { [$0] })
        case "\\frac": return try fraction()
        case "\\sqrt":
            var index = Expr.two
            if take("[") {
                index = try grouped(until: "]")
                try expect("]")
            }
            return .root(try argument(), index: index)
        case "\\binom":
            let top = try argument(), bottom = try argument()
            return choose(.binomialIsVector) ? .matrix([[top], [bottom]]) : .binomial(top, bottom)
        case "\\pi":
            // \pi(20) = 8 counts primes.
            if next == "(", let n = peek(1).flatMap({ Int($0) }), n > 1, peek(2) == ")", i == 1 || ["+", "-"].contains(tokens[i - 2]), i + 3 >= end || ["+", "-"].contains(tokens[i + 3]), choose(.nameIsFunction) {
                i += 1
                let argument = try grouped(until: ")")
                try expect(")")
                return .apply("\\pi", primes: 0, [argument])
            }
            return .pi
        case "\\infty": return .infinity
        case "\\int": return try integral()
        case "\\lim": return try limit()
        case "\\sum", "\\prod": return try series(isProduct: token == "\\prod")
        case "\\det": return .determinant(try operand())
        case "\\max", "\\min", "\\gcd", "\\lcm":
            guard let open = next, let close = ["(": ")", "\\{": "\\}", "[": "]"][open] else { throw failure }
            i += 1
            var parts = [try grouped(until: close)]
            while take(",") { parts.append(try grouped(until: close)) }
            try expect(close)
            return .list(ListFunction(rawValue: String(token.dropFirst()))!, parts)
        case "\\angle":
            var name = "\\angle "
            while let next, Self.isName(next) {
                name = Printer.join(name, next)
                i += 1
            }
            return .variable(name)
        case "\\dot", "\\ddot":
            guard case .variable(let name) = try argument() else { throw ParseFailure.unsupported }
            // \dot{x}(t) says once more what it depends on.
            if next == "(", peek(2) == ")", let x = peek(1), x == "t" || x == context.functions[name] {
                i += 3
                return .apply(name, primes: token == "\\dot" ? 1 : 2, [.variable(x)])
            }
            return .apply(name, primes: token == "\\dot" ? 1 : 2, [.variable("t")])
        case "\\overline":
            let range = try rawArgument()
            if tokens[range].allSatisfy(Self.isLetter), tokens[range] != ["i"] { return .variable("\\overline{\(tokens[range].joined())}") }
            return .function(.conjugate, try part(range))
        default:
            if token.hasPrefix("\\begin{") { return try environment(token) }
            throw ParseFailure.unsupported
        }
    }

    private func number(_ token: String) throws -> Expr {
        if token.hasSuffix(")"), let open = token.firstIndex(of: "(") {
            // 0.1(6) = 0.1 + 0.6/9
            let fixed = String(token[..<open]), period = token[token.index(after: open)...].dropLast()
            guard let start = Rational(decimal: fixed + (fixed.hasSuffix(".") ? "0" : "")), let repeated = Rational(decimal: String(period)),
                  let point = fixed.firstIndex(of: ".") else { throw ParseFailure.unsupported }
            let places = fixed.distance(from: point, to: fixed.endIndex) - 1
            guard let nines = Rational(10).raised(to: period.count), let shift = Rational(10).raised(to: places) else { throw ParseFailure.unsupported }
            return .number(start + repeated.divided(by: (nines - .one) * shift)!)
        }
        guard let value = Rational(decimal: token) else { throw ParseFailure.unsupported }
        guard let point = token.firstIndex(of: ".") else { return .number(value) }
        return .decimal(value, places: token.distance(from: point, to: token.endIndex) - 1)
    }

    private mutating func name() throws -> Expr {
        let letter = tokens[i], start = i
        if letter == "d", let differential = try differential() { return differential }
        i += 1
        // D_{x}x^{2}
        if letter == "D", next == "_", i + 3 < end, tokens[i + 1] == "{", ["x", "t", "y", "z", "u"].contains(tokens[i + 2]), tokens[i + 3] == "}", i + 4 < end, tokens[i + 4] == "(" || tokens[i + 4] == "[" || tokens[i + 4].first == "\\" && !Self.closing.contains(tokens[i + 4]) || Self.isLetter(tokens[i + 4]) || Self.isNumber(tokens[i + 4]) {
            let x = tokens[i + 2]
            i += 4
            return .derivative(try product(), by: x, order: 1)
        }
        // O(h^{2}) stands for whatever is left out.
        if letter == "O" || letter == "o" && start > 0, next == "(" { throw ParseFailure.unsupported }
        var name = letter
        // \Delta x is one quantity.
        if letter == "\\Delta", let next, Self.isLetter(next) || Self.greek.contains(next) || Self.isDecorated(next) {
            name = "\\Delta " + next
            i += 1
        }
        if next == "_" {
            i += 1
            let range = try rawArgument()
            guard !range.isEmpty else { throw ParseFailure.incomplete }
            guard tokens[range].allSatisfy({ Self.isName($0) || Self.isNumber($0) || $0 == "," || $0 == "+" || $0 == "-" || $0.first == "\"" || $0 == "\\infty" }) else { throw ParseFailure.unsupported }
            // a_{i} in a sum over i is another number every time.
            if !indices.isDisjoint(with: tokens[range]) { return .apply(name + "_", primes: 0, [try part(range)]) }
            name += "_{" + tokens[range].reduce("") { Printer.join($0, $1.first == "\"" ? "\\text{\($1.dropFirst())}" : $1) } + "}"
        }
        let primes = takePrimes() ?? 0
        let isKnown = context.functions[name] != nil
        // y[0] = 1, E[X^{2}]
        let isWhole = next == "[" ? try close(of: i) == end - 1 && isLeft && start == 0 : false
        if next == "[", isWhole || isKnown || context.hasIndexBrackets || primes > 0 || ["E", "P"].contains(letter) && !choose(.nameIsFactor) {
            i += 1
            var arguments = [try grouped(until: "]")]
            while take(",") { arguments.append(try grouped(until: "]")) }
            try expect("]")
            return .apply(name + "[", primes: primes, arguments)
        }
        if next == "(" {
            let last = try close(of: i), inside = tokens[(i + 1)..<last]
            // `f(x)` alone on the left introduces f.
            let isDefinition = isLeft && start == 0 && last == end - 1 && inside.allSatisfy { Self.isName($0) || $0 == "," }
            let isSeveral = inside.contains(",") && !inside.contains("(")
            let isPlain = inside.count == 1 && inside.first != name && (Self.isLetter(inside.first!) || Self.isNumber(inside.first!))
            // `y(0) = 1` on the left is a value of y, or in rare cases a product.
            let isValue = isLeft && start == 0 && last == end - 1 && !isDefinition && !isSeveral && inside.allSatisfy { Self.isNumber($0) || $0 == "-" || $0 == "/" || $0 == "\\pi" || $0 == "\\infty" || $0 == "\\frac" || $0 == "{" || $0 == "}" }
            let isFunction = primes > 0 || isKnown || isDefinition || isValue && !choose(.valueIsFactor)
                || (Self.defaultFunctions.contains(letter) || isSeveral ? !choose(.nameIsFactor) : (isPlain || letter.first!.isUppercase && !Self.isNumber(inside.first ?? "") || Self.functionLetters.contains(letter)) && choose(.nameIsFunction))
            if isFunction {
                i += 1
                var arguments = [try grouped(until: ")")]
                while take(",") { arguments.append(try grouped(until: ")")) }
                try expect(")")
                return .apply(name, primes: primes, arguments)
            }
        }
        // `f^{-1}(x)`
        if next == "^", isKnown || Self.defaultFunctions.contains(letter), i + 5 < end, tokens[(i + 1)...(i + 5)] == ["{", "-", "1", "}", "("] {
            i += 6
            let argument = try grouped(until: ")")
            try expect(")")
            return .apply(name + "^{-1}", primes: 0, [argument])
        }
        if primes > 0 { return .apply(name, primes: primes, [.variable(context.functions[name] ?? "x")]) }
        if name == "e", !context.variables.contains("e"), !bound.contains("e") { return .e }
        if name == "i", !context.variables.contains("i"), !bound.contains("i") {
            // Next to other letters it may be a current or an index.
            let hasOthers = tokens.contains { Self.isLetter($0) && !["i", "e", "z", "w"].contains($0) }
            if !hasOthers || !choose(.iIsVariable) { return .i }
        }
        if name == "I", tokens.contains(where: { $0 != "I" && $0.utf8.count == 1 && $0.first!.isUppercase }), choose(.iIsIdentity) { return .one }
        if name == "j", !context.variables.contains("j"), !bound.contains("j"), !tokens.contains("i"), choose(.jIsImaginary) { return .i }
        return .variable(name)
    }

    /// `dy/dx`, or a `dx` that stands on its own.
    private mutating func differential() throws -> Expr? {
        guard let first = peek(1) else { return nil }
        // d/dx f, dy/dx
        for hasName in [false, true] where peek(hasName ? 2 : 1) == "/" && peek(hasName ? 3 : 2) == "d" {
            guard let by = peek(hasName ? 4 : 3), Self.isName(by), !hasName || Self.isName(first) else { continue }
            i += hasName ? 5 : 4
            if hasName { return .apply(first, primes: 1, [.variable(by)]) }
            return .derivative(try scope(of: by), by: by, order: 1)
        }
        if first == "\\ln" || first == "\\log" { throw ParseFailure.unsupported }
        guard Self.isName(first), first != "d", !choose(.dIsVariable) else { return nil }
        i += 2
        return .variable("d" + first)
    }

    /// `'`, `^{\prime}`, `^{\prime\prime}`, `^{(4)}` behind a function.
    private mutating func takePrimes() -> Int? {
        var count = 0
        while true {
            if take("\\prime") { count += 1; continue }
            guard next == "^" else { break }
            var at = i + 1
            let isGroup = at < end && tokens[at] == "{"
            if isGroup { at += 1 }
            if isGroup, count == 0, at + 3 < end, tokens[at] == "(", let order = Int(tokens[at + 1]), order < 10, tokens[at + 2] == ")", tokens[at + 3] == "}" {
                // `x^{(4)}` is a power, `f^{(4)}(x)` is not.
                guard at + 4 < end, tokens[at + 4] == "(" else { break }
                i = at + 4
                return order
            }
            var found = 0
            while at < end, tokens[at] == "\\prime" {
                at += 1
                found += 1
                if !isGroup { break }
            }
            guard found > 0, !isGroup || at < end && tokens[at] == "}" else { break }
            i = isGroup ? at + 1 : at
            count += found
        }
        return count > 0 ? count : nil
    }

    /// `(f\circ g)(x)`
    private mutating func composition() throws -> Expr? {
        // (f+g)(x), (fg)(x)
        let isJoined = peek(2) == ")" && peek(3) == "("
        if let f = next, let sign = isJoined ? "" : peek(1), let g = peek(isJoined ? 1 : 2), isJoined || peek(3) == ")" && peek(4) == "(", ["", "+", "-", "\\cdot", "/"].contains(sign), [f, g].allSatisfy({ context.functions[$0] != nil || Self.defaultFunctions.contains($0) }) {
            // f*g may be a convolution.
            if sign == "\\cdot", context.functions[f] == nil || context.functions[g] == nil { throw ParseFailure.unsupported }
            i += isJoined ? 4 : 5
            let argument = try grouped(until: ")")
            try expect(")")
            let (a, b) = (Expr.apply(f, primes: 0, [argument]), Expr.apply(g, primes: 0, [argument]))
            return sign == "+" ? .sum([a, b]) : sign == "-" ? .sum([a, .negative(b)]) : sign == "/" ? .quotient(a, b) : .product([a, b])
        }
        guard let f = next, let g = peek(2), peek(1) == "\\circ", peek(3) == ")", peek(4) == "(", Self.isLetter(f), Self.isLetter(g) else { return nil }
        i += 5
        let argument = try grouped(until: ")")
        try expect(")")
        return .apply(f, primes: 0, [.apply(g, primes: 0, [argument])])
    }

    // MARK: Functions

    private mutating func call(_ function: MathFunction) throws -> Expr {
        var exponent: Expr?, base: Expr?, name = function
        while next == "^" || next == "_" {
            if take("^") { exponent = try argument() } else if take("_") { base = try argument() }
        }
        if base != nil, function != .log && function != .ln { throw ParseFailure.unsupported }
        if exponent?.int == -1, function.isTrigonometric || [.sinh, .cosh, .tanh].contains(function), !choose(.inverseIsReciprocal) {
            name = [.sin: .arcsin, .cos: .arccos, .tan: .arctan, .sec: .arcsec, .csc: .arccsc, .cot: .arccot, .sinh: .arsinh, .cosh: .arcosh, .tanh: .artanh][function]!
            exponent = nil
        }
        if function == .log, base == nil {
            if choose(.naturalLog) { name = .ln } else if choose(.binaryLog) { base = .two }
        }
        var inner = try operand()
        if next == "/", choose(.slashInsideFunction) {
            i += 1
            inner = .quotient(inner, try factor())
        }
        var result = Expr.function(name, inner)
        if let base { result = base == .e ? .function(.ln, inner) : .log(base: base, inner) }
        return exponent.map { .power(result, $0) } ?? result
    }

    /// What a function is applied to: brackets, or the factors right behind it.
    private mutating func operand() throws -> Expr {
        guard let first = next else { throw ParseFailure.incomplete }
        if ["(", "[", "{", "\\{"].contains(first) || first == "|" && bars == 0 {
            var inner = try base()
            if next == "^", peek(1) == "\\circ" || peek(1) == "{" && peek(2) == "\\circ" || next == "\\degree" {
                i += 1
                _ = try rawArgument()
                return .degrees(inner)
            }
            if next == "^", choose(.powerInsideFunction) {
                i += 1
                inner = .power(inner, try argument())
            }
            return inner
        }
        if take("-") { return .negative(try operand()) }
        if startsOperator { return try factor() }
        var factors: [Expr] = [], sawVariable = false
        while startsFactor, !startsOperator || factors.isEmpty {
            if let next, sawVariable {
                guard Self.isName(next), next != "e", next != "d" || peek(1).map(Self.isName) != true else {
                    guard choose(.functionTakesAll) else { break }
                    factors.append(try factor())
                    continue
                }
                if choose(.functionTakesFirst) { break }
            }
            if let next, factors.count > 0, Self.isNumber(next) { break }
            let isName = next.map(Self.isName) ?? false
            let factor = try factor()
            factors.append(factor)
            if !factor.variables.isEmpty {
                if !isName, startsFactor {
                    guard choose(.functionTakesAll) else { break }
                }
                sawVariable = true
            }
        }
        guard !factors.isEmpty else { throw failure }
        return .times(factors)
    }

    // MARK: Fractions and derivatives

    private mutating func fraction() throws -> Expr {
        let start = i
        if let result = try derivativeFraction() {
            // \frac{\partial f}{\partial x}(x,y)
            if next == "(", tokens[i..<(try close(of: i))].contains(",") { throw ParseFailure.unsupported }
            return result
        }
        i = start
        // \frac{d\ln k}{d(1/T)}
        if next == "{", peek(1) == "d" || peek(1) == "\\partial", let last = try? close(of: i), last + 3 < end, tokens[last + 2] == "d" || tokens[last + 2] == "\\partial", !Self.isName(tokens[last + 3]) { throw ParseFailure.unsupported }
        let top = try argument()
        guard next != nil else { throw ParseFailure.incomplete }
        return .quotient(top, try argument())
    }

    /// `\frac{d}{dx}`, `\frac{dy}{dx}`, `\frac{d^{2}y}{dx^{2}}`, `\frac{\partial f}{\partial x}`, `\frac{d(x^{2})}{dx}`
    private mutating func derivativeFraction() throws -> Expr? {
        func isD(_ at: Int) -> Bool { at < end && (tokens[at] == "d" || tokens[at] == "\\partial") }
        guard next == "{" else { return nil }
        let top = try rawArgument()
        guard next == "{" else { return nil }
        let bottom = try rawArgument()
        guard !top.isEmpty, bottom.count >= 2, isD(top.lowerBound), isD(bottom.lowerBound) else { return nil }

        /// `^{n}` at a place, and how many tokens it takes.
        func order(_ at: Int, _ limit: Int) -> (Int, Int) {
            guard at + 1 < limit, tokens[at] == "^" else { return (1, 0) }
            if tokens[at + 1] == "{", at + 3 < limit, let n = Int(tokens[at + 2]), tokens[at + 3] == "}" { return (n, 4) }
            return Int(tokens[at + 1]).map { ($0, 2) } ?? (1, 0)
        }
        // The variables below, as in \partial x\partial y.
        var names: [(name: String, order: Int)] = [], at = bottom.lowerBound
        while at < bottom.upperBound {
            guard isD(at), at + 1 < bottom.upperBound, Self.isName(tokens[at + 1]) else { return nil }
            let (n, length) = order(at + 2, bottom.upperBound)
            names.append((tokens[at + 1], n))
            at += 2 + length
        }
        let (total, length) = order(top.lowerBound + 1, top.upperBound)
        guard total == names.reduce(0, { $0 + $1.order }), total < 10 else { return nil }
        let rest = (top.lowerBound + 1 + length)..<top.upperBound
        func wrap(_ body: Expr) -> Expr { names.reversed().reduce(body) { .derivative($0, by: $1.name, order: $1.order) } }
        if rest.isEmpty {
            guard next != nil else { throw ParseFailure.incomplete }
            return wrap(try scope(of: names[0].name))
        }
        let body = try part(rest)
        if case .variable(let name) = body, names.count == 1, tokens[top.lowerBound] == "d" || context.functions[name] != nil {
            // \frac{dy}{dx}(2) is the slope at 2, unlike \frac{dy}{dx}(x+1).
            return .apply(name, primes: names[0].order, [.variable(names[0].name)])
        }
        return wrap(body)
    }

    /// What an operator such as `\frac{d}{dx}` or `\lim` reaches over: a product, or the whole sum if the variable goes on after it.
    private mutating func scope(of name: String) throws -> Expr {
        let first = next, outer = end
        defer { end = outer }
        // \sum nz^{-n}\cdot z may stop at the point.
        var ahead = i, open = 0
        while ahead < end, open >= 0, open > 0 || !["+", "-"].contains(tokens[ahead]) {
            if open == 0, tokens[ahead] == "\\cdot", ahead > i {
                if choose(.otherOperatorScope) { end = ahead }
                break
            }
            if Self.opening.contains(tokens[ahead]) { open += 1 } else if Self.closing.contains(tokens[ahead]) { open -= 1 }
            ahead += 1
        }
        let start = i, body = try product()
        guard next == "+" || next == "-" else { return body }
        // Look for the variable before another operator of the same kind.
        var at = i, depth = 0, goesOn = false
        scan: while at < end {
            let token = tokens[at]
            if Self.opening.contains(token) { depth += 1 }
            if Self.closing.contains(token) { depth -= 1 }
            if depth < 0 || ["\\lim", "\\sum", "\\prod", "\\int"].contains(token) { break }
            if token == "\\frac", at + 2 < end, tokens[at + 1] == "{", tokens[at + 2] == "d" || tokens[at + 2] == "\\partial" { break scan }
            if token == name {
                goesOn = true
                break
            }
            at += 1
        }
        let isBracketed = first == "(" || first == "["
        guard choose(.otherOperatorScope) != (goesOn && !isBracketed) else { return body }
        i = start
        return try sum()
    }

    // MARK: Integrals, limits, sums

    private mutating func integral() throws -> Expr {
        var from: Expr?, to: Expr?
        while next == "_" || next == "^" {
            if take("_") { from = try argument() } else if take("^") { to = try argument() }
        }
        guard (from == nil) == (to == nil) else { throw ParseFailure.unsupported }
        guard next != nil else { throw ParseFailure.incomplete }
        func isDifferential(_ at: Int, _ limit: Int) -> Bool { tokens[at] == "d" && at + 1 < limit && Self.isName(tokens[at + 1]) && tokens[at + 1] != "d" }

        // The integrand ends at the `d` that is followed by a letter. An integral inside has its own.
        var depth = 0, inner = 0, at = i, stop: Int?, limit = end
        while at < end {
            let token = tokens[at]
            if Self.opening.contains(token) { depth += 1 }
            if Self.closing.contains(token) { depth -= 1 }
            if depth < 0 { limit = at; break }
            if depth == 0 {
                if token == "\\int" { inner += 1 }
                // d^{3}x is a volume.
                if token == "d", at + 1 < end, tokens[at + 1] == "^" { throw ParseFailure.unsupported }
                if isDifferential(at, end) {
                    if inner == 0 { stop = at; break }
                    inner -= 1
                }
            }
            at += 1
        }
        if let stop {
            let name = tokens[stop + 1], outerBound = bound
            bound.insert(name)
            defer { bound = outerBound }
            var body = Expr.one
            if stop > i { body = try part(i..<stop) }
            i = stop + 2
            // \int f\,d\theta\,d\phi is a double integral.
            if next == "^" || next == "_" || next == "d" && peek(1).map(Self.isName) == true { throw ParseFailure.unsupported }
            // \int_{1}^{2} dS goes from one state to another.
            if body == .one, name.first!.isUppercase { throw ParseFailure.unsupported }
            // \int dx\,f(x)
            if body == .one, startsFactor { body = try product() }
            return .integral(body, by: name, from: from, to: to)
        }
        // \int\frac{dx}{x}: the differential is part of a numerator.
        var start = i
        while start < limit, tokens[start] != "\\frac" { start += 1 }
        while start < limit, start + 1 < limit, tokens[start + 1] == "{" {
            let last = try close(of: start + 1)
            if let d = (start + 2..<max(start + 2, last)).first(where: { isDifferential($0, last) }) {
                let name = tokens[d + 1]
                var changed = Array(tokens[i..<limit])
                let offset = d - i
                changed.replaceSubrange(offset...(offset + 1), with: last - start == 4 ? ["1"] : [])
                var parser = ExpressionParser(changed, changed.indices, context, reading)
                parser.bound = bound.union([name])
                let body = try parser.product()
                seen.formUnion(parser.seen)
                i = limit - (parser.end - parser.i)
                return .integral(body, by: name, from: from, to: to)
            }
            start = last
            while start < limit, tokens[start] != "\\frac" { start += 1 }
        }
        // The `dx` was forgotten.
        let body = try sum()
        guard body.variables.count == 1, let name = body.variables.first, ["x", "y", "z", "t", "u", "v", "s", "r", "\\theta"].contains(name) else { throw ParseFailure.unsupported }
        return .integral(body, by: name, from: from, to: to)
    }

    private mutating func limit() throws -> Expr {
        guard take("_") else { throw failure }
        let range = try rawArgument()
        guard let arrow = tokens[range].firstIndex(of: "\\rightarrow"), arrow > range.lowerBound else { throw ParseFailure.unsupported }
        let name = tokens[range.lowerBound..<arrow].joined()
        guard Self.isName(tokens[range.lowerBound]), arrow == range.lowerBound + 1 else { throw ParseFailure.unsupported }
        var target = Array(tokens[(arrow + 1)..<range.upperBound]), side = 0
        for (sign, value) in [("+", 1), ("-", -1)] {
            for ending in [["^", "{", sign, "}"], ["^", sign], [sign]] where side == 0 && target.count > ending.count && target.suffix(ending.count).elementsEqual(ending) {
                target.removeLast(ending.count)
                side = value
            }
        }
        var inner: Reading = []
        let to = try ExpressionParser.parse(target, context: context, reading: reading, seen: &inner)
        guard next != nil else { throw ParseFailure.incomplete }
        return .limit(try scope(of: name), by: name, to: to, side: side)
    }

    private mutating func series(isProduct: Bool) throws -> Expr {
        var lower: Range<Int>?, upper: Range<Int>?
        while next == "_" || next == "^" {
            if take("_") { lower = try rawArgument() } else if take("^") { upper = try rawArgument() }
        }
        guard let lower, let upper else { throw next == nil ? ParseFailure.incomplete : .unsupported }
        guard lower.count >= 3, Self.isName(tokens[lower.lowerBound]), tokens[lower.lowerBound + 1] == "=" else { throw ParseFailure.unsupported }
        let name = tokens[lower.lowerBound]
        let from = try part((lower.lowerBound + 2)..<lower.upperBound), to = try part(upper)
        let outer = (bound, indices)
        bound.insert(name)
        indices.insert(name)
        defer { (bound, indices) = outer }
        guard next != nil else { throw ParseFailure.incomplete }
        return .series(try scope(of: name), by: name, from: from, to: to, isProduct: isProduct)
    }

    // MARK: Matrices

    private mutating func environment(_ begin: String) throws -> Expr {
        let name = String(begin.dropFirst("\\begin{".count).dropLast())
        guard name.hasSuffix("matrix") || name == "array" || name == "cases" else { throw ParseFailure.unsupported }
        let last = try close(of: i - 1)
        var rows: [[Range<Int>]] = [[]], start = i, depth = 0
        for at in i...last {
            let token = tokens[at]
            if at == last || depth == 0 && (token == "&" || token == "\\\\") {
                rows[rows.count - 1].append(start..<at)
                start = at + 1
                if token == "\\\\", at != last { rows.append([]) }
            }
            if Self.opening.contains(token) || token.hasPrefix("\\begin{") { depth += 1 }
            if Self.closing.contains(token) || token.hasPrefix("\\end{") { depth -= 1 }
        }
        if rows.last?.allSatisfy(\.isEmpty) == true { rows.removeLast() }
        i = last + 1
        guard let width = rows.first?.count, rows.count <= 12, width <= 12 else { throw ParseFailure.unsupported }
        if name == "cases" { return .piecewise(try rows.map { try piece($0) }) }
        guard rows.allSatisfy({ $0.count == width }) else { throw ParseFailure.unsupported }
        let result = Expr.matrix(try rows.map { try $0.map { try part($0) } })
        return name == "vmatrix" ? .determinant(result) : result
    }

    private mutating func piece(_ cells: [Range<Int>]) throws -> Expr.Piece {
        guard cells.count == 2 || cells.count == 1 else { throw ParseFailure.unsupported }
        var value = cells[0]
        while value.count > 1, tokens[value.upperBound - 1] == "," { value = value.lowerBound..<(value.upperBound - 1) }
        let result = try part(value)
        guard cells.count == 2, tokens[cells[1]].first != "\"otherwise" else { return .init(value: result, sides: [], relations: []) }
        var sides: [Expr] = [], relations: [Relation] = [], start = cells[1].lowerBound
        if tokens[cells[1]].first?.first == "\"" { start += 1 }
        for at in start...cells[1].upperBound {
            let relation = at < cells[1].upperBound ? Relation(rawValue: tokens[at]) : nil
            guard at == cells[1].upperBound || relation != nil else { continue }
            sides.append(try part(start..<at))
            if let relation { relations.append(relation) }
            start = at + 1
        }
        guard !relations.isEmpty else { throw ParseFailure.unsupported }
        return .init(value: result, sides: sides, relations: relations)
    }
}

extension Expr {
    /// The variable that an expression is about, if it is clear.
    var mainVariable: String? {
        let names = variables
        if names.count <= 1 { return names.first }
        return ["x", "t", "u", "\\theta", "z", "y", "s", "r"].first(where: names.contains) ?? names.sorted().first
    }

    var isVector: Bool {
        switch self {
        case .matrix(let rows): return rows.allSatisfy { $0.count == 1 } && rows.count > 1
        case .variable(let name): return name.hasPrefix("\\vec{") || name.hasPrefix("\\mathbf{")
        case .cross: return true
        case .sum(let all): return all.allSatisfy(\.isVector)
        case .negative(let a): return a.isVector
        case .product(let all): return all.filter(\.isVector).count == 1
        default: return false
        }
    }

    /// A matrix, or a capital letter that may stand for one.
    var isMatrixLike: Bool {
        switch self {
        case .matrix: return true
        case .variable(let name): return isVector || name.utf8.count == 1 && name.first!.isUppercase || name.hasPrefix("\\mathbf{")
        case .product(let all), .sum(let all): return all.contains(where: \.isMatrixLike)
        case .transpose, .cross: return true
        case .power(let a, _): return a.isMatrixLike
        default: return false
        }
    }
}
