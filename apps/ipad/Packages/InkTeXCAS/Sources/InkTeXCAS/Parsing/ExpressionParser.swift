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
    /// `3,5` is three and a half, not three and five.
    static let commaInNumber = Reading(rawValue: 1 << 9)
    static let iIsVariable = Reading(rawValue: 1 << 10)
    /// `(2)` behind an equation is its number.
    static let labelAtEnd = Reading(rawValue: 1 << 11)
    /// `(a)` or `(1)` in front is the number of the question, but `2.` is a factor.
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
    /// `3,5` is three and five.
    static let commaIsList = Reading(rawValue: 1 << 28)
    /// `1,600` is sixteen hundred although other commas are decimal.
    static let commaIsThousands = Reading(rawValue: 1 << 29)
    /// `1.600` is sixteen hundred.
    static let pointIsThousands = Reading(rawValue: 1 << 30)
    /// `2.y` and `(2)y` are twice `y`, not question 2.
    static let labelIsFactor = Reading(rawValue: 1 << 31)
    /// `2x = 8 : 2` ends with a note of what comes next: divide by 2.
    static let noteAtEnd = Reading(rawValue: 1 << 32)
    /// `2x + 3 = 11 \quad - 3` goes on behind the gap.
    static let gapIsNothing = Reading(rawValue: 1 << 33)
    /// `3\frac{4}{3}` is three and four thirds.
    static let improperIsMixed = Reading(rawValue: 1 << 34)
    /// `x = 2: 3\cdot 2+1 = 7` puts 2 in; nothing is divided.
    static let colonIsPunctuation = Reading(rawValue: 1 << 37)
    /// `3\cdot 4:3\cdot 5` and `6\cdot 10^{8}:3\cdot 10^{2}` divide one product by the other.
    static let colonTakesProduct = Reading(rawValue: 1 << 35)
    /// `x^{2}:2(x+1)` divides by 2 only.
    static let divisorIsNumber = Reading(rawValue: 1 << 36)
    /// `k/mx` is `x` times `k/m`.
    static let divisorIsLetter = Reading(rawValue: 1 << 48)
    /// `3.4 = 12` has a low dot for "times".
    static let pointIsTimes = Reading(rawValue: 1 << 38)
    /// `3+5\bmod 7` is three more than `5\bmod 7`.
    static let remainderOfTerm = Reading(rawValue: 1 << 39)

    /// `5m` is a product although it looks like a length.
    static let unitIsProduct = Reading(rawValue: 1 << 40)
    /// `5m` is a length although it could be a product.
    static let letterIsUnit = Reading(rawValue: 1 << 41)
    /// `4!` at the end is only said with emphasis.
    static let factorialIsMark = Reading(rawValue: 1 << 45)
    /// `60^{0}` is an angle: the recogniser took the small circle for a zero.
    static let zeroIsDegree = Reading(rawValue: 1 << 46)
    /// The `1` of `1.2x = 60` is the number of an exercise.
    static let decimalIsLabel = Reading(rawValue: 1 << 47)
    /// `\ln 2 x` is `x` times `\ln 2`.
    static let logOfNumber = Reading(rawValue: 1 << 50)
    /// `f^{2}(x)` is `f(f(x))`, not the square of `f(x)`.
    static let powerIsRepeated = Reading(rawValue: 1 << 51)
    /// `\frac{dy}{dx}x^{2}` is a product, not the derivative of `x^{2}`.
    static let rateIsFactor = Reading(rawValue: 1 << 52)
    /// `\frac{dy}{dx}x^{2}` is the derivative of `x^{2}` although there is a `y` on the page.
    static let rateIsOperator = Reading(rawValue: 1 << 53)
    /// `x = 2/3` names the two solutions 2 and 3.
    static let slashIsOr = Reading(rawValue: 1 << 49)
    /// Everything counts in metres, kilograms and seconds; in kilometres and hours; in centimetres, grams and minutes.
    static let unitsInSI = Reading(rawValue: 1 << 42), unitsOfDay = Reading(rawValue: 1 << 43), unitsSmall = Reading(rawValue: 1 << 44)
    static let aboutUnits: Reading = [.unitIsProduct, .letterIsUnit, .unitsInSI, .unitsOfDay, .unitsSmall]

    /// The single choices in this set.
    var choices: [Reading] {
        var result: [Reading] = [], rest = rawValue
        while rest != 0 {
            result.append(Reading(rawValue: rest & -rest))
            rest &= rest - 1
        }
        return result
    }
}

/// What the rest of the page says about names.
struct NameContext: Equatable, Sendable {
    /// Letters that are functions, with the letter of their variable.
    var functions: [String: String] = [:]
    /// Letters that are variables although they usually mean something else, such as `i`.
    var variables: Set<String> = []
    /// Functions of several letters, and those letters: they have partial derivatives and a gradient.
    var several: [String: [String]] = [:]
    /// Letters that depend on another one, such as `y` next to `y'`: `y(0)` is a value of theirs, not a product.
    var dependent: Set<String> = []
    /// The letter of the integral that the page works on, for the bounds of `[F(x)]_{a}^{b}`.
    var integrated: String?
    /// Letters by which something is differentiated: behind another letter, `(t)` is no factor.
    var independent: Set<String> = []
    /// Letters for numbers that are looked for: `A(x+2)` with partial fractions, `C(x+1)` in a solution.
    var numbers: Set<String> = []
    /// `z = x+iy` stands on the page, so `i` is no index.
    var hasImaginary = false
    /// `j\omega` stands in the line, so `j` is the imaginary unit.
    var hasEngineersUnit = false
    /// `e` has been the base of a power.
    var hasEuler = false
    /// `C` or `C_{1}` is a constant or a point of the page, so `C_{3}^{2}` may be its square.
    var hasConstants = false
    /// Letters with square brackets behind them are functions: `x[n-1]`.
    var hasIndexBrackets = false
    /// The number of the last equation that has one: `(1)`, `(2)`.
    var number = 0
    /// What the equations of the page are called: `A`, `g`
    var equations: Set<String> = []
    /// Several letters have a d in front, so it is no letter of its own: `2x\,dx+2y\,dy`.
    var hasDifferentials = false
    /// `\nabla` or an arrow stands in the line, so a column is a vector and no binomial coefficient.
    var hasVectors = false
    /// Letters that stand for matrices or vectors.
    var matrices: Set<String> = []
    /// Letters that stand for columns with three entries, so that `u\times v` is their cross product.
    var columns: Set<String> = []
    /// The line starts with `\nabla`: `\langle 2x, 2y\rangle` holds the parts of the gradient.
    var isGradient = false
    /// The line above is an inequality, so `(1, 3)` is an interval and not a point.
    var expectsInterval = false
    /// The line above is an equation, so `-3` or `:2` on its own says what is done with it.
    var hasEquation = false
    /// Commas are decimal points on this page.
    var hasDecimalComma = false
    /// There were letters on the page, so `2\frac{1}{3}` may come from a product.
    var hasLetters = false
    /// The line above has a `\pm`, so `= 2,3` may be two values.
    var hasTwoValues = false
    /// The line above is a linear equation, so `x = 1,2` is one number.
    var hasOneValue = false
    /// What the line above divides by: `17:5` and `= 3 R 2` below.
    var divisor: String?
    /// `\binom` stands for vectors.
    var hasColumns = false
    /// As numbers, all of them would be zero.
    var hasOnlyColumns = false
    /// Letters behind numbers may be units: `5cm`.
    var readsUnits = false
    var units = PageUnits()
    /// The line above ends in a calculation without letters.
    var isCalculation = false
    /// The letters of the lines above and the formulas of some of them, for a line with `\frac{dy}{dx}`.
    var letters: Set<String> = [], formulas: [String: Expr] = [:]
}

enum ParseFailure: Error, Equatable {
    /// The line stops in the middle, as in `2x+`.
    case incomplete
    /// Something this parser does not know. Guessing would accuse correct work.
    case unsupported
    /// Only words, such as `\text{expand}`, or the label of the next exercise.
    case remark(isLabel: Bool)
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
    /// Inside of `\|\ldots\|`
    private var isNorm = false
    private var bound: Set<String> = []
    /// Indices of the sums around this place.
    private var indices: Set<String> = []
    /// Those that belong to a sum or product, not to a limit.
    private var counters: Set<String> = []
    private var depth = 0
    /// How many factors stand inside of each other here.
    private var level = 0

    private init(_ tokens: [String], _ range: Range<Int>, _ context: NameContext, _ reading: Reading) {
        (self.tokens, i, end, self.context, self.reading) = (tokens, range.lowerBound, range.upperBound, context, reading)
    }

    /// Whether this is the left side of a relation, where `v(t)` introduces a function.
    private var isLeft = false

    static func parse(_ tokens: [String], context: NameContext = .init(), reading: Reading = [], isLeft: Bool = false, seen: inout Reading) throws -> Expr {
        var parser = ExpressionParser(tokens, tokens.indices, context, reading)
        parser.isLeft = isLeft
        defer { seen.formUnion(parser.seen) }
        let result = try parser.all()
        guard result.depth <= 2 * deepest else { throw ParseFailure.unsupported }
        return result
    }

    /// Nobody nests as deep as this. Everything that looks at an expression goes down into its parts, and the stack ends somewhere.
    private static let deepest = 60

    private mutating func deeper(_ read: (inout ExpressionParser) throws -> Expr) throws -> Expr {
        level += 1
        defer { level -= 1 }
        guard level < Self.deepest else { throw ParseFailure.unsupported }
        return try read(&self)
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
        if let ratio = try ratio() { return ratio }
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

    /// The letter that `y'` is a derivative by: `t` in `x' = 2x`.
    private func variable(of name: String) -> String {
        if context.dependent.contains(name), context.independent.count == 1 { return context.independent.first! }
        return name == "x" ? "t" : "x"
    }

    /// By what `(3x^{2})'` is differentiated. The letters in `(uv)'` are functions, of `x` if nothing else is said.
    private func variable(behind e: Expr) -> String? {
        let names = e.variables
        guard !names.contains("x"), !names.contains("t") else { return e.mainVariable }
        let isRule = names.count > 1 && names.isSubset(of: ["f", "g", "h", "u", "v", "w"])
        return isRule || names.contains(where: context.dependent.contains) ? context.independent.count == 1 ? context.independent.first! : "x" : e.mainVariable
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

    static let opening: Set<String> = ["{", "(", "[", "\\{", "\\lfloor", "\\lceil", "\\langle", "\\rbrack"]
    static let closing: Set<String> = ["}", ")", "]", "\\}", "\\rfloor", "\\rceil", "\\rangle", "\\lbrack"]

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
    static let decorated = ["\\vec{", "\\mathbf{", "\\hat{", "\\widehat{", "\\bar{", "\\tilde{", "\\widetilde{", "\\mathcal{", "\\mathfrak{", "\\mathscr{", "\\mathsf{", "\\mathrm{", "\\overrightarrow{", "\\primed{", "\\event{", "\\text{"]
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
        "\\frac", "\\sqrt", "\\pi", "\\infty", "\\int", "\\sum", "\\prod", "\\lim", "\\binom", "\\det", "\\operatorname{tr}", "\\operatorname{rank}", "\\max", "\\min", "\\gcd", "\\lcm", "\\angle", "\\dot", "\\ddot", "\\overline", "\\lfloor", "\\lceil", "\\langle", "\\|", "\\{",
        "(", "[", "{",
    ]

    static func isLetter(_ token: String) -> Bool { token.utf8.count == 1 && token.utf8.first.map { $0 >= 65 && $0 <= 90 || $0 >= 97 && $0 <= 122 } == true }
    static func isNumber(_ token: String) -> Bool { token.utf8.first.map { $0 >= 48 && $0 <= 57 || $0 == 46 } == true }
    static func isName(_ token: String) -> Bool { isLetter(token) || greek.contains(token) || isDecorated(token) }
    static func isDecorated(_ token: String) -> Bool { token.hasSuffix("}") && token.first == "\\" && decorated.contains(where: token.hasPrefix) }

    private var startsFactor: Bool {
        guard let next else { return false }
        if next == "|" { return bars == 0 && peek(1) != "_" && peek(1) != "^" }
        if next == "\\|" { return !isNorm }
        if Self.isNumber(next) || Self.isLetter(next) { return true }
        if next.first == "\"" { return Words.quantities.contains(String(next.dropFirst())) && peek(1) != "(" && peek(1) != "_" }
        return Self.otherStarts.contains(next) || Self.greek.contains(next) || Self.functions[next] != nil || Self.isDecorated(next)
            || next.hasPrefix("\\begin{") && next.hasSuffix("matrix}") || next == "\\begin{array}" || next == "\\begin{cases}"
    }

    private var startsOperator: Bool {
        guard let next else { return false }
        return Self.functions[next] != nil || ["\\int", "\\sum", "\\prod", "\\lim", "\\det", "\\operatorname{tr}", "\\operatorname{rank}"].contains(next) || spelledFunction != nil
    }

    private var spelledFunction: [String]? {
        guard let next, let first = next.first, next.utf8.count == 1, let names = Self.spelled[first] else { return nil }
        return names.first { name in i + name.count <= end && name.indices.allSatisfy { tokens[i + $0] == name[$0] } }
    }

    // MARK: Sums

    private mutating func sum() throws -> Expr {
        depth += 1
        defer { depth -= 1 }
        var terms: [Expr] = [], dots: Int?
        while true {
            var isNegative = false, sign: Expr?
            if take("-") { isNegative = true } else if take("\\pm") { sign = .plusMinus } else if take("\\mp") { sign = .negative(.plusMinus) }
            else if !take("+"), !terms.isEmpty { break }
            while next == "-" || next == "+" {
                if next == "-" { isNegative.toggle() }
                i += 1
            }
            // 1+2+\cdots+n
            if next == "\\ldots", terms.count > 1, dots == nil, peek(1) == "+" || peek(1) == "-" {
                i += 1
                dots = terms.count
                continue
            }
            var term = try product()
            if let sign { term = .product([sign] + term.factors) }
            terms.append(isNegative ? .negative(term) : term)
            // F(x)|_{a}^{b}
            while bars == 0, next == "|", peek(1) == "_" || peek(1) == "^" {
                i += 1
                if terms.count > 1, choose(.barTakesTerm) { terms.append(try evaluated(terms.removeLast())) } else { terms = [try evaluated(.total(terms))] }
            }
            // -7\bmod 3 and 3+5\bmod 7 are about all that stands in front.
            if take("\\bmod") {
                let divisor = try signedFactor()
                if terms.count > 1, choose(.remainderOfTerm) { terms.append(.list(.mod, [terms.removeLast(), divisor])) } else { terms = [.list(.mod, [.total(terms), divisor])] }
            }
            guard let next, ["+", "-", "\\pm", "\\mp"].contains(next) else { break }
        }
        if let dots {
            guard terms.count > dots, let sum = Expr.dotted(Array(terms[..<dots]), terms[dots]) else { throw ParseFailure.unsupported }
            return .total([sum] + terms[(dots + 1)...])
        }
        return .total(terms)
    }

    /// `^{2}_{0}`: the upper bound comes first.
    private var hasLowerBound: Bool {
        guard next == "^", let start = peek(1) else { return false }
        guard start == "{", let end = try? close(of: i + 1) else { return peek(2) == "_" }
        return end + 1 < self.end && tokens[end + 1] == "_"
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
                if isLower, let point = try point(range) {
                    (from, isNamed) = (point, true)
                    continue
                }
                isNamed = true
                range = (range.lowerBound + 2)..<range.upperBound
            }
            if isLower { from = try part(range) } else { to = try part(range) }
        }
        // [A]_{jk} is an entry of a matrix.
        guard let from, to != nil || isNamed || !isBracket else { throw ParseFailure.unsupported }
        // [\ln A']_{A_{0}}^{A}: the prime only tells the letter from the one in the bounds.
        if let to, !isNamed, let own = to.name, !names.contains(own) {
            var isPrimed = false
            let plain = inner.map { node in
                guard case .apply(own, 1, _) = node else { return node }
                isPrimed = true
                return .variable(own)
            }
            if isPrimed { return .evaluated(plain, by: own, from: from, to: to) }
        }
        if !isNamed, name.contains("_") { throw ParseFailure.unsupported }
        if !isNamed, names.count > 1 {
            // [u u_{x}]_{0}^{L}: which letter the bounds belong to is not said.
            let usual = ["x", "t", "u", "\\theta", "z", "y", "s", "r", "v", "\\phi", "\\varphi"], others = names.filter { usual.contains($0) && !bound.contains($0) }
            // \int_{0}^{1}[xy^{2}]_{0}^{x}\,dx is about y.
            if bound.contains(name), others.count == 1 { name = others[0] } else if let x = context.integrated, names.contains(x) { name = x } else {
                guard usual.contains(name), !names.contains(where: { $0.hasPrefix(name + "_{") }) else { throw ParseFailure.unsupported }
                if names.contains(where: { $0 != name && usual.contains($0) }), choose(.otherBoundVariable) { name = names.last { $0 != name }! }
            }
        }
        return to.map { .evaluated(inner, by: name, from: from, to: $0) } ?? .evaluated(inner, by: name, from: nil, to: from)
    }

    /// `x=3, y=4` below a bar: the coordinates in the order of the letters.
    private mutating func point(_ range: Range<Int>) throws -> Expr? {
        let parts = tokens[range].split(separator: ",")
        guard (2...3).contains(parts.count), parts.allSatisfy({ $0.count > 2 && Self.isName($0[$0.startIndex]) && $0[$0.startIndex + 1] == "=" }) else { return nil }
        let sorted = parts.sorted { $0[$0.startIndex] < $1[$1.startIndex] }
        return .matrix(try sorted.map { [try part(($0.startIndex + 2)..<$0.endIndex)] })
    }

    /// `[A]_{0}`, `[v]_{B}`, `[H_{3}O^{+}]`: a concentration or a column of coordinates is one quantity. `[A]` alone is `A`.
    private mutating func bracketedName() throws -> String? {
        let first = i, last = try close(of: i - 1), inside = tokens[first..<last]
        guard let letter = inside.first, Self.isLetter(letter) || letter.first == "\"" else { return nil }
        let charge = inside.lastIndex(of: "^") ?? last, isIon = charge < last && ["+", "-"].contains(tokens[tokens[last - 1] == "}" ? last - 2 : last - 1])
        let isSpecies = letter.first!.isUppercase && inside.prefix(upTo: isIon ? charge : last).allSatisfy { Self.isLetter($0) || Self.isNumber($0) || ["_", "{", "}"].contains($0) }
        guard inside.count == 1 || isSpecies else { return nil }
        let name = "[" + inside.reduce("") { Printer.join($0, $1.first == "\"" ? "\\text{\($1.dropFirst())}" : $1) } + "]"
        guard last + 1 < end, tokens[last + 1] == "_" else {
            guard isIon || letter.first == "\"" else { return nil }
            i = last + 1
            return name
        }
        i = last + 2
        let index = tokens[try rawArgument()]
        // [x]_{0}^{2} and [x]_{x=0} put a value in, and [A]_{0}^{2} may be the square of a concentration.
        if next == "^" || index.contains("=") {
            guard next != "^" || !letter.first!.isUppercase else { throw ParseFailure.unsupported }
            i = first
            return nil
        }
        guard !index.isEmpty, indices.isDisjoint(with: index), index.allSatisfy({ Self.isName($0) || Self.isNumber($0) || $0 == "," || $0.first == "\"" }) else { throw ParseFailure.unsupported }
        return name + "_{" + index.reduce("") { Printer.join($0, $1.first == "\"" ? "\\text{\($1.dropFirst())}" : $1) } + "}"
    }

    // MARK: Products

    /// `24:36:60`: a ratio, or one division after the other.
    private mutating func ratio() throws -> Expr? {
        guard tokens[i..<end].contains(":") else { return nil }
        var parts: [Range<Int>] = [], start = i, open = 0
        for at in i..<end {
            if Self.opening.contains(tokens[at]) { open += 1 } else if Self.closing.contains(tokens[at]) { open -= 1 }
            guard open == 0 else { continue }
            if ["+", "-", "\\pm"].contains(tokens[at]) { return nil }
            if tokens[at] == ":" { parts.append(start..<at); start = at + 1 }
        }
        parts.append(start..<end)
        guard parts.count > 2, parts.allSatisfy({ !$0.isEmpty }) else { return nil }
        guard parts.count < 20 else { throw ParseFailure.unsupported }
        return .list(.ratio, try parts.map { try part($0) })
    }

    private mutating func product() throws -> Expr {
        var factors = [try signedFactor()], divisions = 0
        while true {
            if take("\\cdot") || take("\\ast") || takeOf(factors[factors.count - 1]) {
                factors.append(try signedFactor())
            } else if take("\\times") {
                let factor = try signedFactor()
                if let last = factors.last, isColumn(last), isColumn(factor) { factors[factors.count - 1] = .cross(last, factor) } else { factors.append(factor) }
            } else if let sign = next, sign == "/" || sign == "\\div" || sign == ":" {
                i += 1
                divisions += 1
                guard divisions < Self.deepest else { throw ParseFailure.unsupported }
                var divisor = [try signedFactor()]
                if startsFactor, try takesMore(sign, of: factors, by: divisor[0]) { while startsFactor { divisor.append(try factor()) } }
                let isTen = peek(1) == "10" && peek(2) == "^", isProduct = next == "\\cdot" || next == "\\times"
                // 6\times 10^{8}\div 3\times 10^{2} has two numbers.
                let isStandard = isTen && factors.count == 2 && factors[1].isPowerOfTen && divisor.count == 1 && divisor[0].rational != nil
                if isProduct, isStandard ? !choose(.divisorIsNumber) : sign != "/" && (sign == ":" && factors.count > 1 || isTen) && choose(.colonTakesProduct) {
                    while take("\\cdot") || take("\\times") { divisor.append(try signedFactor()) }
                }
                // 6000:1000\text{ kg} are 6 kg, but 10\text{ m}:2\text{ s} is a speed.
                func isUnit(_ e: Expr) -> Bool { e.name.map(UnitReader.isUnit) == true }
                if divisor.count == 1, case .product(let all) = divisor[0], all.count > 1, all.dropFirst().allSatisfy({ $0.contains(where: isUnit) }), !factors.contains(where: { $0.contains(where: isUnit) }) {
                    factors = [.quotient(.times(factors), all[0])] + all.dropFirst()
                } else {
                    factors = [.quotient(.times(factors), .times(divisor))]
                }
            } else if let unit = next, UnitReader.isUnit(unit) {
                i += 1
                factors.append(.variable(unit))
            } else if try skipUnit() {
                continue
            } else if startsFactor {
                if let next, Self.isNumber(next), let last = factors.last, last.rational != nil { throw ParseFailure.unsupported }
                factors.append(try factor())
            } else {
                return .times(factors)
            }
        }
    }

    private func isColumn(_ e: Expr) -> Bool { e.isVector || e.name.map { context.columns.contains($0) || UnitVectors.isHat($0) || $0.hasPrefix("\\vec{") || $0.hasPrefix("\\mathbf{") } ?? false }

    /// Whether the factors right behind a divisor belong to it, as in `8x^{3}:2x`. They need not in `1/2x`, but nobody writes `h\nu/kT` for something times `T`.
    private mutating func takesMore(_ sign: String, of dividend: [Expr], by first: Expr) throws -> Bool {
        if sign == "/" { return first.name != nil && next.map(Self.isName) == true && next != "d" ? !choose(.divisorIsLetter) : choose(.slashTakesProduct) }
        // 8:2x may be 4x, but 8x^{3}:2x is a division of terms.
        guard next == "(" || next == "[" || next == "\\frac" else { return dividend.variables.isEmpty ? !choose(.divisorIsNumber) : true }
        // 8:2(2+2) has two answers. 2(x+1) is one term.
        let last = next == "\\frac" ? i : try close(of: i)
        return tokens[i...last].contains(where: Self.isName) ? !choose(.divisorIsNumber) : choose(.slashTakesProduct)
    }

    /// `\frac{3}{4}\text{ of }20`, `45\%\text{ von }120`, `0.6\text{ of }20`
    private mutating func takeOf(_ part: Expr) -> Bool {
        guard let next, next.first == "\"", Words.ofs.contains(String(next.dropFirst())), let value = part.rational else { return false }
        switch part {
        case .quotient: break
        case .decimal where !value.isInteger: break
        default: return false
        }
        i += 1
        return true
    }

    /// `2\frac{1}{3}` and `2\ 1/3`, right behind the 2. Where letters are about, it may also be a product.
    private mutating func mixedNumber(_ whole: Expr) throws -> Expr? {
        guard case .number(let value) = whole, value.isInteger, !value.isZero, let next else { return nil }
        let start = i
        var top = next, bottom = peek(2) ?? ""
        if next == "\\frac" {
            i += 1
            let above = try rawArgument(), below = try rawArgument()
            guard above.count == 1, below.count == 1 else { i = start; return nil }
            (top, bottom) = (tokens[above.lowerBound], tokens[below.lowerBound])
        } else if Self.isNumber(next), peek(1) == "/" { i += 3 } else { return nil }
        guard let t = Int(small: top), let b = Int(small: bottom), t > 0, b > 1, t < b || next == "\\frac", isMixed(t, b, hasLetters: context.hasLetters || tokens.contains(where: Self.isName)) else {
            i = start
            return nil
        }
        return .list(.mixed, [whole, .quotient(Expr(t), Expr(b))])
    }

    private mutating func isMixed(_ top: Int, _ bottom: Int, hasLetters: Bool) -> Bool {
        if top < bottom { return !hasLetters || !choose(.mixedNumberIsProduct) }
        // 3\frac{4}{3} comes up when a one is carried.
        if hasLetters { return top < 2 * bottom && choose(.improperIsMixed) }
        return !choose(.mixedNumberIsProduct)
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
        if take("-") { return .negative(try deeper { try $0.signedFactor() }) }
        if take("+") { return try deeper { try $0.signedFactor() } }
        if take("\\pm") { return .product([.plusMinus] + (try factor()).factors) }
        return try factor()
    }

    private mutating func factor() throws -> Expr { try deeper { try $0.power() } }

    /// An atom with everything that is written behind it: `x^{2}`, `n!`, `30^{\circ}`
    private mutating func power() throws -> Expr {
        let isBracket = next == "(" || next == "[", mayBeRule = isBracket || next == "\\frac" || next == "\\sqrt"
        var base = try base()
        // (1, 2)^{T} is the column that (1, 2) already stands for.
        let isTuple = isBracket && base.isVector && tokens[i - 1] != "}"
        if mayBeRule, let value = try value(ofRule: base, primes: 0) { base = value }
        // x^{2}^{2}^{2}
        for _ in 0..<Self.deepest {
            if next == "^" {
                if let primes = takePrimes() {
                    if let value = try value(ofRule: base, primes: primes) {
                        base = value
                        continue
                    }
                    guard let name = variable(behind: base), base.name == nil || isBracket && base.name == name else { throw ParseFailure.unsupported }
                    base = .derivative(base, by: name, order: primes)
                    continue
                }
                i += 1
                // \frac{1}{0^{+}}: which side the zero is reached from. f(0^{+}) may be another value than f(0).
                if base == .zero, let sign = next == "{" ? peek(1) : next, sign == "+" || sign == "-", next != "{" || peek(2) == "}", i < 2 || tokens[i - 3 < 0 ? 0 : i - 3] != "(" {
                    i += next == "{" ? 3 : 1
                    continue
                }
                let range = try rawArgument(), first = tokens[range.lowerBound..<range.upperBound].first
                // z^{*} is the conjugate.
                if range.count == 1, first == "\\cdot", let letter = base.name?.first, letter == "z" || letter == "w" {
                    base = .function(.conjugate, base)
                    continue
                }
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
                    // \Delta G^{\circ} is a standard value, not an angle, and so is the lower half of p/p^{\circ}.
                    if let name = base.name, isStandard(name) || name.contains("_") || name.hasPrefix("\\Delta ") || name.utf8.count == 1 && name.first!.isUppercase && !["A", "B", "C"].contains(name) { base = .variable(name + "^{\\circ}") } else { base = .degrees(base) }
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
                base = .percent(base)
            } else if next == "\\prime", let primes = takePrimes() {
                if let value = try value(ofRule: base, primes: primes) {
                    base = value
                    continue
                }
                guard let name = variable(behind: base), base.name == nil || isBracket && base.name == name else { throw ParseFailure.unsupported }
                base = .derivative(base, by: name, order: primes)
            } else {
                return base
            }
        }
        throw ParseFailure.unsupported
    }

    /// `(3f-2g)(x)` and `(fg)'(2)`, where the rule is what stands in the brackets; but `(f+g)(f-g)` and `(x^{2}+1)'(x-3)` are products.
    private mutating func value(ofRule rule: Expr, primes: Int) throws -> Expr? {
        let names = rule.variables.filter { context.functions[$0] != nil && !context.variables.contains($0) || primes > 0 && ["f", "g", "h", "u", "v", "w"].contains($0) && !context.variables.contains($0) }
        guard next == "(", !names.isEmpty, case let last = try close(of: i), case let inside = tokens[(i + 1)..<last], names.isDisjoint(with: inside) else { return nil }
        // (kf)'(x) and (F+C)'(x), but (v+2)(t-1) is a product, and so is (f+x)(x).
        let isPlain = inside.count == 1 && (primes > 0 || rule.variables.isDisjoint(with: inside)) && (Self.isLetter(inside.first!) || names.allSatisfy { context.functions[$0] != nil })
        guard isPlain || names == rule.variables && names.isSubset(of: context.functions.keys) && names.isSubset(of: ["f", "g", "h", "F", "G"]) else { return nil }
        // f^{-1} is the inverse function.
        guard !rule.contains(where: { if case .power(let f, let n) = $0 { return f.name != nil && n.rational?.isNegative != false } else { return false } }) else { return nil }
        let letters = Set(names.compactMap { context.functions[$0] }), x = letters.count == 1 ? letters.first! : "x"
        i += 1
        let argument = try grouped(until: ")")
        try expect(")")
        let body = rule.map { e in e.name.map(names.contains) == true ? .apply(e.name!, primes: 0, [.variable(x)]) : e }
        return (primes > 0 ? .derivative(body, by: x, order: primes) : body).replacing(x, with: argument)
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
            let value = try number(token)
            guard let unit = next, UnitReader.isUnit(unit) else { return try mixedNumber(value) ?? value }
            i += 1
            return .product([value, .variable(unit)])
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
        if token.first == "\"", Words.quantities.contains(String(token.dropFirst())), peek(1) != "(", peek(1) != "_" {
            i += 1
            return .variable("\\text{\(token.dropFirst())}")
        }
        i += 1
        switch token {
        case "(", "[", "{", "\\{":
            let close = token == "(" ? ")" : token == "[" ? "]" : token == "{" ? "}" : "\\}"
            if token == "(", let composed = try composition() { return composed }
            if token == "[", let name = try bracketedName() { return .variable(name) }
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
            if token == "(", case .matrix(let rows) = inner, rows.count == 2, rows[0].count == 1, !context.hasVectors, !rows[1][0].variables.isDisjoint(with: counters) || choose(.vectorIsBinomial) { return .binomial(rows[0][0], rows[1][0]) }
            if token != "{", next == "_" || next == "^" && hasLowerBound { return try evaluated(inner, isBracket: true) }
            if token == "[", inner.name?.first?.isUppercase == false || inner.rational != nil, choose(.bracketIsFloor) { return .function(.floor, inner) }
            // [b Ab A^{2}b] are the columns of a matrix.
            if token == "[", depth == 1, i == tokens.count, ["[", "\\det", "\\operatorname{rank}"].contains(tokens[0]), case .product(let all) = inner, all.count > 1, all.allSatisfy({ $0.name != nil || { if case .power(let a, _) = $0 { return a.name != nil } else { return false } }($0) }) { throw ParseFailure.unsupported }
            return inner
        case "|":
            bars += 1
            let result = try sum()
            bars -= 1
            try expect(token)
            return .function(.abs, result)
        case "\\|":
            isNorm = true
            defer { isNorm = false }
            let result = try sum()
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
            return !context.isGradient && parts.count == 2 && parts.contains { !$0.variables.isEmpty } && choose(.bracketIsProduct) ? .apply("\\langle", primes: 0, parts) : .matrix(parts.map { [$0] })
        case "\\frac": return try fraction()
        case "\\sqrt":
            var index = Expr.two
            if take("[") {
                index = try grouped(until: "]")
                try expect("]")
            }
            // √(9+16)
            if take("(") {
                let inside = try grouped(until: ")")
                try expect(")")
                return .root(inside, index: index)
            }
            return .root(try argument(), index: index)
        case "\\binom":
            let top = try argument(), bottom = try argument()
            // \sum_{k=0}^{n}\binom{n}{k}
            if !context.hasVectors, !bottom.variables.isDisjoint(with: counters) { return .binomial(top, bottom) }
            let isColumn = context.hasColumns ? context.hasOnlyColumns || !choose(.vectorIsBinomial) : choose(.binomialIsVector)
            return isColumn ? .matrix([[top], [bottom]]) : .binomial(top, bottom)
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
        case "\\operatorname{tr}", "\\operatorname{rank}": return .apply(token, primes: 0, [try operand()])
        case "\\nabla": return try gradient()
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
            // \dot{x}(0) = 3
            if next == "(", peek(2) == ")", let value = peek(1), Self.isNumber(value), value == "0" || peek(3).map({ $0 == "=" }) ?? true {
                i += 1
                let argument = try grouped(until: ")")
                try expect(")")
                return .apply(name, primes: token == "\\dot" ? 1 : 2, [argument])
            }
            return .apply(name, primes: token == "\\dot" ? 1 : 2, [.variable("t")])
        case "\\overline":
            let range = try rawArgument()
            if tokens[range].allSatisfy(Self.isLetter), !["i", "z", "w"].contains(tokens[range].joined()) { return .variable("\\overline{\(tokens[range].joined())}") }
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

    /// Signs that only tell letters apart: `A_{\triangle}`, `F_{\perp}`, `x_{*}`
    private static let indexSigns: Set<String> = [",", ";", "/", "|", "+", "-", "*", "\\infty", "\\triangle", "\\square", "\\bigcirc", "\\circ", "\\perp", "\\parallel", "\\odot", "\\star", "\\ast"]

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
        // O(h^{2}) stands for whatever is left out. O(r) = 2\pi r^{2}+\frac{660}{r} is a surface, and after O = \frac{p}{1-p}, O(1-p) is a product.
        let isRest = letter == "o" || letter == "O" && next != "_" && !context.variables.union(context.dependent).contains("O")
        if letter == "O" && isRest && context.functions["O"] == nil && !(isLeft && start == 0) || letter == "o" && start > 0, next == "(" { throw ParseFailure.unsupported }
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
            guard tokens[range].allSatisfy({ Self.isName($0) || Self.isNumber($0) || Self.indexSigns.contains($0) || $0.first == "\"" }) else { throw ParseFailure.unsupported }
            // a_{i} in a sum over i is another number every time, and so is a_{n} for n\to\infty.
            if !indices.isDisjoint(with: tokens[range]) { return .apply(name + "_", primes: 0, [try part(range)]) }
            // n_{c} is a critical value that may grow with n.
            if indices.contains(letter), range.count == 1, Self.isLetter(tokens[range.lowerBound]) { throw ParseFailure.unsupported }
            name += "_{" + tokens[range].reduce("") { Printer.join($0, $1.first == "\"" ? "\\text{\($1.dropFirst())}" : $1) } + "}"
        }
        // \bar{z}_{1}, but \bar{x} is a mean value.
        if letter == "\\bar{z}" || letter == "\\bar{w}" { return .function(.conjugate, .variable(name.replacingOccurrences(of: letter, with: String(letter.dropFirst(5).prefix(1))))) }
        let primes = takePrimes(isFunction: context.functions[name] != nil || Self.defaultFunctions.contains(name) || name == "y") ?? 0
        let isKnown = context.functions[name] != nil
        if next == "(", !isKnown, letter == "C" || letter == "P", let count = try combination(letter) { return count }
        // f_{x}(1,2)
        if next == "(", let letters = letters(ofPartial: name) {
            i += 1
            var arguments = [try grouped(until: ")")]
            while take(",") { arguments.append(try grouped(until: ")")) }
            try expect(")")
            guard arguments.count == letters.count else { throw ParseFailure.unsupported }
            return .apply(name, primes: 0, arguments)
        }
        // E\int_{0}^{t} s^{2}\,ds may be the expected value of the integral.
        if letter == "E", next == "\\int" || next == "\\sum", !context.variables.contains("E"), choose(.nameIsFunction) { return .apply("E[", primes: 0, [try product()]) }
        // X[k] in a sum over k is another number every time.
        if next == "[", !indices.isEmpty, !indices.contains(name), case let last = try close(of: i), !indices.isDisjoint(with: tokens[i..<last]) {
            i += 1
            let index = try grouped(until: "]")
            try expect("]")
            return .apply(name + "[", primes: primes, [index])
        }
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
            let isDefinition = isLeft && start == 0 && last == end - 1 && inside.enumerated().allSatisfy { $0 % 2 == 0 ? Self.isName($1) : $1 == "," }
            let isSeveral = inside.contains(",") && !inside.contains("(")
            let isPlain = inside.count == 1 && inside.first != name && (Self.isLetter(inside.first!) || Self.isNumber(inside.first!) || context.independent.contains(inside.first!))
            // `y(1) = 1` on the left is a value of y, or in rare cases a product. y(0) is always a value.
            let isValue = isLeft && start == 0 && last == end - 1 && !isDefinition && !isSeveral && inside.allSatisfy { Self.isNumber($0) || $0 == "-" || $0 == "/" || $0 == "\\pi" || $0 == "\\infty" || $0 == "\\frac" || $0 == "{" || $0 == "}" }
            // h(h+x) after h^{2}+2hx, or by itself, but h(2) after h = 5t^{2} is a value
            let isNumber = !isKnown && primes == 0 && !isDefinition && Self.defaultFunctions.contains(letter) && (context.variables.contains(name) && !(context.dependent.contains(name) && (isPlain || isValue)) || inside.contains(name)) || context.numbers.contains(name) && !(isPlain && Expr.isConstantOfIntegration(name))
            // y'(x+2y) = -2x-y: a letter is no argument of itself, and a sum behind y' is mostly a factor.
            let isFactor = primes > 0 && !isKnown && !Self.defaultFunctions.contains(letter) && (inside.contains(name) || inside.contains(where: { $0 == "+" || $0 == "-" }) && inside.contains(where: Self.isLetter) && !choose(.nameIsFunction))
            // After ga-gb = 1, g(a-b) is a product. B(T) may be B as before, which depends on T.
            let isProduct = primes == 0 && context.variables.contains(name) && !isSeveral && (!isPlain || letter.first!.isUppercase && !(Self.isLetter(inside.first!) && choose(.nameIsFunction)))
            // p(kT) = 0 may say what p is at kT, but a(2b) is a product.
            let isPlace = isLeft && start == 0 && last == end - 1 && ["p", "q", "s", "u", "v", "w", "y"].contains(letter) && !inside.contains { $0 == "+" || $0 == "-" }
            let isFunction = !isNumber && (!isFactor && primes > 0 || isKnown || isDefinition || isPlain && (context.independent.contains(inside.first!) || context.dependent.contains(name)) || isRest || isValue && (context.dependent.contains(name) || Array(inside) == ["0"] || !choose(.valueIsFactor))
                || !isProduct && (Self.defaultFunctions.contains(letter) || isSeveral ? !choose(.nameIsFactor) : (isPlain || letter.first!.isUppercase && !Self.isNumber(inside.first ?? "") || isPlace || Self.functionLetters.contains(letter)) && choose(.nameIsFunction)))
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
        if next == "^", let power = try power(ofValue: name, primes: primes) { return power }
        if primes > 0 { return .apply(name, primes: primes, [.variable(context.functions[name] ?? variable(of: name))]) }
        if name == "e", !context.variables.contains("e"), !bound.contains("e") {
            // 3e = 12, but not \int_{1}^{e}
            let isBound = tokens.contains("\\int") && start > 1 && ["^", "_"].contains(tokens[tokens[start - 1] == "{" ? start - 2 : start - 1])
            return !isBound && !context.hasEuler && next != "^" && !tokens.contains("\\ln") && !tokens.indices.dropLast().contains(where: { tokens[$0] == "e" && tokens[$0 + 1] == "^" }) && choose(.eIsVariable) ? .variable("e") : .e
        }
        if name == "i", !context.variables.contains("i"), !bound.contains("i") {
            // Next to other letters it may be a current or an index.
            let hasOthers = tokens.contains { Self.isLetter($0) && !["i", "e", "z", "w"].contains($0) }
            // 2e^{\frac{2k\pi i}{3}}
            let isPolar = tokens.contains("\\pi") && zip(tokens, tokens.dropFirst()).contains { $0 == "e" && $1 == "^" }
            if !hasOthers || isPolar || context.hasImaginary || !choose(.iIsVariable) { return .i }
        }
        if name == "I", !context.variables.contains("I"), tokens.contains(where: { $0 != "I" && $0.utf8.count == 1 && $0.first!.isUppercase }), !isCurrent, choose(.iIsIdentity) { return .one }
        // Z(j\omega) = R+j\omega L
        if name == "j", context.hasEngineersUnit, !bound.contains("j") { return .i }
        if name == "j", !context.variables.contains("j"), !bound.contains("j"), !tokens.contains("i"), choose(.jIsImaginary) { return .i }
        return .variable(name)
    }

    /// `f^{2}(x)`, which is mostly the square of `f(x)`; but `h^{2}(3x+h)` is a product.
    private mutating func power(ofValue name: String, primes: Int) throws -> Expr? {
        let start = i, isKnown = context.functions[name] != nil && !context.variables.contains(name)
        i += 1
        let range = try rawArgument()
        guard range.count == 1, let n = Int(tokens[range.lowerBound]), n > 1, n < 10, next == "(", case let last = try close(of: i), case let inside = tokens[(i + 1)..<last], !inside.contains(name), isKnown || inside.count == 1 && Self.isLetter(inside.first!) && (primes > 0 || name == "f" || name == "g") else {
            i = start
            return nil
        }
        i += 1
        let argument = try grouped(until: ")")
        try expect(")")
        if primes == 0, choose(.powerIsRepeated) { return (0..<n).reduce(argument) { inner, _ in .apply(name, primes: 0, [inner]) } }
        return .power(.apply(name, primes: primes, [argument]), .number(Rational(n)))
    }

    /// `2i+3 = 11`, which cannot be true for the imaginary unit
    static func isSolvedForI(_ tokens: [String]) -> Bool {
        guard let equals = tokens.firstIndex(of: "="), let at = tokens.firstIndex(of: "i"), at < equals, equals + 1 < tokens.count else { return false }
        return !tokens[..<equals].contains("\\frac") && tokens.indices.allSatisfy { i in i == at || i == equals || isNumber(tokens[i]) || ["+", "-", "\\cdot", "(", ")", "\\frac", "{", "}"].contains(tokens[i]) }
    }

    /// `V = IR` and `P = I^{2}R` are about a current.
    private var isCurrent: Bool {
        let capitals = Set(tokens.filter { $0.utf8.count == 1 && $0.first!.isUppercase })
        return capitals.isSubset(of: ["P", "U", "V", "I", "R", "W", "E", "Q"]) && !capitals.isDisjoint(with: ["U", "V", "R"]) && !tokens.contains("+") && !tokens.contains("-") && !tokens.contains("\\lambda")
    }

    /// `C(5,2)` for `\binom{5}{2}` and `P(5,2)` for 5 times 4, if they are no values of a function that nobody has defined.
    private mutating func combination(_ letter: String) throws -> Expr? {
        let last = try close(of: i), inside = tokens[(i + 1)..<last].joined().split(separator: ",").map(String.init)
        guard inside.count == 2, let n = Int(inside[0]), let k = Int(inside[1]), n >= k, n < 200, choose(.nameIsFunction) == false else { return nil }
        i = last + 1
        return letter == "C" ? .binomial(Expr(n), Expr(k)) : .quotient(.function(.factorial, Expr(n)), .function(.factorial, Expr(n - k)))
    }

    /// `x+iy`, `a-bi`
    static func hasPairWithImaginary(_ tokens: [String]) -> Bool {
        tokens.contains("i") && tokens.indices.dropLast(3).contains { at in
            guard tokens[at + 1] == "+" || tokens[at + 1] == "-", tokens[at + 2] == "i" || tokens[at + 3] == "i", case let other = tokens[at + 2] == "i" ? tokens[at + 3] : tokens[at + 2] else { return false }
            return ["x": "y", "a": "b", "u": "v", "c": "d"][tokens[at]] == other
        }
    }

    /// The letters of f if the name is a partial derivative of it, such as `f_{x}` or `f_{xy}`.
    private func letters(ofPartial name: String) -> [String]? {
        guard let at = name.range(of: "_{"), let letters = context.several[String(name[..<at.lowerBound])] else { return nil }
        return name[at.upperBound...].dropLast().allSatisfy { letters.contains(String($0)) } ? letters : nil
    }

    /// `\nabla f` and `\nabla f(1,2)` for a known f, as the column of its partial derivatives.
    private mutating func gradient() throws -> Expr {
        let isGrouped = next == "(" && peek(2) == ")", offset = isGrouped ? 1 : 0
        guard let name = peek(offset), let letters = context.several[name] else { throw ParseFailure.unsupported }
        i += isGrouped ? 3 : 1
        guard next == "(" else { return .matrix(letters.map { [.variable("\(name)_{\($0)}")] }) }
        i += 1
        var arguments = [try grouped(until: ")")]
        while take(",") { arguments.append(try grouped(until: ")")) }
        try expect(")")
        guard arguments.count == letters.count else { throw ParseFailure.unsupported }
        return .matrix(letters.map { [.apply("\(name)_{\($0)}", primes: 0, arguments)] })
    }

    /// `dy/dx`, or a `dx` that stands on its own.
    private mutating func differential() throws -> Expr? {
        guard let first = peek(1) else { return nil }
        // d/dx f, dy/dx
        for hasName in [false, true] where peek(hasName ? 2 : 1) == "/" && peek(hasName ? 3 : 2) == "d" {
            guard let by = peek(hasName ? 4 : 3), Self.isName(by), !hasName || Self.isName(first) else { continue }
            i += hasName ? 5 : 4
            if hasName { return .apply(first, primes: 1, [.variable(by)]) }
            return .derivative(try scope(of: by, isDerivative: true), by: by, order: 1)
        }
        if first == "\\ln" || first == "\\log" { throw ParseFailure.unsupported }
        // c+di, but L\,di = -Ri\,dt
        if first == "i", !context.hasDifferentials { return nil }
        guard Self.isName(first), first != "d", context.hasDifferentials || !context.variables.contains("d") && !choose(.dIsVariable) else { return nil }
        i += 2
        return .variable("d" + first)
    }

    /// `'`, `^{\prime}`, `^{\prime\prime}`, `^{(4)}` behind a function.
    /// - Parameter isFunction: `y^{(4)}` is a derivative here, not a power.
    private mutating func takePrimes(isFunction: Bool = false) -> Int? {
        var count = 0
        while true {
            if take("\\prime") { count += 1; continue }
            guard next == "^" else { break }
            var at = i + 1
            let isGroup = at < end && tokens[at] == "{"
            if isGroup { at += 1 }
            if isGroup, count == 0, at + 3 < end, tokens[at] == "(", let order = Int(tokens[at + 1]), order < 10, tokens[at + 2] == ")", tokens[at + 3] == "}" {
                // `x^{(4)}` is a power, `f^{(4)}(x)` is not.
                guard isFunction || at + 4 < end && tokens[at + 4] == "(" else { break }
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

    /// Whether the line has pressures, concentrations or potentials both with a circle and without.
    private func isStandard(_ name: String) -> Bool {
        guard ["p", "c", "m", "\\mu"].contains(name) else { return false }
        return tokens.indices.contains { at in tokens[at] == name && !(at + 1 < tokens.count && (tokens[at + 1] == "\\degree" || tokens[at + 1] == "^" && tokens[(at + 2)...].prefix(2).contains("\\circ"))) }
    }

    /// `(f\circ g)(x)`
    private mutating func composition() throws -> Expr? {
        // (f+g)(x), (fg)(x)
        let isJoined = peek(2) == ")" && peek(3) == "("
        if let f = next, let sign = isJoined ? "" : peek(1), let g = peek(isJoined ? 1 : 2), isJoined || peek(3) == ")" && peek(4) == "(", case let argument = i + (isJoined ? 3 : 4), try !tokens[argument..<close(of: argument)].contains(where: { $0 == f || $0 == g }), ["", "+", "-", "\\cdot", "\\ast", "/"].contains(sign), [f, g].allSatisfy({ context.functions[$0] != nil || Self.defaultFunctions.contains($0) }) {
            // f*g may be a convolution.
            if sign == "\\cdot" || sign == "\\ast", context.functions[f] == nil || context.functions[g] == nil { throw ParseFailure.unsupported }
            i += isJoined ? 4 : 5
            let argument = try grouped(until: ")")
            try expect(")")
            if sign == "\\ast", choose(.bracketIsProduct) { return .apply("\\ast", primes: 0, [.variable(f), .variable(g), argument]) }
            let (a, b) = (Expr.apply(f, primes: 0, [argument]), Expr.apply(g, primes: 0, [argument]))
            return sign == "+" ? .sum([a, b]) : sign == "-" ? .sum([a, .negative(b)]) : sign == "/" ? .quotient(a, b) : .product([a, b])
        }
        guard let f = next, let g = peek(2), peek(1) == "\\circ", peek(3) == ")", Self.isLetter(f), Self.isLetter(g) else { return nil }
        // (f\circ g)', (f\circ g)'(x)
        if peek(4) == "\\prime" || peek(4) == "^" && peek(6) == "\\prime" {
            i += 4
            guard let primes = takePrimes() else { return nil }
            var argument = Expr.variable("x")
            if take("(") {
                argument = try grouped(until: ")")
                try expect(")")
            }
            return .derivative(.apply(f, primes: 0, [.apply(g, primes: 0, [.variable("x")])]), by: "x", order: primes).replacing("x", with: argument)
        }
        guard peek(4) == "(" else { return nil }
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
        var inner = try operand(isLogarithm: function == .ln || function == .log)
        if next == "/", choose(.slashInsideFunction) {
            i += 1
            inner = .quotient(inner, try factor())
        }
        var result = Expr.function(name, inner)
        if let base { result = base == .e ? .function(.ln, inner) : .log(base: base, inner) }
        return exponent.map { .power(result, $0) } ?? result
    }

    /// Nobody puts one of these inside another without brackets.
    private static let waves: Set<String> = ["\\sin", "\\cos", "\\tan", "\\cot", "\\sec", "\\csc", "\\ln", "\\log"]

    /// What a function is applied to: brackets, or the factors right behind it.
    private mutating func operand(isLogarithm: Bool = false) throws -> Expr {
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
        if take("-") { return .negative(try deeper { try $0.operand() }) }
        if startsOperator { return try factor() }
        var factors: [Expr] = [], sawVariable = false
        while startsFactor, !startsOperator || factors.isEmpty {
            if let next, sawVariable {
                // \cos\theta\,d\theta
                if next == "d", peek(1).map(Self.isName) == true, peek(1) != "i", !reading.contains(.dIsVariable) { break }
                guard Self.isName(next), next != "e", next != "d" || peek(1).map(Self.isName) != true else {
                    // \sin x(\sin x+1)
                    if next == "(", let end = try? close(of: i), tokens[i..<end].contains(where: { Self.waves.contains($0) }) { break }
                    guard choose(.functionTakesAll) else { break }
                    factors.append(try factor())
                    continue
                }
                // \cos kx and \sin\omega t leave no doubt.
                let front = factors.last?.name?.split(separator: "_").first
                if !(["x", "t"].contains(next) && ["k", "n", "m", "\\omega"].contains(front)), choose(.functionTakesFirst) { break }
            }
            if let next, factors.count > 0, Self.isNumber(next) { break }
            // \frac{1}{\ln 2\,x}
            if isLogarithm, let next, !sawVariable, factors.count == 1, case .number = factors[0], Self.isName(next) || next == "(", choose(.logOfNumber) { break }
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
            guard next == "(" else { return result }
            let last = try close(of: i), inside = tokens[(i + 1)..<last]
            if inside.contains(",") {
                // \frac{\partial f}{\partial x}(1,2)
                guard case .apply(let name, let n, let by) = result, n > 0, n < 5, let x = by.first?.name, context.several[name]?.contains(x) == true else { throw ParseFailure.unsupported }
                i += 1
                var arguments = [try grouped(until: ")")]
                while take(",") { arguments.append(try grouped(until: ")")) }
                try expect(")")
                return .apply("\(name)_{\(String(repeating: x, count: n))}", primes: 0, arguments)
            }
            // \frac{dy}{dx}(2) = 12
            if isLeft, start == 1, last == end - 1, case .apply(_, _, let by) = result, let x = by.first?.name, inside.allSatisfy({ Self.isNumber($0) || ["-", "/", "\\frac", "{", "}", "\\pi"].contains($0) }) {
                i += 1
                let value = try grouped(until: ")")
                try expect(")")
                return .evaluated(result, by: x, from: nil, to: value)
            }
            return result
        }
        i = start
        // \frac{d\ln k}{d(1/T)}
        if next == "{", peek(1) == "d" || peek(1) == "\\partial", let last = try? close(of: i), last + 3 < end, tokens[last + 2] == "d" || tokens[last + 2] == "\\partial", !Self.isName(tokens[last + 3]) || last == i + 2 { throw ParseFailure.unsupported }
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
            if tokens[at + 1] == "{", at + 3 < limit, let n = Int(small: tokens[at + 2]), tokens[at + 3] == "}" { return (n, 4) }
            return Int(small: tokens[at + 1]).map { ($0, 2) } ?? (1, 0)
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
            return wrap(try scope(of: names[0].name, isDerivative: true))
        }
        let body = try part(rest)
        if case .variable(let name) = body, names.count == 1, tokens[top.lowerBound] == "d" || context.functions[name] != nil {
            // \frac{dy}{dx}(2) is the slope at 2, unlike \frac{dy}{dx}(x+1).
            return .apply(name, primes: names[0].order, [.variable(names[0].name)])
        }
        return wrap(body)
    }

    /// The tokens up to the next plus or minus outside of brackets.
    private func product(from start: Int) -> ArraySlice<String> {
        var at = start, depth = 0
        while at < end, depth > 0 || !["+", "-"].contains(tokens[at]) {
            if Self.opening.contains(tokens[at]) { depth += 1 } else if Self.closing.contains(tokens[at]) { depth -= 1 }
            if depth < 0 { break }
            at += 1
        }
        return tokens[start..<at]
    }

    /// What an operator such as `\frac{d}{dx}` or `\lim` reaches over: a product, or the whole sum if the variable goes on after it.
    private mutating func scope(of name: String, isLimit: Bool = false, isDerivative: Bool = false) throws -> Expr {
        let first = next, outer = end
        defer { end = outer }
        // \sum nz^{-n}\cdot z may stop at the point.
        var ahead = i, open = 0
        while ahead < end, open >= 0, open > 0 || !["+", "-"].contains(tokens[ahead]) {
            if open == 0, tokens[ahead] == "\\cdot", ahead > i {
                // With n behind it, there is no doubt for \lim_{n\to\infty} and \sum_{n}.
                if isDerivative || !product(from: ahead).contains(name), choose(.otherOperatorScope) { end = ahead }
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
        // The letter of a limit means nothing outside: \lim_{h\to 0}2x+h
        if isLimit, goesOn, !isBracketed {
            i = start
            return try sum()
        }
        guard choose(.otherOperatorScope) != (goesOn && !isBracketed) else { return body }
        i = start
        return try sum()
    }

    // MARK: Integrals, limits, sums

    private mutating func integral() throws -> Expr {
        var from: Expr?, to: Expr?
        // \int_{x=0}^{x=2}
        var named: String?
        func bound() throws -> Expr {
            // \int_{(1)}^{(2)} goes from one state to another.
            if next == "{", peek(1) == "(", peek(3) == ")", peek(4) == "}" { throw ParseFailure.unsupported }
            guard next == "{", let letter = peek(1), Self.isName(letter), peek(2) == "=" else { return try argument() }
            let last = try close(of: i)
            defer { i = last + 1 }
            guard named == nil || named == letter else { throw ParseFailure.unsupported }
            named = letter
            return try part((i + 3)..<last)
        }
        while next == "_" || next == "^" {
            if take("_") { from = try bound() } else if take("^") { to = try bound() }
        }
        guard (from == nil) == (to == nil) else { throw ParseFailure.unsupported }
        guard next != nil else { throw ParseFailure.incomplete }
        func isDifferential(_ at: Int, _ limit: Int) -> Bool { tokens[at] == "d" && at + 1 < limit && Self.isName(tokens[at + 1]) && tokens[at + 1] != "d" }
        if let body = differentialInBrackets(isDifferential) {
            guard named == nil || named == body.name else { throw ParseFailure.unsupported }
            var parser = ExpressionParser(body.tokens, body.tokens.indices, context, reading)
            parser.bound = self.bound.union([body.name])
            let integrand = try parser.sum()
            guard parser.i == parser.end else { throw ParseFailure.unsupported }
            seen.formUnion(parser.seen)
            i = body.end
            return .integral(integrand, by: body.name, from: from, to: to)
        }

        // The integrand ends at the `d` that is followed by a letter. An integral inside has its own.
        var depth = 0, inner = 0, at = i, stop: Int?, limit = end, changing: Int?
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
                } else if token == "d", inner == 0, at + 2 < end, tokens[at + 1] == "(", changing == nil { changing = at }
            }
            at += 1
        }
        // \int e^{x^{2}}\,d(x^{2})
        if stop == nil, named == nil, let changing, case let last = try close(of: changing + 1), last < limit, last + 1 == limit || ["+", "-"].contains(tokens[last + 1]) {
            let body = changing > i ? try part(i..<changing) : .one, inside = try part((changing + 2)..<last)
            guard inside.variables.count == 1, let name = inside.variables.first, !inside.usesCalculus else { throw ParseFailure.unsupported }
            i = last + 1
            return .integral(.multiply([body, inside.differentiated(by: name)]), by: name, from: from, to: to)
        }
        if let stop {
            let name = tokens[stop + 1], outerBound = self.bound
            // The bounds of \int_{x=0}^{x=1} u^{3}\,du belong to another letter.
            guard named == nil || named == name else { throw ParseFailure.unsupported }
            self.bound.insert(name)
            defer { self.bound = outerBound }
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
        /// The integral without `d...` at this place in the numerator, times `factor`.
        func without(_ d: ClosedRange<Int>, _ isAlone: Bool, by name: String, times factor: Expr) throws -> Expr {
            guard named == nil || named == name else { throw ParseFailure.unsupported }
            var changed = Array(tokens[i..<limit])
            changed.replaceSubrange((d.lowerBound - i)...(d.upperBound - i), with: isAlone ? ["1"] : [])
            var parser = ExpressionParser(changed, changed.indices, context, reading)
            parser.bound = self.bound.union([name])
            let body = try parser.product()
            seen.formUnion(parser.seen)
            i = limit - (parser.end - parser.i)
            return .integral(.multiply([body, factor]), by: name, from: from, to: to)
        }
        while start < limit, start + 1 < limit, tokens[start + 1] == "{" {
            let last = try close(of: start + 1)
            if let d = (start + 2..<max(start + 2, last)).first(where: { isDifferential($0, last) }) {
                return try without(d...(d + 1), last - start == 4, by: tokens[d + 1], times: .one)
            }
            // \int\frac{d(x^{2}+1)}{x^{2}+1}
            if let d = (start + 2..<max(start + 2, last)).first(where: { tokens[$0] == "d" && tokens[$0 + 1] == "(" }), try close(of: d + 1) == last - 1 {
                let inside = try part((d + 2)..<(last - 1))
                guard inside.variables.count == 1, let name = inside.variables.first, !inside.usesCalculus else { throw ParseFailure.unsupported }
                return try without(d...(last - 1), d == start + 2, by: name, times: inside.differentiated(by: name))
            }
            start = last
            while start < limit, tokens[start] != "\\frac" { start += 1 }
        }
        // The `dx` was forgotten.
        let body = try sum()
        guard body.variables.count == 1, let name = body.variables.first, ["x", "y", "z", "t", "u", "v", "s", "r", "\\theta"].contains(name) else { throw ParseFailure.unsupported }
        return .integral(body, by: name, from: from, to: to)
    }

    /// The integrand `u^{2}(-1)` of `\int u^{2}(-du)`, and of `\int u^{2}\cdot(\frac{1}{2}du)`, up to where the brackets end.
    private func differentialInBrackets(_ isDifferential: (Int, Int) -> Bool) -> (tokens: [String], name: String, end: Int)? {
        var at = i, depth = 0
        while at < end, depth >= 0, tokens[at] != "\\int", depth > 0 || !isDifferential(at, end) {
            if depth == 0, tokens[at] == "(", let last = try? close(of: at), last > at + 2, isDifferential(last - 2, last), last + 1 == end || ["+", "-", ")", "]", "}"].contains(tokens[last + 1]) {
                let inside = Array(tokens[(at + 1)..<(last - 2)])
                guard !inside.contains("d"), !inside.contains("\\int") else { return nil }
                return (Array(tokens[i..<at]) + ["("] + (inside.isEmpty || inside == ["-"] ? inside + ["1"] : inside) + [")"], tokens[last - 1], last + 1)
            }
            if Self.opening.contains(tokens[at]) { depth += 1 }
            if Self.closing.contains(tokens[at]) { depth -= 1 }
            at += 1
        }
        return nil
    }

    /// Arrows in `\lim_{x\to 2}`, and the side that some of them come from.
    private static let approaching = ["\\rightarrow": 0, "\\nearrow": -1, "\\uparrow": -1, "\\searrow": 1, "\\downarrow": 1]

    private mutating func limit() throws -> Expr {
        guard take("_") else { throw failure }
        var range = try rawArgument()
        // \substack{x\to 0\\x>0}
        if tokens[range].starts(with: ["\\substack", "{"]), tokens[range].last == "}" { range = (range.lowerBound + 2)..<(range.upperBound - 1) }
        guard let arrow = tokens[range].firstIndex(where: { Self.approaching[$0] != nil }), arrow > range.lowerBound else { throw ParseFailure.unsupported }
        // \Delta x is one letter.
        let letters = tokens[range.lowerBound..<arrow], name = letters.count == 2 ? letters.joined(separator: " ") : letters.joined()
        guard Self.isName(letters.last!), letters.count == 1 || letters.count == 2 && letters.first == "\\Delta" else { throw ParseFailure.unsupported }
        var target = Array(tokens[(arrow + 1)..<range.upperBound]), side = Self.approaching[tokens[arrow]]!
        // x\to 2, x < 2
        if let end = target.firstIndex(where: { $0 == "," || $0 == "\\\\" }) {
            let condition = target[(end + 1)...].dropFirst(letters.count)
            target = Array(target[..<end])
            guard tokens[range].dropFirst(arrow - range.lowerBound + 1 + end + 1).starts(with: letters), let sign = condition.first, sign == "<" || sign == ">", condition.dropFirst().elementsEqual(target) else { throw ParseFailure.unsupported }
            side = sign == "<" ? -1 : 1
        }
        for (sign, value) in [("+", 1), ("-", -1)] {
            // x\to -0
            if side == 0, target == [sign, "0"] { (target, side) = (["0"], value) }
            for ending in [["^", "{", sign, "}"], ["^", sign], [sign], [sign, "0"]] where side == 0 && target.count > ending.count && target.suffix(ending.count).elementsEqual(ending) {
                target.removeLast(ending.count)
                side = value
            }
        }
        var inner: Reading = []
        let to = try ExpressionParser.parse(target, context: context, reading: reading, seen: &inner)
        guard next != nil else { throw ParseFailure.incomplete }
        let outer = (bound, indices)
        bound.insert(name)
        if ["n", "k", "m", "i", "j"].contains(name) { indices.insert(name) }
        defer { (bound, indices) = outer }
        return .limit(try scope(of: name, isLimit: true), by: name, to: to, side: side)
    }

    private mutating func series(isProduct: Bool) throws -> Expr {
        var lower: Range<Int>?, upper: Range<Int>?
        while next == "_" || next == "^" {
            if take("_") { lower = try rawArgument() } else if take("^") { upper = try rawArgument() }
        }
        guard let lower else { throw next == nil ? ParseFailure.incomplete : .unsupported }
        let (name, from, to) = try range(lower, upper)
        let outer = (bound, indices, counters)
        bound.insert(name)
        indices.insert(name)
        counters.insert(name)
        defer { (bound, indices, counters) = outer }
        guard next != nil else { throw ParseFailure.incomplete }
        return .series(try scope(of: name), by: name, from: from, to: to, isProduct: isProduct)
    }

    /// The letter of a sum and where it runs: `k=1` with an upper bound, `k\geq 0`, `k>0` or `1\leq k\leq n` without one.
    private mutating func range(_ lower: Range<Int>, _ upper: Range<Int>?) throws -> (name: String, from: Expr, to: Expr) {
        let signs = tokens[lower].indices.filter { ["=", "\\geq", ">", "\\leq", "<"].contains(tokens[$0]) }
        guard let first = signs.first, first > lower.lowerBound, first + 1 < lower.upperBound else { throw next == nil && upper == nil ? ParseFailure.incomplete : .unsupported }
        /// The value behind the letter, or one more or less if the letter does not reach it.
        func bound(_ range: Range<Int>, _ sign: String, _ step: Expr) throws -> Expr { sign == "<" || sign == ">" ? .sum([try part(range), step]).neat : try part(range) }
        if signs.count == 1, first == lower.lowerBound + 1, Self.isName(tokens[lower.lowerBound]) {
            let value = (first + 1)..<lower.upperBound, sign = tokens[first]
            if let upper {
                guard sign == "=" else { throw ParseFailure.unsupported }
                return (tokens[lower.lowerBound], try part(value), try part(upper))
            }
            guard sign == "\\geq" || sign == ">" else { throw next == nil ? ParseFailure.incomplete : .unsupported }
            return (tokens[lower.lowerBound], try bound(value, sign, .one), .infinity)
        }
        guard upper == nil, signs.count == 2, signs[1] == first + 2, Self.isName(tokens[first + 1]), signs[1] + 1 < lower.upperBound, signs.allSatisfy({ tokens[$0] == "\\leq" || tokens[$0] == "<" }) else { throw ParseFailure.unsupported }
        return (tokens[first + 1], try bound(lower.lowerBound..<first, tokens[first], .one), try bound((signs[1] + 1)..<lower.upperBound, tokens[signs[1]], .negative(.one)))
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

    /// `\begin{pmatrix}1\\2\end{pmatrix}`
    var isColumn: Bool { if case .matrix(let rows) = self { return rows.count > 1 && rows[0].count == 1 } else { return false } }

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
