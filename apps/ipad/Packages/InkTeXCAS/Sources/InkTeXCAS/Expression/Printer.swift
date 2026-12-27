import Foundation

/// Writes an expression as LaTeX, the way it would be written by hand.
extension Rational {
    static func ten(_ power: Int) -> Int { (0..<power).reduce(1) { value, _ in value * 10 } }

    /// How many digits repeat, and how many stand between them and the point, if both are few.
    var period: (digits: Int, before: Int)? {
        guard !isInteger, let size = Int(bottom.description), size < 10_000_000 else { return nil }
        for length in 1...7 { for before in 0..<length where (Self.ten(length - before) - 1) * Self.ten(before) % size == 0 { return (length - before, before) } }
        return nil
    }

    /// `0.1\\overline{6}`, without the sign
    var repeatingDigits: String? {
        guard let (digits, before) = period, decimalPlaces == nil else { return nil }
        let whole = magnitude.floor, rest = ((magnitude - Rational(whole)) * Rational(Self.ten(digits + before))).floor.description
        let all = String(repeating: "0", count: digits + before - rest.count) + rest
        return "\(whole).\(all.prefix(before))\\overline{\(all.suffix(digits))}"
    }
}

enum Printer {
    /// How tightly an expression holds together.
    private enum Level: Int, Comparable {
        case sum, negative, product, power, atom
        static func < (a: Level, b: Level) -> Bool { a.rawValue < b.rawValue }
    }

    private static func level(_ e: Expr) -> Level {
        switch e {
        case .sum(let all): return all.count == 1 ? level(all[0]) : .sum
        case .negative: return .negative
        case .number(let value): return value.isNegative ? .negative : value.isInteger || value.repeatingDigits != nil ? .atom : .product
        case .decimal(let value, _): return value.isNegative ? .negative : .atom
        case .product(let all): return all.count == 1 ? level(all[0]) : all.count == 2 && all[1].unitFactor != nil ? .atom : .product
        case .series(_, by: Expr.dots, _, _, _): return .sum
        case .derivative, .integral, .limit, .series: return .product
        case .quotient, .list(.mixed, _): return .power
        case .list(.ratio, _): return .sum
        case .power, .degrees, .transpose: return .power
        case .function(.factorial, _): return .power
        case .list(.mod, _): return .sum
        case .function(.abs, _), .function(.floor, _), .function(.ceil, _), .function(.conjugate, _): return .atom
        case .function, .log: return .product
        case .cross: return .product
        default: return .atom
        }
    }

    private static func text(_ e: Expr, atLeast needed: Level) -> String {
        level(e) >= needed ? text(e) : "\\left(" + text(e) + "\\right)"
    }

    /// Behind a sign, where a number that is negative itself needs brackets: `-(-1)\cdot 2`.
    private static func behindSign(_ e: Expr) -> String {
        guard case .product(let all) = e, all.count > 1, level(all[0]) == .negative else { return text(e, atLeast: .product) }
        return join("\\left(" + text(all[0]) + "\\right)", product(Array(all.dropFirst()), isFirst: false))
    }

    /// `x^{\prime}` for the name `\primed{x}` and `P(X=2)` for `\event{P(X=2)}`, wherever they stand in a text.
    static func readable(_ text: String) -> String {
        guard let start = [text.range(of: "\\primed{"), text.range(of: "\\event{")].compactMap({ $0 }).min(by: { $0.lowerBound < $1.lowerBound }) else { return text }
        var depth = 1
        guard let end = text[start.upperBound...].firstIndex(where: { c in
            depth += c == "{" ? 1 : c == "}" ? -1 : 0
            return depth == 0
        }) else { return text }
        let isPrimed = text[start].dropFirst().first == "p"
        return text[..<start.lowerBound] + text[start.upperBound..<end] + (isPrimed ? "^{\\prime}" : "") + readable(String(text[text.index(after: end)...]))
    }

    /// The sign as a factor of its own: `12^{\circ}` is 12 of them.
    static let degreeSign = Expr.variable("^{\\circ}")

    static func text(_ e: Expr) -> String {
        switch e {
        case .number(let value): return value.repeatingDigits.map { (value.isNegative ? "-" : "") + $0 } ?? number(value)
        case .decimal(let value, let places): return decimal(value, places: places)
        case .constant(let constant): return constant.rawValue
        case degreeSign: return "1^{\\circ}"
        case .variable(let name): return readable(name)
        case .plusMinus: return "\\pm1"
        case .sum(let terms): return sum(terms)
        case .negative(let a): return "-" + behindSign(a)
        case .product(let factors):
            if factors.count == 2, let factor = factors[1].unitFactor, let value = factors[0].fractionValue { return (value * factor).decimalPlaces.map { decimal(value * factor, places: $0) } ?? number(value * factor) }
            return product(factors)
        case .quotient(let share, .power(10, 2)): return text(share, atLeast: .atom) + "\\%"
        case .quotient(let a, let b): return "\\frac{\(text(a))}{\(text(b))}"
        case .power(let a, let b):
            // \sin^{2}x
            if case .function(let name, let inner) = a, name.isTrigonometric || [.ln, .log, .sinh, .cosh, .tanh].contains(name), let n = b.int, n > 1 {
                return command(name) + "^{\(n)}" + argument(inner)
            }
            var base = text(a, atLeast: .atom)
            if case .apply(_, let primes, _) = a, primes > 0 { base = "\\left(\(base)\\right)" }
            if case .root = a { base = "\\left(\(base)\\right)" }
            return base + "^{\(text(b))}"
        case .root(let a, let index): return (index == .two ? "\\sqrt" : "\\sqrt[\(text(index))]") + "{\(text(a))}"
        case .function(.abs, let a): return "\\left|\(text(a))\\right|"
        case .function(.floor, let a): return "\\lfloor \(text(a))\\rfloor"
        case .function(.ceil, let a): return "\\lceil \(text(a))\\rceil"
        case .function(.factorial, let a): return text(a, atLeast: .atom) + "!"
        case .function(.conjugate, let a): return "\\overline{\(text(a))}"
        case .function(let name, let a): return command(name) + argument(a)
        case .log(let base, let a): return "\\log_{\(text(base))}" + argument(a)
        case .list(.mixed, let all): return text(all[0]) + text(all[1])
        case .list(.ratio, let all): return all.map { text($0, atLeast: .power) }.joined(separator: ":")
        case .list(.mod, let all) where all.count == 2: return text(all[0], atLeast: .negative) + "\\bmod " + text(all[1], atLeast: .power)
        case .list(let name, let all):
            let inner = "\\left(" + all.map { text($0) }.joined(separator: ",") + "\\right)"
            return (name == .lcm ? "\\operatorname{lcm}" : "\\" + name.rawValue) + inner
        case .degrees(let a): return text(a, atLeast: .atom) + "^{\\circ}"
        case .apply(let name, let primes, let arguments): return apply(name, primes, arguments)
        case .derivative(let a, let name, let order):
            let power = order == 1 ? "" : "^{\(order)}"
            return "\\frac{d\(power)}{d\(name)\(power)}" + "\\left(" + text(a) + "\\right)"
        case .integral(let a, let name, let from, let to):
            let bounds = from.flatMap { from in to.map { "_{\(text(from))}^{\(text($0))}" } } ?? ""
            return "\\int\(bounds) " + (a == .one ? "" : text(a, atLeast: .product) + "\\,") + "d\(name)"
        case .limit(let a, let name, let to, let side):
            return "\\lim_{\(name)\\to \(text(to))\(side == 0 ? "" : side > 0 ? "^{+}" : "^{-}")}" + text(a, atLeast: .product)
        case .series(let a, let name, let from, let to, let isProduct):
            if let (first, second, last) = e.withDots { return sum([first, second]) + "+\\cdots" + (level(last) == .negative ? "" : "+") + text(last) }
            return "\(isProduct ? "\\prod" : "\\sum")_{\(name)=\(text(from))}^{\(text(to))}" + text(a, atLeast: .product)
        case .binomial(let a, let b): return "\\binom{\(text(a))}{\(text(b))}"
        case .evaluated(let a, let name, let from, let to):
            return "\\left[\(text(a))\\right]" + (from.map { "_{\(text($0))}^{\(text(to))}" } ?? "_{\(name)=\(text(to))}")
        case .matrix(let rows): return "\\begin{pmatrix}" + rows.map { $0.map { text($0) }.joined(separator: "&") }.joined(separator: "\\\\") + "\\end{pmatrix}"
        case .transpose(let a): return text(a, atLeast: .atom) + "^{T}"
        case .determinant(let a):
            if case .matrix(let rows) = a {
                return "\\begin{vmatrix}" + rows.map { $0.map { text($0) }.joined(separator: "&") }.joined(separator: "\\\\") + "\\end{vmatrix}"
            }
            return "\\det" + (a.name == nil ? "\\left(\(text(a))\\right)" : argument(a))
        case .cross(let a, let b): return text(a, atLeast: .power) + "\\times " + text(b, atLeast: .power)
        case .piecewise(let pieces):
            return "\\begin{cases}" + pieces.map { piece in
                var condition = ""
                for (i, side) in piece.sides.enumerated() { condition += (i > 0 ? piece.relations[i - 1].rawValue + " " : "") + text(side) }
                return text(piece.value) + "&" + (condition.isEmpty ? "\\text{otherwise}" : condition)
            }.joined(separator: "\\\\") + "\\end{cases}"
        }
    }

    // MARK: Parts

    static func number(_ value: Rational) -> String {
        value.isInteger ? "\(value.top)" : "\(value.isNegative ? "-" : "")\\frac{\(value.top.magnitude)}{\(value.bottom)}"
    }

    static func decimal(_ value: Rational, places: Int) -> String {
        guard places > 0, let scale = Rational(10).raised(to: places), (value * scale).isInteger else { return number(value) }
        let digits = "\((value * scale).top.magnitude)"
        let padded = String(repeating: "0", count: max(0, places + 1 - digits.count)) + digits
        return (value.isNegative ? "-" : "") + padded.dropLast(places) + "." + padded.suffix(places)
    }

    private static func sum(_ terms: [Expr]) -> String {
        guard !terms.isEmpty else { return "0" }
        var result = ""
        for (i, term) in terms.enumerated() {
            let factors = term.factors
            if factors.first == .plusMinus || factors.first == .negative(.plusMinus) {
                result += (factors.first == .plusMinus ? "\\pm " : "\\mp ") + text(.times(Array(factors.dropFirst())), atLeast: .product)
                continue
            }
            if case .negative(let size) = term { result += "-" + behindSign(size) }
            else if case let (isNegative, size) = term.unsigned, isNegative { result += "-" + behindSign(size) }
            else { result += i > 0 ? "+" + behindSign(term) : text(term) }
        }
        return result
    }

    private static func product(_ factors: [Expr], isFirst: Bool = true) -> String {
        var result = ""
        var factors = factors
        // `\pm 3`, and `\pm 2\cdot 3` for `2\cdot(\pm 3)`
        if let i = factors.firstIndex(where: { $0.factors[0] == .plusMinus }), i > 0 { factors = [.plusMinus] + factors[..<i] + factors[i].factors.dropFirst() + factors[(i + 1)...] }
        if factors.count > 1, factors[0] == .plusMinus || factors[0] == .negative(.plusMinus) {
            result = factors[0] == .plusMinus ? "\\pm " : "\\mp "
            factors.removeFirst()
        }
        for (i, factor) in factors.enumerated() {
            if i == 0, isFirst {
                // A minus in front of the whole product needs no brackets.
                result = join(result, text(factor, atLeast: .negative))
                continue
            }
            if factor == degreeSign { result += "^{\\circ}"; continue }
            var next = text(factor, atLeast: needsBrackets(factor, isLast: i == factors.count - 1) ? .atom : .product)
            if level(factor) == .negative { next = "\\left(" + text(factor) + "\\right)" }
            // Two numbers next to each other would read as one, and `\sin x y` as the sine of both.
            let isNegativeNumber = level(factor) == .negative && startsWithNumber(factor.unsigned.1) && i > 0 && factors[i - 1].unsigned.1.rational != nil
            // 135\cdot \frac{\pi}{180} would read as a mixed number.
            let isNumberInFront = { if case .quotient = factor { return i > 0 && factors[i - 1].rational != nil && factor.variables.isEmpty } else { return false } }()
            let needsDot = startsWithNumber(factor) || isNegativeNumber || isNumberInFront || i > 0 && (endsOpen(factors[i - 1]) && !startsFunction(factor) || repeats(factors[i - 1], factor))
            result = needsDot ? result + "\\cdot " + next : join(result, next)
        }
        return result
    }

    private static func needsBrackets(_ e: Expr, isLast: Bool) -> Bool {
        switch e {
        case .integral, .limit, .series, .derivative: return !isLast
        case .number(let value): return !value.isInteger
        default: return false
        }
    }

    private static func startsWithNumber(_ e: Expr) -> Bool {
        switch e {
        case .number, .decimal, .degrees, .list(.mixed, _): return true
        case .quotient(let a, let b): return a.rational != nil && (b.rational != nil || e.percentage != nil)
        case .power(let a, _): return startsWithNumber(a)
        case .product(let all): return all.first.map(startsWithNumber) ?? false
        case .function(.factorial, let a): return startsWithNumber(a)
        default: return false
        }
    }

    /// `2x\cdot x` and `e^{2x}\cdot e^{3x}`: the same letter again; `\frac{5}{x}\cdot\frac{x}{10}`.
    private static func repeats(_ a: Expr, _ b: Expr) -> Bool {
        func base(_ e: Expr) -> Expr { if case .power(let a, _) = e { return a } else { return e } }
        if case .product(let all) = a { return all.last.map { repeats($0, b) } ?? false }
        if case .product(let all) = b { return all.first.map { repeats(a, $0) } ?? false }
        if case .quotient = a, case .quotient = b { return true }
        // \vec{a}\cdot\vec{b}
        if let p = a.name, let q = b.name, [p, q].allSatisfy({ $0.hasPrefix("\\vec{") || $0.hasPrefix("\\mathbf{") }) { return true }
        // \frac{1}{x}\cdot x
        if case .quotient(_, let below) = a, below.factors.contains(where: { base($0) == base(b) }) { return true }
        return (base(a).name != nil || base(a) == .e) && base(a) == base(b)
    }

    private static func startsFunction(_ e: Expr) -> Bool {
        switch e {
        case .function(let name, _): return ![.abs, .floor, .ceil, .factorial, .conjugate].contains(name)
        case .log: return true
        case .power(let a, let n): return startsFunction(a) && n.int ?? 0 > 1
        default: return false
        }
    }

    /// `\sin x` goes on with whatever comes next.
    private static func endsOpen(_ e: Expr) -> Bool {
        switch e {
        case .function(let name, let a):
            if [.abs, .floor, .ceil, .factorial, .conjugate].contains(name) { return false }
            return !argument(a).hasSuffix("\\right)")
        case .log(_, let a): return !argument(a).hasSuffix("\\right)")
        case .power(.function(let name, let a), let n) where (name.isTrigonometric || [.ln, .log, .sinh, .cosh, .tanh].contains(name)) && n.int ?? 0 > 1: return !argument(a).hasSuffix("\\right)")
        case .product(let all): return all.last.map(endsOpen) ?? false
        default: return false
        }
    }

    private static func command(_ name: MathFunction) -> String {
        switch name {
        case .arcsec, .arccsc, .arccot, .sech, .csch, .arsinh, .arcosh, .artanh: return "\\operatorname{\(name.rawValue)}"
        default: return "\\" + name.rawValue
        }
    }

    /// `x`, `2x` and fractions go without brackets behind a function.
    private static func argument(_ e: Expr) -> String {
        // \ln\frac{x}{3} rather than \ln\frac{1}{3}x
        if case .product(let all) = e, all.count > 1, let number = all[0].rational, !all[0].hasDecimals, !number.isInteger, !number.isNegative { return argument(.quotient(.multiply([Expr(Rational(number.top))] + all.dropFirst()), Expr(Rational(number.bottom)))) }
        func isPlain(_ e: Expr) -> Bool {
            switch e {
            case .number(let value): return !value.isNegative
            case .decimal, .constant, .degrees, .root, .function(.abs, _), .variable, .quotient: return true
            case .power(let a, _): return a.name != nil || a == .e
            case .product(let all):
                return all.count <= 3 && all.dropFirst().allSatisfy { $0.name != nil || $0 == .pi } && all.first.map { $0.rational != nil || $0.name != nil || $0 == .pi } == true
                    && all.first?.unsigned.isNegative == false
            default: return false
            }
        }
        let inner = text(e)
        guard isPlain(e) else { return "\\left(\(inner)\\right)" }
        return inner.first?.isLetter == true || inner.first?.isNumber == true ? " " + inner : inner
    }

    private static func apply(_ name: String, _ primes: Int, _ arguments: [Expr]) -> String {
        // `y'` is written like that, or as a fraction where the variable is not x.
        if arguments.count == 1, let by = arguments[0].name, primes > 0, !["f", "g", "h", "F", "G"].contains(name) {
            let power = primes == 1 ? "" : "^{\(primes)}"
            return "\\frac{d\(power)\(name)}{d\(by)\(power)}"
        }
        // y[n], a_{i}
        if name.hasSuffix("[") { return name + arguments.map { text($0) }.joined(separator: ",") + "]" }
        if name.hasSuffix("_") { return name + "{" + arguments.map { text($0) }.joined(separator: ",") + "}" }
        let marks = primes == 0 ? "" : primes <= 3 ? "^{" + String(repeating: "\\prime", count: primes) + "}" : "^{(\(primes))}"
        return name + marks + "\\left(" + arguments.map { text($0) }.joined(separator: ",") + "\\right)"
    }

    /// Joins two pieces and keeps a command apart from a letter behind it.
    static func join(_ a: String, _ b: String) -> String {
        guard let first = b.utf8.first, isLetter(first), endsInCommand(a) else { return a + b }
        return a + " " + b
    }

    private static func isLetter(_ c: UInt8) -> Bool { c >= 65 && c <= 90 || c >= 97 && c <= 122 }

    static func endsInCommand(_ text: String) -> Bool {
        var sawLetter = false
        for c in text.utf8.reversed() {
            if isLetter(c) { sawLetter = true } else { return c == 92 && sawLetter }
        }
        return false
    }
}

extension Expr {
    public var latex: String { Printer.text(self) }
}
