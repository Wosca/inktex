import Foundation

/// Writes an expression as LaTeX, the way it would be written by hand.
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
        case .number(let value): return value.isNegative ? .negative : value.isInteger ? .atom : .product
        case .product(let all): return all.count == 1 ? level(all[0]) : .product
        case .derivative, .integral, .limit, .series: return .product
        case .quotient: return .power
        case .power, .degrees, .transpose: return .power
        case .function(.factorial, _): return .power
        case .function(.abs, _), .function(.floor, _), .function(.ceil, _), .function(.conjugate, _): return .atom
        case .function, .log: return .product
        case .cross: return .product
        default: return .atom
        }
    }

    private static func text(_ e: Expr, atLeast needed: Level) -> String {
        level(e) >= needed ? text(e) : "\\left(" + text(e) + "\\right)"
    }

    static func text(_ e: Expr) -> String {
        switch e {
        case .number(let value): return number(value)
        case .decimal(let value, let places): return decimal(value, places: places)
        case .constant(let constant): return constant.rawValue
        case .variable(let name): return name.hasPrefix("\\primed{") ? name.dropFirst(8).dropLast() + "^{\\prime}" : name
        case .plusMinus: return "\\pm1"
        case .sum(let terms): return sum(terms)
        case .negative(let a): return "-" + text(a, atLeast: .product)
        case .product(let factors): return product(factors)
        case .quotient(let a, let b): return "\\frac{\(text(a))}{\(text(b))}"
        case .power(let a, let b):
            // \sin^{2}x
            if case .function(let name, let inner) = a, name.isTrigonometric || name == .ln || name == .log, let n = b.int, n > 1 {
                return command(name) + "^{\(n)}" + argument(inner)
            }
            var base = text(a, atLeast: .atom)
            if case .apply(_, let primes, _) = a, primes > 0 { base = "\\left(\(base)\\right)" }
            return base + "^{\(text(b))}"
        case .root(let a, let index): return (index == .two ? "\\sqrt" : "\\sqrt[\(text(index))]") + "{\(text(a))}"
        case .function(.abs, let a): return "\\left|\(text(a))\\right|"
        case .function(.floor, let a): return "\\lfloor \(text(a))\\rfloor"
        case .function(.ceil, let a): return "\\lceil \(text(a))\\rceil"
        case .function(.factorial, let a): return text(a, atLeast: .atom) + "!"
        case .function(.conjugate, let a): return "\\overline{\(text(a))}"
        case .function(let name, let a): return command(name) + argument(a)
        case .log(let base, let a): return "\\log_{\(text(base))}" + argument(a)
        case .list(let name, let all):
            let inner = "\\left(" + all.map { text($0) }.joined(separator: ",") + "\\right)"
            return (name == .lcm || name == .mod ? "\\operatorname{\(name.rawValue)}" : "\\" + name.rawValue) + inner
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
            return "\\det" + argument(a)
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
            if case .product(let all) = term, let first = all.first, first == .plusMinus || first == .negative(.plusMinus) {
                result += (first == .plusMinus ? "\\pm " : "\\mp ") + text(.times(Array(all.dropFirst())), atLeast: .product)
                continue
            }
            let (isNegative, size) = term.unsigned
            if isNegative { result += "-" + text(size, atLeast: .product) } else {
                result += (i > 0 ? "+" : "") + text(term, atLeast: i > 0 ? .negative : .sum)
            }
        }
        return result
    }

    private static func product(_ factors: [Expr]) -> String {
        var result = ""
        var factors = factors
        // `\pm 3`
        if factors.count > 1, factors[0] == .plusMinus || factors[0] == .negative(.plusMinus) {
            result = factors[0] == .plusMinus ? "\\pm " : "\\mp "
            factors.removeFirst()
        }
        for (i, factor) in factors.enumerated() {
            if i == 0 {
                // A minus in front of the whole product needs no brackets.
                result = join(result, text(factor, atLeast: .negative))
                continue
            }
            var next = text(factor, atLeast: needsBrackets(factor, isLast: i == factors.count - 1) ? .atom : .product)
            if level(factor) == .negative { next = "\\left(" + text(factor) + "\\right)" }
            // Two numbers next to each other would read as one, and `\sin x y` as the sine of both.
            let needsDot = startsWithNumber(factor) || endsOpen(factors[i - 1]) && !startsFunction(factor)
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
        case .number, .decimal, .degrees: return true
        case .quotient(let a, let b): return a.rational != nil && b.rational != nil
        case .power(let a, _): return startsWithNumber(a)
        case .product(let all): return all.first.map(startsWithNumber) ?? false
        case .function(.factorial, let a): return startsWithNumber(a)
        default: return false
        }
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
        case .power(.function(let name, let a), let n) where name.isTrigonometric && n.int ?? 0 > 1: return !argument(a).hasSuffix("\\right)")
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
