import Foundation

/// How the student writes numbers, angles, powers and divisions, so that hints and corrected lines look the same.
struct Style {
    /// `0.5` instead of `\frac{1}{2}`
    private(set) var hasDecimals = false
    /// `3\times 10^{8}`
    private(set) var hasPowersOfTen = false
    /// `55^{\circ}` instead of `\frac{11\pi}{36}`
    private(set) var hasDegrees = false
    /// `x^{\frac{1}{2}}` instead of `\sqrt{x}`
    private(set) var hasFractionalPowers = false
    /// `x^{-2}` instead of `\frac{1}{x^{2}}`
    private(set) var hasNegativePowers = false
    /// `\frac{5x}{6}` instead of `\frac{5}{6}x`
    private(set) var hasLettersAbove = false
    /// `2\vec i+3\vec j` instead of a column
    private var units: UnitVectors?
    private var exprs: [Expr] = []
    private var above: [Expr] = []
    /// The line and the one above in LaTeX.
    private var texts: [String] = []

    init() {}

    /// What the line itself does counts more than the line above.
    init(_ line: [Expr], above: [Expr], texts: [String], units: UnitVectors? = nil) {
        var new = Traits(), old = Traits()
        line.forEach { new.formUnion(Traits($0)) }
        above.forEach { old.formUnion(Traits($0)) }
        let both = new.union(old)
        hasDecimals = new.contains(.decimal) || old.contains(.decimal) && !new.contains(.fraction)
        hasPowersOfTen = both.contains(.powerOfTen)
        hasDegrees = both.contains(.degrees) && !new.contains(.pi)
        hasFractionalPowers = both.contains(.fractionalPower) && !new.contains(.root)
        // \frac{1}{\sqrt{x}} is written as one power.
        let isRaised = new.contains(.fractionalPower) && !new.contains(.root) && old.contains(.letterBelow)
        hasNegativePowers = new.contains(.negativePower) || (old.contains(.negativePower) || isRaised) && !new.contains(.letterBelow)
        hasLettersAbove = both.contains(.letterAbove) && (new.contains(.letterAbove) || !new.contains(.fractionInFront))
        (exprs, self.above, self.texts) = (line + above, above, texts)
        self.units = units.flatMap { units in line.contains { !$0.variables.isDisjoint(with: units.names) } ? units : nil }
    }

    private struct Traits: OptionSet {
        let rawValue: Int
        static let decimal = Traits(rawValue: 1), fraction = Traits(rawValue: 2), powerOfTen = Traits(rawValue: 4), degrees = Traits(rawValue: 8), pi = Traits(rawValue: 16)
        static let root = Traits(rawValue: 32), fractionalPower = Traits(rawValue: 64), negativePower = Traits(rawValue: 128), letterBelow = Traits(rawValue: 256)
        static let letterAbove = Traits(rawValue: 512), fractionInFront = Traits(rawValue: 1024)

        init(rawValue: Int) { self.rawValue = rawValue }

        init(_ e: Expr) {
            self = []
            if let share = e.percentage {
                formUnion(Traits(share))
                return
            }
            switch e {
            case .decimal(_, let places): if places > 0 { insert(.decimal) }
            case .constant(.pi): insert(.pi)
            case .degrees: insert(.degrees)
            case .root: insert(.root)
            case .quotient(.number, .number): insert(.fraction)
            case .quotient(let a, let below):
                if below.rational == nil { insert(.letterBelow) } else if a.contains(where: { if case .constant = $0 { return true } else { return $0.name != nil } }) { insert(.letterAbove) }
                if a.isPowerOfTen || below.isPowerOfTen { insert(.powerOfTen) }
            case .product(let all):
                if case .quotient(.number, .number) = all[0] { insert(.fractionInFront) }
                // 5\cdot 2^{3} = 10^{3} has none.
                if all.contains(where: \.isPowerOfTen) { insert(.powerOfTen) }
            case .power(let a, let n):
                if case .number(10) = a, let n = n.int, n < 0 { insert(.powerOfTen) }
                if let n = n.rational, !n.isInteger { insert(.fractionalPower) }
                if n.unsigned.isNegative { insert(.negativePower) }
            default: break
            }
            for child in e.children { formUnion(Traits(child)) }
        }
    }

    // MARK: Numbers

    /// The value with a point or a power of ten, exactly; `nil` where a whole number or a fraction is the usual way.
    func number(_ value: Rational) -> Expr? {
        guard hasDecimals || hasPowersOfTen, !value.isZero else { return nil }
        let size = value.magnitude, isLarge = size >= 100_000, isSmall = size < Rational(1, 1000)!
        if hasPowersOfTen, isLarge || isSmall, let short = Self.standardForm(size) { return value.isNegative ? .negative(short) : short }
        guard !size.isInteger, let places = size.decimalPlaces, places <= 8, (size * Rational(10).raised(to: places)!).top < 100_000_000 else { return nil }
        return value.isNegative ? .negative(.decimal(size, places: places)) : .decimal(size, places: places)
    }

    /// `4.8\cdot 10^{-11}`, if that is exact with a few digits.
    static func standardForm(_ value: Rational, largestPlaces: Int = 6) -> Expr? {
        guard !value.isZero, !value.isNegative, value.bitWidth < 900, case var n = Int(clamped: log10(value.double).rounded(.down)), abs(n) < 250 else { return nil }
        func digits(_ n: Int) -> Rational? { Rational(10).raised(to: -n).map { value * $0 } }
        guard var m = digits(n) else { return nil }
        if m >= 10 { (n, m) = (n + 1, digits(n + 1)!) } else if m < 1 { (n, m) = (n - 1, digits(n - 1)!) }
        guard n != 0, let places = m.decimalPlaces, places <= largestPlaces else { return nil }
        let power = Expr.power(.number(10), Expr(n))
        return m.isOne ? power : .product([places == 0 ? .number(m) : .decimal(m, places: places), power])
    }

    /// A value to some digits, without a power of ten if it is short enough.
    static func rounded(_ value: Double, digits: Int, isStandardForm: Bool) -> Expr? {
        guard value.isFinite, value != 0 else { return value == 0 ? .zero : nil }
        let size = abs(value), n = Int(clamped: log10(size).rounded(.down)), isStandard = isStandardForm || n >= 7 || n < -4
        let places = max(0, digits - 1 - n)
        var result: Expr?
        if isStandard {
            guard let m = Rational(size / pow(10, Double(n)), places: digits - 1), let power = Rational(10).raised(to: n) else { return nil }
            // 1.07\cdot 10^{301} is too long for the exact way.
            result = standardForm(m * power, largestPlaces: digits) ?? (n == 0 ? .number(m) : .product([.decimal(m, places: m.decimalPlaces ?? digits - 1), .power(.number(10), Expr(n))]))
        } else if let short = Rational(size, places: min(places, 12)) {
            // 15.0 for 15.04 says that it is rounded.
            let isRounded = places > 0 && abs(size - short.double) > size * 1e-9
            result = short.isInteger ? isRounded ? .decimal(short, places: places) : .number(short) : .decimal(short, places: short.decimalPlaces ?? places)
        }
        return value < 0 ? result.map { .negative($0) } : result
    }

    // MARK: Signs

    /// Round brackets such as `(4,6)` stand for points, not for columns of a matrix.
    var hasPoints: Bool {
        if units != nil { return true }
        guard !texts.contains(where: { $0.contains("matrix") || $0.contains("array") }) else { return false }
        return !texts.contains { $0.contains("vec") } || texts.contains { $0.contains(",") }
    }

    /// `(1,2)` with nothing to show that it is a vector
    var hasPairs: Bool { units == nil && !texts.contains { text in ["matrix", "array", "vec"].contains(where: text.contains) } }

    /// The order of the letters in the line above and in the line itself.
    struct Letters {
        /// Where a letter first stands.
        fileprivate(set) var places: [String: Int] = [:]
        /// `xh` for whoever writes a product in this order.
        fileprivate(set) var products = Set<[String]>()

        /// Letters that keep their place in the alphabet.
        private static let usual: Set<String> = ["x", "y", "z"]

        /// As the student has them: `x^{2}+2xh+h^{2}`. Else alphabetical, small letters first, so that a constant `C` comes last.
        func precedes(_ a: String, _ b: String) -> Bool {
            if a == b { return false }
            if let i = places[a] ?? places[b].map({ _ in Int.max }) { return i < places[b] ?? Int.max }
            func rank(_ s: String) -> Int { s.first?.isLowercase == true ? 0 : s.first == "\\" ? 1 : 2 }
            return rank(a) != rank(b) ? rank(a) < rank(b) : a < b
        }

        func precedes(_ a: String, inProductWith b: String) -> Bool {
            // u'v+uv'
            if a.hasSuffix("\\prime}") != b.hasSuffix("\\prime}"), let p = a.first, let q = b.first, p.isLetter, q.isLetter { return p == q ? b.hasSuffix("\\prime}") : p < q }
            let isUsual = products.contains([a, b])
            if isUsual != products.contains([b, a]) { return isUsual }
            return Self.usual.contains(a) && Self.usual.contains(b) ? a < b : precedes(a, b)
        }
    }

    var letters: Letters {
        var result = Letters()
        func walk(_ e: Expr) {
            if case .variable(let name) = e, result.places[name] == nil { result.places[name] = result.places.count }
            if case .product(let all) = e {
                let names = all.compactMap { factor in if case .power(let a, _) = factor { return a.name } else { return factor.name } }
                for (i, a) in names.enumerated() { for b in names.dropFirst(i + 1) where a != b { result.products.insert([a, b]) } }
            }
            e.children.forEach(walk)
        }
        above.forEach(walk)
        exprs.forEach(walk)
        return result
    }

    /// Numbers below an exponent with letters: `10` in `10^{x+2}`, `1.2` in `1.2^{t}`, and in `\log x` as well.
    var bases: [Expr] {
        var result: [Expr] = []
        func note(_ base: Expr) {
            guard let value = base.rational, !value.isNegative, !value.isZero, !value.isOne, !result.contains(base) else { return }
            result.append(base)
        }
        func walk(_ e: Expr) {
            switch e {
            case .power(let a, let n) where !n.variables.isEmpty: note(a)
            case .function(.log, _): note(10)
            case .log(let base, _): note(base)
            default: break
            }
            e.children.forEach(walk)
        }
        exprs.forEach(walk)
        return result
    }

    private static func withoutWords(_ text: String) -> String {
        text.contains("\\text") ? text.replacingOccurrences(of: "\\\\text\\{[^{}]*\\}", with: "", options: .regularExpression) : text
    }

    /// Quotients that were written with a sign, such as `12\div 3`.
    var divisions: Set<Expr> {
        // The slash in \text{m/s} divides units, not numbers.
        let texts = texts.map(Self.withoutWords)
        guard texts.contains(where: { text in ["\\div", "/", ":"].contains(where: text.contains) }) else { return [] }
        let hasBars = texts.contains { $0.contains("frac") }
        // \frac{x^2}{y}, \frac{x^{2}}{y} and \frac23
        func bare(_ text: String) -> String { ["\\left", "\\right", "\\cdot"].reduce(text) { $0.replacingOccurrences(of: $1, with: "") }.filter { !" {}".contains($0) } }
        let plain = hasBars ? texts.map(bare) : []
        var result = Set<Expr>()
        func walk(_ e: Expr) {
            if case .quotient(let a, let b) = e {
                let bar = hasBars ? bare("frac" + a.latex + b.latex) : ""
                if !hasBars || !plain.contains(where: { $0.contains(bar) }), e.percentage == nil { result.insert(e) }
            }
            // 24:6:2
            if case .list(.ratio, _) = e { return walk(e.divided) }
            e.children.forEach(walk)
        }
        exprs.forEach(walk)
        return result
    }

    /// A text of ours with the signs of the student: `12\div 3`, `3\times 10^{8}`, `3\frac{1}{2}`, `(4,6)`.
    func written(_ text: String) -> String {
        var text = text
        if text.contains("\\frac") {
            let divisions = divisions
            for division in divisions.sorted(by: { $0.size() > $1.size() }) { text = Self.replacing(division.latex, in: text, with: written(division, divisions)) }
        }
        if text.contains("numerator") || text.contains("denominator"), !text.contains("\\frac"), texts.contains(where: { Self.withoutWords($0).contains(":") || $0.contains("\\div") }), !texts.contains(where: { $0.contains("frac") }), !divisions.isEmpty { text = Self.withoutFractionBar(text) }
        let hasDots = texts.contains { $0.contains("\\cdot") }
        if !hasDots, text.contains("\\cdot"), texts.contains(where: { $0.contains("\\times") }) { text = text.replacingOccurrences(of: "\\cdot", with: "\\times") }
        // 250\cdot(1-0.2)
        if hasDots, text.contains("\\left("), texts.contains(where: { $0.contains("\\cdot(") || $0.contains("\\cdot\\left(") || $0.contains("\\cdot (") }) { text = text.replacingOccurrences(of: #"(?<![_^0-9])([0-9.]*[0-9])\\left\("#, with: "$1\\\\cdot \\\\left(", options: .regularExpression) }
        let areBinomials = text.contains("pmatrix") && texts.contains { $0.contains("\\binom") } && !texts.contains { $0.contains("matrix") }
        if text.contains("pmatrix") {
            text = units?.written(text) ?? (hasPoints || areBinomials ? Self.coordinates(text, areBinomials: areBinomials) : text)
        }
        // The rules of logarithms with \log for whoever writes \log
        // The rules hold for every base, but the derivative needs the natural logarithm.
        if text.contains("$"), text.contains("\\ln"), !text.contains("derivative"), !texts.contains(where: { $0.contains("\\ln") }), let own = ["\\log", "\\lg"].first(where: { name in texts.contains { $0.contains(name) } }) {
            for rest in [" a", " b", "(ab)", "\\frac{a}{b}"] { text = text.replacingOccurrences(of: "\\ln" + rest, with: own + rest) }
        }
        return text
    }

    /// `24:36` has no numerator and no denominator.
    private static func withoutFractionBar(_ text: String) -> String {
        let words = [("is in the denominator", "is the divisor"), ("term of the numerator", "term in the brackets"), ("the numerator", "the first number"), ("the denominator", "the second number")]
        return words.reduce(text) { $0.replacingOccurrences(of: $1.0, with: $1.1) }
    }

    /// Whether the line names a remainder: `17:5 = 3 R 2`.
    var hasRemainders: Bool { texts.contains { $0.range(of: "[0-9 {}](R|r)", options: .regularExpression) != nil } }

    /// `12\div 3`, with brackets around a sum.
    private func written(_ division: Expr, _ divisions: Set<Expr>) -> String {
        guard case .quotient(let a, let b) = division else { return division.latex }
        let sign = texts.contains { $0.contains("\\div") } ? "\\div " : texts.contains { $0.contains(":") } ? ":" : "/"
        func part(_ e: Expr, isBelow: Bool) -> String {
            let isOpen: Bool
            switch e {
            case .sum, .negative: isOpen = true
            case .product: isOpen = isBelow
            case .quotient: isOpen = isBelow && divisions.contains(e)
            default: isOpen = false
            }
            let text = divisions.contains(e) ? written(e, divisions) : e.latex
            return isOpen ? "\\left(\(text)\\right)" : text
        }
        return part(a, isBelow: false) + sign + part(b, isBelow: true)
    }

    /// Replaces a fraction, with a dot where it stood right behind something. In front of a factor it stays, as `2:3\cdot b` could be `2:3b`.
    private static func replacing(_ part: String, in text: String, with new: String) -> String {
        guard text.contains(part) else { return text }
        let pieces = text.components(separatedBy: part)
        var result = pieces[0]
        for piece in pieces.dropFirst() {
            let isFree = piece.isEmpty || ["\\\\", "\\end", "\\cdot", "\\times", "\\right", "\\div", "\\leq", "\\geq", "\\neq", "\\approx", "\\,", "$", "+", "-", "=", "<", ">", "}", ",", ")", ":", "/", "&", " "].contains(where: piece.hasPrefix)
            guard isFree else { result += part + piece; continue }
            // \cos\frac{\pi}{3} goes on with brackets, 2\cdot\frac{1}{2} as it is.
            let word = result.reversed().prefix(while: \.isLetter).count, isCommand = word > 0 && result.dropLast(word).last == "\\"
            let isSign = isCommand && ["cdot", "times", "pm", "div", "leq", "geq", "neq", "approx", "equiv", "to"].contains(String(result.suffix(word)))
            if isCommand, !isSign, new.count > 1 {
                result += "\\left(\(new)\\right)" + piece
                continue
            }
            if !isSign, let last = result.last, last.isLetter || last.isNumber || last == "}" || last == ")", !result.hasSuffix("matrix}") { result += "\\cdot " }
            result += new + piece
        }
        return result
    }

    /// `\begin{pmatrix}4\\6\end{pmatrix}` as `\left(4,6\right)`, or as `\binom{4}{6}`
    private static func coordinates(_ text: String, areBinomials: Bool) -> String {
        guard !text.contains("&") else { return text }
        var result = "", rest = text[...]
        while let start = rest.range(of: "\\begin{pmatrix}"), let end = rest.range(of: "\\end{pmatrix}"), start.upperBound <= end.lowerBound {
            let entries = rest[start.upperBound..<end.lowerBound].components(separatedBy: "\\\\")
            result += rest[..<start.lowerBound] + (areBinomials && entries.count == 2 ? "\\binom{\(entries[0])}{\(entries[1])}" : "\\left(\(entries.joined(separator: ","))\\right)")
            rest = rest[end.upperBound...]
        }
        return result + rest
    }
}
