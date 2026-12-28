import Foundation

/// Finds units in a line and puts one token such as `\unit{\text{ cm}}` in place of each.
///
/// `\text{cm}` is a unit wherever it stands. Plain letters may be a product as well: they count as a unit behind a number if they
/// mean nothing else on the page and the rest of the line fits.
struct UnitReader {
    struct Found: Equatable, Sendable {
        /// Units by their tokens.
        var units: [String: PhysicalUnit] = [:]
        /// Plain letters that were read as units, or could be.
        var letters: Set<String> = []
        /// The letters of each unit that would make sense as a product, too.
        var products: Set<Set<String>> = []
        /// Plain letters that count as units, and others that could.
        var hasPlain = false, hasDoubtful = false
    }

    struct Match {
        var unit: PhysicalUnit
        var range: Range<Int>
        var letters: Set<String> = []
        /// `\text{cm}`
        var isExplicit = false
        /// Letters that hardly ever are a product.
        var isCertain = false
        /// `m/s`, `kgm^{2}s^{-2}`
        var isCompound = false
    }

    private let tokens: [String]
    private let context: NameContext
    private let reading: Reading
    private(set) var found = Found()

    init(_ tokens: [String], _ context: NameContext, _ reading: Reading) { (self.tokens, self.context, self.reading) = (tokens, context, reading) }

    private static let prefix = "\\unit{"
    static func isUnit(_ token: String) -> Bool { token.hasPrefix(prefix) }
    /// `\text{ cm}` for `\unit{\text{ cm}}`
    static func latex(_ token: String) -> String { String(token.dropFirst(prefix.count).dropLast()) }
    private static func isUnitLetter(_ token: String) -> Bool { ExpressionParser.isLetter(token) || token == "\\Omega" || token == "\\mu" || token == "\\ell" }

    // MARK: Words

    /// Whether words behind these tokens may be a unit: `5\text{ m}`, but not `x_{\text{m}}`.
    static func mayFollow(_ tokens: [String]) -> Bool {
        guard let last = tokens.last else { return false }
        if ExpressionParser.isNumber(last) || isUnit(last) || ExpressionParser.isName(last) || ["}", ")", "]", "\\pi", "\\degree", "\\circ"].contains(last) { return true }
        let before = tokens.dropLast().last
        if last == "(" { return before == "/" && tokens.dropLast(2).last.map { isUnit($0) || $0 == "}" } == true }
        if last == "/" || last == "\\cdot" { return tokens.contains(where: isUnit) && before.map { isUnit($0) || $0 == "}" || ExpressionParser.isNumber($0) } == true }
        return last == "{" && (before == "\\frac" || before == "}" && (tokens.contains(where: isUnit) || isOne(tokens[...], at: tokens.count - 5)))
    }

    /// `\frac{1}{` behind a number, as in `60\,\frac{1}{\text{s}}`
    private static func isOne(_ tokens: ArraySlice<String>, at i: Int) -> Bool { i > 0 && ExpressionParser.isNumber(tokens[i - 1]) && tokens[i...].starts(with: ["\\frac", "{", "1", "}", "{"]) }

    /// The letters in `\text{kg m/s^{2}}` marked as units, if they all are.
    static func marked(_ words: [[String]], after tokens: [String]) -> [String]? {
        var result: [String] = []
        for word in words {
            var isRun = false
            for token in word {
                if isUnitLetter(token) {
                    if isRun { result[result.count - 1] = prefix + Printer.join(latex(result[result.count - 1]), token) + "}" } else { result.append(prefix + token + "}") }
                    isRun = true
                } else {
                    result.append(token)
                    isRun = false
                }
            }
        }
        // `5\text{ in m}`
        if words.count > 1, result.contains("\\unit{in}") { return nil }
        guard !result.isEmpty, result[0] != "\\frac", let match = match(result, at: 0), match.range.upperBound == result.count else { return nil }
        // `x\text{ in }...` is no inch.
        if result[0] == "\\unit{in}", let last = tokens.last, !ExpressionParser.isNumber(last) { return nil }
        return result
    }

    // MARK: The line

    /// The line with every unit as one token.
    mutating func read() -> [String] {
        var matches: [Match] = [], i = 0
        while i < tokens.count {
            let mayStart = Self.isUnit(tokens[i]) || context.readsUnits && isBehindNumber(i) && (Self.isUnitLetter(tokens[i]) || ["^", "\\degree", "\\frac"].contains(tokens[i]))
            guard mayStart || tokens[i] == "\\frac", let match = Self.match(tokens, at: i), mayStart || match.isExplicit else {
                i += 1
                continue
            }
            if match.isExplicit || isAtEnd(match.range.upperBound) { matches.append(match) }
            i = match.range.upperBound
        }
        guard !matches.isEmpty else { return tokens }
        let free = Set(tokens.indices.filter { i in ExpressionParser.isName(tokens[i]) && !matches.contains { $0.range.contains(i) } }.map { tokens[$0] })
        var accepted: [Match] = []
        let sides = sides, isSettled = matches.contains { !$0.isExplicit && fits($0, matches, sides) } || zip(matches, matches.dropFirst()).contains(where: isTime)
        for match in matches {
            if match.isExplicit { accepted.append(match); continue }
            // 2A is no current if A is a matrix.
            guard match.letters.isDisjoint(with: context.matrices), let isUnit = isUnit(match, among: matches, free, isSettled) else { continue }
            found.letters.formUnion(match.letters)
            if !match.isCompound { found.products.insert(match.letters) }
            if isUnit { found.hasPlain = true } else { found.hasDoubtful = true }
            if isUnit != reading.contains(isUnit ? .unitIsProduct : .letterIsUnit) { accepted.append(match) }
        }
        return replaced(accepted)
    }

    /// `2`, `10^{-19}`
    private func isBehindNumber(_ i: Int) -> Bool {
        guard i > 0 else { return false }
        if ExpressionParser.isNumber(tokens[i - 1]) { return !(i > 1 && (tokens[i - 2] == "_" || tokens[i - 2] == "^" && !(i > 2 && tokens[i - 3] == "10"))) }
        guard tokens[i - 1] == "}", let open = tokens[..<i].lastIndex(of: "{"), open > 1 else { return false }
        return tokens[open - 1] == "^" && tokens[open - 2] == "10"
    }

    private func isAtEnd(_ i: Int) -> Bool {
        guard i < tokens.count else { return true }
        let next = tokens[i]
        return Relation(rawValue: next) != nil || ["+", "-", "\\cdot", "\\times", "/", "\\div", ")", "}", "]", ",", ";", "\\Rightarrow", "\\rightarrow", "\\\\", "&", "\\vee", "\\quad", "\\pm", "\\Leftrightarrow"].contains(next) || next.first == "\"" || ExpressionParser.isNumber(next)
    }

    /// The parts between relations, commas and arrows.
    private var sides: [Range<Int>] {
        var result: [Range<Int>] = [], start = 0
        for i in tokens.indices where Relation(rawValue: tokens[i]) != nil || tokens[i] == "\\Rightarrow" || tokens[i] == "," {
            result.append(start..<i)
            start = i + 1
        }
        return result + [start..<tokens.count]
    }

    /// Whether plain letters behind a number are a unit; `nil` if that would make no sense at all.
    private func isUnit(_ match: Match, among all: [Match], _ free: Set<String>, _ isSettled: Bool) -> Bool? {
        // A side with other letters is a formula: 2mg-T
        guard let side = sides.first(where: { $0.contains(match.range.lowerBound) }), !side.contains(where: { i in ExpressionParser.isName(tokens[i]) && !all.contains { $0.range.contains(i) } }) else { return nil }
        // a(t) = 6t is a function of t.
        if tokens.indices.dropFirst(2).contains(where: { i in match.letters.contains(tokens[i]) && tokens[i - 1] == "(" && ExpressionParser.isName(tokens[i - 2]) && i + 1 < tokens.count && tokens[i + 1] == ")" }) { return nil }
        // So is s' = 3t^{2}.
        if match.letters.count == 1, tokens[sides[0]].last(where: { $0 != "}" }) == "\\prime" { return nil }
        // t^{2} = 2\frac{h}{g} with h and g on the page
        if match.isCompound, match.letters.isSubset(of: context.units.names), !isTypical(match, for: tokens[sides[0]]) { return nil }
        // 4km = 20 is an equation. In y' = -2t^{-3}, t is the letter from above.
        if match.isCertain, match.letters.count > 1 || match.letters.isDisjoint(with: context.units.names.union(free)) { return sides.count == 1 || !sides.allSatisfy { $0 == side || $0.count == 1 && ExpressionParser.isNumber(tokens[$0.lowerBound]) } }
        // 3m+2 is no length.
        if isSum(side, all) { return nil }
        // 4s = 12cm is about a side s.
        func isAlone(_ m: Match) -> Bool { sides.contains { $0.lowerBound + 1 == m.range.lowerBound && $0.upperBound == m.range.upperBound } }
        if isAlone(match), !isName(tokens[sides[0]]), all.contains(where: { $0.unit.powers != match.unit.powers && isAlone($0) }) { return false }
        let others = all.filter { $0.range != match.range }, sure = others.filter { $0.isExplicit || $0.isCertain }
        // s = 20m/s\cdot 5s
        if sure.contains(where: { $0.letters.isSuperset(of: match.letters) }) { return true }
        // t = 100s, even if there is a distance s
        if match.letters.isDisjoint(with: free), isTypical(match, for: tokens[sides[0]]), fits(match, all, sides) { return true }
        // In t-1 = 2t it is the same letter twice.
        if !match.letters.isDisjoint(with: free), !isName(tokens[sides[0]]) { return nil }
        if !match.letters.isDisjoint(with: context.units.names) || !match.letters.isDisjoint(with: free) { return false }
        // 3l = 3000ml, 5m 30s
        if isSettled || !sure.isEmpty || !context.units.letters.isDisjoint(with: match.letters) || others.contains(where: { $0.unit.powers == match.unit.powers && $0.unit.scale != match.unit.scale }) { return true }
        return ["=", "\\approx"].contains(tokens[0]) && context.isCalculation
    }

    /// Whether some terms have a unit and others do not.
    private func isSum(_ side: Range<Int>, _ all: [Match]) -> Bool {
        let signs = side.filter { i in (tokens[i] == "+" || tokens[i] == "-") && i > side.lowerBound && tokens[i - 1] != "{" }.count
        return signs > 0 && all.filter { side.contains($0.range.lowerBound) }.count <= signs
    }

    /// Hours, minutes and seconds side by side
    private func isTime(_ a: Match, _ b: Match) -> Bool {
        guard a.range.upperBound + 1 == b.range.lowerBound, ExpressionParser.isNumber(tokens[a.range.upperBound]) else { return false }
        return [a, b].allSatisfy { ["h", "m", "s"].contains(tokens[$0.range.lowerBound]) && $0.range.count == 1 }
    }

    /// Whether the other side of the relation speaks for a unit: `F = 15N`, `I = \frac{12}{4} = 3A`, `P = 230V\cdot 2A`.
    private func fits(_ match: Match, _ all: [Match], _ sides: [Range<Int>]) -> Bool {
        guard sides.count > 1, isName(tokens[sides[0]]), let own = sides.first(where: { $0.contains(match.range.lowerBound) }) else { return false }
        if isTypical(match, for: tokens[sides[0]]) { return true }
        return sides.contains { side in
            guard side != own, !side.isEmpty else { return false }
            return !side.contains { ExpressionParser.isName(tokens[$0]) } && side.filter { ExpressionParser.isNumber(tokens[$0]) }.count > 1
        }
    }

    /// `15N` for `F`
    private func isTypical(_ match: Match, for name: ArraySlice<String>) -> Bool {
        name.first { $0 != "\\Delta" }.map { isName(name) && PhysicalUnit.isTypical($0, for: match.unit.powers) } ?? false
    }

    /// `F`, `v_{0}`, `\Delta t`
    private func isName(_ side: ArraySlice<String>) -> Bool {
        let rest = side.first == "\\Delta" ? side.dropFirst() : side
        guard let first = rest.first, ExpressionParser.isName(first) else { return false }
        return rest.count == 1 || rest.dropFirst().first == "_" && (rest.count == 3 || rest.last == "}" && !rest.contains("^"))
    }

    // MARK: Replacing

    private mutating func replaced(_ matches: [Match]) -> [String] {
        var matches = matches, joined: Set<Int> = []
        let (metre, minute) = (PhysicalUnit.atoms["m"]!, PhysicalUnit.atoms["min"]!)
        // 2h 30m, 5m 30s: hours, minutes and seconds side by side
        for k in matches.indices.dropLast() where matches[k + 1].range.lowerBound == matches[k].range.upperBound + 1 && ExpressionParser.isNumber(tokens[matches[k].range.upperBound]) {
            let a = matches[k].unit, b = matches[k + 1].unit
            func isMetre(_ unit: PhysicalUnit) -> Bool { unit.powers == metre.powers && unit.scale == .one }
            if isMetre(b), a.powers == minute.powers, a.scale == 3600 { (matches[k + 1].unit.powers, matches[k + 1].unit.scale) = (minute.powers, minute.scale) }
            if isMetre(a), b.powers == minute.powers, b.scale == .one { (matches[k].unit.powers, matches[k].unit.scale) = (minute.powers, minute.scale) }
            if matches[k].unit.powers == matches[k + 1].unit.powers, matches[k].unit.scale > matches[k + 1].unit.scale { joined.insert(k) }
        }
        var result: [String] = [], i = 0
        for (k, match) in matches.enumerated() {
            result += tokens[i..<match.range.lowerBound]
            if joined.contains(k), !joined.contains(k - 1) { result.insert("(", at: result.count - 1) }
            let token = Self.prefix + match.unit.latex + "}"
            result.append(token)
            found.units[token] = match.unit
            if joined.contains(k) { result.append("+") } else if joined.contains(k - 1) { result.append(")") }
            i = match.range.upperBound
        }
        return result + tokens[i...]
    }

    // MARK: One unit

    /// `km/h`, `ms^{-2}`, `\frac{m}{s}`, `^{\circ}C`. More units side by side are allowed below a fraction bar: `\frac{J}{kgK}`.
    static func match(_ tokens: [String], at start: Int, isDivisor: Bool = false) -> Match? {
        if tokens[start] == "\\frac" { return fraction(tokens, at: start) }
        if let end = degree(tokens, at: start) {
            guard end < tokens.count, tokens[end] == "C" || tokens[end] == "\\unit{C}" else { return nil }
            var unit = PhysicalUnit.atoms["°C"]!
            unit.latex = "^{\\circ}\\text{C}"
            return Match(unit: unit, range: start..<(end + 1), isExplicit: tokens[end] != "C", isCertain: true)
        }
        var result = Match(unit: .none, range: start..<start, isExplicit: isUnit(tokens[start])), i = start
        var isBelow = false, atoms: [String] = [], hasSlash = false, hasNegative = false, count = 0, text = Text()
        while i < tokens.count {
            var next = i, separator = ""
            if i > start {
                // J/(kg K)
                if tokens[i] == "/", !hasSlash, i + 2 < tokens.count, tokens[i + 1] == "(", let bottom = match(tokens, at: i + 2, isDivisor: true), bottom.isExplicit == result.isExplicit, bottom.range.upperBound < tokens.count, tokens[bottom.range.upperBound] == ")" {
                    result.unit = result.unit.times(bottom.unit.raised(to: -1))
                    result.letters.formUnion(bottom.letters)
                    text.divide(by: bottom.unit.latex)
                    (hasSlash, i) = (true, bottom.range.upperBound + 1)
                    break
                }
                separator = result.isExplicit ? " " : ""
                if tokens[i] == "/", !hasSlash { (next, separator, isBelow) = (i + 1, "/", true) } else if tokens[i] == "\\cdot", result.isExplicit || atoms.last.map({ $0.first!.isUppercase || $0.count > 1 }) == true { (next, separator) = (i + 1, " ") }
            }
            guard next < tokens.count, isUnit(tokens[next]) || isUnitLetter(tokens[next]), isUnit(tokens[next]) == result.isExplicit else { break }
            var run: [String], end = next + 1
            if result.isExplicit { run = letters(latex(tokens[next])) } else {
                while end < tokens.count, isUnitLetter(tokens[end]) { end += 1 }
                run = Array(tokens[next..<end])
            }
            var power = 1
            if let exponent = exponent(tokens, at: end) { (power, end) = exponent }
            guard var parts = split(run) else { break }
            // ms^{-1} is a metre per second.
            if power < 0, parts == ["ms"] { parts = ["m", "s"] }
            result.letters.formUnion(run)
            for (k, name) in parts.enumerated() {
                let n = k == parts.count - 1 ? power : 1
                result.unit = result.unit.times(PhysicalUnit.atoms[name]!.raised(to: isBelow ? -n : n))
                text.add(name, n, separator: k == 0 ? separator : result.isExplicit && parts != ["m", "s"] ? " " : "")
            }
            atoms += parts
            count += 1
            hasSlash = hasSlash || separator == "/"
            hasNegative = hasNegative || power < 0
            i = end
        }
        let isPair = atoms.count == 2 && PhysicalUnit.pairs.contains(atoms.joined(separator: " ")), isRow = result.isExplicit ? count > 1 : isDivisor && atoms.contains(where: PhysicalUnit.certain.contains)
        guard !atoms.isEmpty, atoms.count == 1 || hasSlash || hasNegative || isPair || isRow else { return nil }
        result.isCompound = hasNegative || hasSlash
        result.isCertain = result.isCompound || atoms.count > 1 || PhysicalUnit.certain.contains(atoms[0])
        result.range = start..<i
        result.unit.latex = text.closed
        return result
    }

    private static func fraction(_ tokens: [String], at start: Int) -> Match? {
        if isOne(tokens[...], at: start), start + 5 < tokens.count, isUnit(tokens[start + 5]), let bottom = match(tokens, at: start + 5, isDivisor: true), bottom.range.upperBound < tokens.count, tokens[bottom.range.upperBound] == "}" {
            var unit = bottom.unit.raised(to: -1)
            unit.latex = "\\,\\frac{1}{\(bottom.unit.latex)}".replacingOccurrences(of: "{\\text{ ", with: "{\\text{")
            return Match(unit: unit, range: start..<(bottom.range.upperBound + 1), isExplicit: true, isCertain: true, isCompound: true)
        }
        guard start + 4 < tokens.count, tokens[start + 1] == "{", let top = match(tokens, at: start + 2), top.range.upperBound + 2 < tokens.count, tokens[top.range.upperBound] == "}", tokens[top.range.upperBound + 1] == "{" else { return nil }
        guard let bottom = match(tokens, at: top.range.upperBound + 2, isDivisor: true), bottom.range.upperBound < tokens.count, tokens[bottom.range.upperBound] == "}", top.isExplicit == bottom.isExplicit else { return nil }
        var unit = top.unit.times(bottom.unit.raised(to: -1))
        unit.latex = "\\,\\frac{\(top.unit.latex)}{\(bottom.unit.latex)}".replacingOccurrences(of: "{\\text{ ", with: "{\\text{")
        return Match(unit: unit, range: start..<(bottom.range.upperBound + 1), letters: top.letters.union(bottom.letters), isExplicit: top.isExplicit, isCertain: true, isCompound: true)
    }

    /// The end of `^{\circ}` or `\degree`.
    private static func degree(_ tokens: [String], at i: Int) -> Int? {
        if tokens[i] == "\\degree" { return i + 1 }
        guard tokens[i] == "^", i + 1 < tokens.count else { return nil }
        if ["\\circ", "\\degree"].contains(tokens[i + 1]) { return i + 2 }
        return i + 3 < tokens.count && tokens[i + 1] == "{" && ["\\circ", "\\degree"].contains(tokens[i + 2]) && tokens[i + 3] == "}" ? i + 4 : nil
    }

    private static func exponent(_ tokens: [String], at i: Int) -> (power: Int, end: Int)? {
        guard i + 1 < tokens.count, tokens[i] == "^" else { return nil }
        if let n = Int(small: tokens[i + 1]) { return (n, i + 2) }
        guard tokens[i + 1] == "{", let end = tokens[i...].firstIndex(of: "}"), let n = Int(small: tokens[(i + 2)..<end].joined()), abs(n) < 7 else { return nil }
        return (n, end + 1)
    }

    /// `kgm` is `kg` and `m`: as few units as possible, the longest first.
    private static func split(_ letters: [String]) -> [String]? {
        guard letters.count <= 14 else { return nil }
        if PhysicalUnit.atoms[name(letters[...])] != nil { return [name(letters[...])] }
        for length in stride(from: min(4, letters.count - 1), to: 0, by: -1) {
            let first = name(letters.prefix(length))
            if PhysicalUnit.atoms[first] != nil, let rest = split(Array(letters.dropFirst(length))) { return [first] + rest }
        }
        return nil
    }

    private static func name(_ letters: ArraySlice<String>) -> String { letters.reduce("", Printer.join) }

    /// The letters and commands in `\text{ kgm}` or `\mu m`.
    private static func letters(_ text: String) -> [String] {
        var result: [String] = [], isCommand = false
        for c in text {
            if c == "\\" { result.append("\\"); isCommand = true } else if c == " " { isCommand = false } else if isCommand { result[result.count - 1].append(c) } else { result.append(String(c)) }
        }
        return result
    }

    /// Upright letters with their exponents: `\text{ m/s}^{2}`.
    private struct Text {
        var latex = "", isOpen = false

        mutating func add(_ name: String, _ power: Int, separator: String) {
            if name.first == "\\" {
                close()
                latex += (latex.isEmpty ? "\\," : separator == " " ? "\\," : separator) + name.split(separator: " ")[0]
                let rest = name.split(separator: " ").dropFirst().joined()
                if !rest.isEmpty { latex += "\\text{\(rest)}" }
            } else {
                if !isOpen { latex += latex.isEmpty ? "\\text{ " : "\\text{"; isOpen = true }
                if name.hasSuffix("Omega"), let at = name.firstIndex(of: "\\") {
                    latex += separator + name[..<at] + "}" + name[at...]
                    isOpen = false
                } else { latex += separator + name }
            }
            if power != 1 {
                close()
                latex += "^{\(power)}"
            }
        }

        /// `\text{ J/(kg K)}`
        mutating func divide(by bottom: String) {
            close()
            latex += "/(" + bottom.replacingOccurrences(of: "\\text{ ", with: "\\text{") + ")"
        }

        var closed: String { isOpen ? latex + "}" : latex }

        private mutating func close() {
            if isOpen { latex += "}" }
            isOpen = false
        }
    }
}
