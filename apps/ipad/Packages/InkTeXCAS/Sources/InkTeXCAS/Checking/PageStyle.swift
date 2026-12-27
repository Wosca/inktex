import Foundation

/// How things are written on this page.
struct PageStyle: Equatable {
    /// Numbers look like `0,5`.
    var hasDecimalComma = false
    /// There were letters, not only plain numbers.
    var hasLetters = false
    /// Letters with a condition such as `x > 0` or `x \neq a`
    var bounded: Set<String> = []
    /// `2.3+4.5 = 26`: a low dot stands for "times".
    var hasLowDots = false
    /// Vectors are about, so `\binom` may be one.
    var hasColumns = false
    /// What `100\%` stand for, once a line such as `20\% = 50` has said so.
    var whole: Rational?
    /// The shares with this whole so far: 119 and 1 for `119\% = 238` and `1\% = 2`.
    var shares: [Rational] = []
    /// The line with the last one of them.
    var shareLine = -1
    /// The line above ended with an equals sign.
    var isOpen = false
    /// It said what is done next, so the line below is no new exercise.
    var hasOperation = false
    /// 2 if that was `|\cdot 2`
    var factor: Rational?
    /// What the words of the task ask for.
    var wanted: WantedForm?
    /// Functions and letters with another name than ours: `\lg` for `\log`, `\tg` for `\tan`, `\varphi` for `\phi`.
    private(set) var functions: [String: String] = [:]
    private static let names = ["\\lg": "\\log", "\\tg": "\\tan", "\\ctg": "\\cot", "\\cotg": "\\cot", "\\arctg": "\\arctan", "\\sen": "\\sin", "\\arcsen": "\\arcsin",
                                "\\varphi": "\\phi", "\\varepsilon": "\\epsilon", "\\vartheta": "\\theta", "\\varrho": "\\rho"]

    /// Greek letters in the form that was written last: `\varphi` for `\phi`.
    private(set) var letters: [String: String] = [:]
    private static let forms = ["\\varphi": "\\phi", "\\varepsilon": "\\epsilon", "\\vartheta": "\\theta", "\\varrho": "\\rho"]

    /// Learns from a line.
    mutating func note(_ line: Line, _ latex: String) {
        for (name, ours) in Self.names where latex.contains(name) { functions[ours] = name }
        for (name, ours) in Self.forms { if latex.contains(name) { letters[ours] = name } else if latex.contains(ours) { letters[ours] = nil } }
        if line.hasDecimalComma { hasDecimalComma = true }
        if !hasLetters, line.steps.contains(where: { $0.claim.contains { (e: Expr) in e.name != nil || e.usesCalculus } }) { hasLetters = true }
        if !hasColumns, line.hasColumn { hasColumns = true }
        for claim in line.steps.flatMap({ [$0.claim] + $0.conditions }) {
            for chain in claim.chains where chain.relations.contains(where: { $0.isInequality || $0 == .unequal }) { bounded.formUnion(chain.variables) }
        }
    }
}

extension CheckMark {
    /// Writes numbers, functions and letters like the rest of the page: `0{,}75` where decimals have commas, `2:3` where the line has a ratio, `\tg x` for `\tan x`.
    mutating func adapt(to style: PageStyle, line: String) {
        // Nobody finds a way through a formula that is much longer than the line itself.
        if let correction, correction.count > 160, correction.count > 2 * line.count { self.correction = nil }
        if let correction { self.correction = Self.ratio(correction, like: line) ?? Self.words(correction, like: line) }
        if let text = note, let start = text.firstIndex(of: "$"), let end = text.lastIndex(of: "$"), start < end, case let formula = text[text.index(after: start)..<end], let ratio = Self.ratio(String(formula), like: line) {
            note = text.replacingOccurrences(of: formula, with: ratio)
        }
        (hint, note, correction) = (hint.map(Printer.readable), note.map(Printer.readable), correction.map(Printer.readable))
        for (ours, name, end) in style.functions.map({ ($0.key, $0.value, "(?![a-z_])") }) + style.letters.map({ ($0.key, $0.value, "(?![a-z])") }) {
            func written(_ text: String) -> String { text.contains(ours) ? text.replacingOccurrences(of: "\\\(ours)\(end)", with: "\\\(name)", options: .regularExpression) : text }
            (hint, note, correction) = (hint.map(written), note.map(written), correction.map(written))
        }
        if !line.contains("\\frac{d"), line.contains("'") || line.contains("\\prime") || line.contains("\\dot") || line.contains("\\ddot") {
            (hint, note, correction) = (hint.map { Self.rates($0, like: line) }, note.map { Self.rates($0, like: line) }, correction.map { Self.rates($0, like: line) })
        }
        if let short = Self.bareSlopes(line) { (hint, note, correction) = (hint.map(short), note.map(short), correction.map(short)) }
        guard style.hasDecimalComma else { return }
        (hint, note, correction) = (hint.map(Self.withCommas), note.map(Self.withCommas), correction.map(Self.withCommas))
    }

    /// `\frac{dr}{dt}` as `r^{\prime}` or `\dot{r}`, if every rate in the text is written like that in the line.
    private static func rates(_ text: String, like line: String) -> String {
        let text = twice(text, line.replacingOccurrences(of: " ", with: "")), parts = text.components(separatedBy: "\\frac{d"), line = line.replacingOccurrences(of: " ", with: "")
        guard parts.count > 1 else { return text }
        var result = parts[0]
        for part in parts.dropFirst() {
            guard let end = part.range(of: "}{d"), let close = part[end.upperBound...].firstIndex(of: "}"), case let name = String(part[..<end.lowerBound]), !name.isEmpty, ["x", "t"].contains(String(part[end.upperBound..<close])) else { return text }
            if ["'", "^{\\prime}", "^\\prime"].contains(where: { line.contains(name + $0) }) { result += name + "^{\\prime}" }
            else if line.contains("\\dot{\(name)}") || line.contains("\\dot\(name)") { result += "\\dot{\(name)}" }
            else { return text }
            result += part[part.index(after: close)...]
        }
        return result
    }

    /// `\frac{d^{2}y}{dt^{2}}` as `\ddot{y}` or `y^{\prime\prime}`
    private static func twice(_ text: String, _ line: String) -> String {
        var text = text
        while let place = text.range(of: #"\\frac\{d\^\{2\}[^{}^]+\}\{d[xt]\^\{2\}\}"#, options: .regularExpression) {
            let name = String(text[place].dropFirst("\\frac{d^{2}".count).prefix { $0 != "}" })
            if ["''", "^{\\prime\\prime}"].contains(where: { line.contains(name + $0) }) { text.replaceSubrange(place, with: name + "^{\\prime\\prime}") }
            else if line.contains("\\ddot{\(name)}") || line.contains("\\ddot\(name)") { text.replaceSubrange(place, with: "\\ddot{\(name)}") }
            else { return text }
        }
        return text
    }

    /// `F^{\prime}` instead of `F^{\prime}(x)` for a line such as `F''+2F' = 0`.
    private static func bareSlopes(_ line: String) -> ((String) -> String)? {
        guard line.contains("'") || line.contains("\\prime"), !line.contains("(x)") else { return nil }
        return { $0.replacingOccurrences(of: "\\prime}\\left(x\\right)", with: "\\prime}") }
    }

    private static func withCommas(_ text: String) -> String {
        var all = Array(text.utf8)
        func isDigit(_ i: Int) -> Bool { all.indices.contains(i) && all[i] >= 48 && all[i] <= 57 }
        // 1.5 and 0.\overline{3}
        func isPoint(_ i: Int) -> Bool { all[i] == 46 && isDigit(i - 1) && (isDigit(i + 1) || all[(i + 1)...].starts(with: "\\overline{".utf8)) }
        guard all.indices.contains(where: isPoint) else { return text }
        // (-1.5,2) as (-1{,}5;2)
        let brackets = Set("()[]{}".utf8)
        for i in all.indices where all[i] == 44 {
            guard let start = all[..<i].lastIndex(where: brackets.contains), let end = all[i...].firstIndex(where: brackets.contains), (start..<end).contains(where: isPoint) else { continue }
            all[i] = 59
        }
        return String(decoding: all.indices.flatMap { isPoint($0) ? Array("{,}".utf8) : [all[$0]] }, as: UTF8.self)
    }

    /// `\text{area}` as `\text{Area}` if it is written like that.
    private static func words(_ formula: String, like line: String) -> String {
        guard formula.contains("\\text{") else { return formula }
        return formula.components(separatedBy: "\\text{").enumerated().map { i, part in
            guard i > 0, let end = part.firstIndex(of: "}"), let place = line.range(of: part[..<end], options: .caseInsensitive) else { return part }
            return String(line[place] + part[end...])
        }.joined(separator: "\\text{")
    }

    /// `\frac{2}{3}` as `2:3` if the line itself is a ratio of two whole numbers.
    private static func ratio(_ formula: String, like line: String) -> String? {
        let parts = line.split(separator: "=").last?.split(separator: ":", omittingEmptySubsequences: false) ?? []
        guard parts.count == 2, parts.allSatisfy({ part in !part.isEmpty && part.allSatisfy { $0.isNumber || $0 == " " } }), formula.hasPrefix("\\frac{"), formula.hasSuffix("}") else { return nil }
        let numbers = formula.dropFirst(6).dropLast().components(separatedBy: "}{")
        return numbers.count == 2 && numbers.allSatisfy({ $0.allSatisfy(\.isNumber) }) ? numbers.joined(separator: ":") : nil
    }
}

extension Expr {
    /// The highest power of the letters without working anything out: 1 for `2(x-3)`, and many for `\frac{1}{x}` or `\sin x`.
    fileprivate var writtenDegree: Int {
        switch self {
        case .variable: return 1
        case .negative(let a): return a.writtenDegree
        case .sum(let all): return all.map(\.writtenDegree).max() ?? 0
        case .product(let all): return all.map(\.writtenDegree).reduce(0, +)
        case .quotient(let a, let b) where b.variables.isEmpty: return a.writtenDegree
        default: return variables.isEmpty && !hasPlusMinus ? 0 : 99
        }
    }
}

extension Derivation {
    /// What the parser has to know about the lines above.
    var context: NameContext {
        var context = scope.context
        // d = vt: the next `dt` is a product, and after \frac{A}{x-1} so is A(x-1).
        for name in claim?.written.variables ?? [] where name == "d" || !["I", "e", "i", "j"].contains(name) && claim?.written.exprs.contains(.variable(name)) == false { context.variables.insert(name) }
        context.variables.formUnion(letters.names)
        (context.hasDecimalComma, context.hasLetters, context.hasColumns) = (page.hasDecimalComma, page.hasLetters, page.hasColumns)
        if let claim, claim.written.isBound || bounds.question != nil, claim.written.variables.count < 2 { context.expectsInterval = true }
        if case .quotient(_, .number(let divisor))? = expression?.written, divisor.isInteger { context.divisor = Expr(divisor).latex }
        context.integrated = integration.strand?.written.integralLetter ?? integration.origin?.integralLetter
        if let flow {
            context.dependent.insert(flow.y)
            if !flow.isOpenLetter { context.independent.insert(flow.x) }
            context.numbers = ["C", "K"]
        }
        if let ansatz { context.numbers.formUnion(ansatz.letters) }
        for (name, value) in scope.values where !value.variables.isEmpty && !value.hasMatrix { context.dependent.insert(name) }
        if context.independent.isEmpty, scope.values["y"]?.variables == ["t"] { context.independent.insert("t") }
        context.hasEquation = claim.map { !$0.written.chains.isEmpty && $0.line >= expression?.line ?? 0 } ?? false
        context.hasTwoValues = expression?.written.hasPlusMinus == true
        if let chain = claim?.written.chain, chain.isEquation, chain.solvedName == nil, chain.variables.count == 1 { context.hasOneValue = chain.exprs.map(\.writtenDegree).max() == 1 }
        return context
    }
}
