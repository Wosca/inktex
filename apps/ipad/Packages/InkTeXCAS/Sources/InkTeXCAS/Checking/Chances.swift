import Foundation

/// What a chance is asked for: `A\cap\overline{B}`, `X\geq 3`, `1<X\leq 4`.
indirect enum ChanceEvent: Hashable {
    case name(String)
    case compare(Expr, Relation, Expr)
    case oneOf(Expr, [Expr])
    case not(ChanceEvent), both(ChanceEvent, ChanceEvent), either(ChanceEvent, ChanceEvent)

    var names: Set<String> {
        switch self {
        case .name(let name): return [name]
        case .compare, .oneOf: return []
        case .not(let a): return a.names
        case .both(let a, let b), .either(let a, let b): return a.names.union(b.names)
        }
    }

    /// Every comparison is about a variable that is known to be random: `X > 2`, not `E = 1`.
    var isAboutRandom: Bool {
        switch self {
        case .name: return true
        case .compare, .oneOf: return exprs.variables.contains(where: Experiment.isRandom)
        case .not(let a): return a.isAboutRandom
        case .both(let a, let b), .either(let a, let b): return a.isAboutRandom && b.isAboutRandom
        }
    }

    var exprs: [Expr] {
        switch self {
        case .name: return []
        case .compare(let a, _, let b): return [a, b]
        case .oneOf(let a, let all): return [a] + all
        case .not(let a): return a.exprs
        case .both(let a, let b), .either(let a, let b): return a.exprs + b.exprs
        }
    }

    /// The event that happens whenever this one does not.
    var opposite: ChanceEvent {
        switch self {
        case .not(let a): return a
        case .compare(let a, .less, let b): return .compare(a, .greaterOrEqual, b)
        case .compare(let a, .lessOrEqual, let b): return .compare(a, .greater, b)
        case .compare(let a, .greater, let b): return .compare(a, .lessOrEqual, b)
        case .compare(let a, .greaterOrEqual, let b): return .compare(a, .less, b)
        default: return .not(self)
        }
    }

    /// `\overline{A}`, `A'` or `A^{c}`, as the page writes it
    func latex(_ bar: String) -> String {
        func inner(_ e: ChanceEvent) -> String {
            switch e {
            case .both, .either: return "(\(e.latex(bar)))"
            default: return e.latex(bar)
            }
        }
        switch self {
        case .name(let name): return name
        case .compare(let a, let relation, let b):
            return Printer.join(a.latex + relation.rawValue, b.latex)
        case .oneOf(let a, let all): return a.latex + "\\in\\{" + all.map(\.latex).joined(separator: ",") + "\\}"
        // P(-) and P(T^{-}), the results of a test
        case .not(.name(let name)) where name.contains("+"): return name.replacingOccurrences(of: "+", with: "-")
        case .not(let a): return bar.first == "\\" ? "\(bar){\(a.latex(bar))}" : inner(a) + bar
        // 1 < X \leq 4
        case .both(.compare(let a, let r, let x), .compare(let y, let s, let b)) where x == y: return Printer.join(Printer.join(a.latex + r.rawValue, x.latex) + s.rawValue, b.latex)
        case .both(let a, let b): return inner(a) + "\\cap " + inner(b)
        case .either(let a, let b): return inner(a) + "\\cup " + inner(b)
        }
    }
}

/// `P(A\mid B)`, `E(X^{2})`, `V(2X+1)`, `\sigma(X)`, `\text{Cov}(X, Y)` and `\Phi(1.5)`
enum ChanceQuantity: Hashable {
    case chance(ChanceEvent, given: ChanceEvent?)
    case mean(Expr), variance(Expr), deviation(Expr)
    case covariance(Expr, Expr)
    case normal(Expr)

    var events: [ChanceEvent] { if case .chance(let event, let given) = self { return [event] + (given.map { [$0] } ?? []) } else { return [] } }

    /// What stands in the brackets, apart from events.
    var inside: [Expr] {
        switch self {
        case .chance: return []
        case .mean(let e), .variance(let e), .deviation(let e), .normal(let e): return [e]
        case .covariance(let a, let b): return [a, b]
        }
    }

    var exprs: [Expr] { events.flatMap(\.exprs) + inside }
}

/// How a page writes chances and moments.
struct ChanceStyle: Equatable {
    var bar = "\\overline", chance = "P", mean = "E", variance = "V", deviation = "\\sigma", open = "(", close = ")", isIndex = false

    func latex(_ q: ChanceQuantity) -> String {
        switch q {
        case .chance(let event, nil): return chance + open + event.latex(bar) + close
        case .chance(let event, let given?): return isIndex ? "\(chance)_{\(given.latex(bar))}\(open)\(event.latex(bar))\(close)" : "\(chance)\(open)\(event.latex(bar))\\mid \(given.latex(bar))\(close)"
        case .mean(let e): return mean + open + e.latex + close
        case .variance(let e): return variance + open + e.latex + close
        case .deviation(let e): return deviation + open + e.latex + close
        case .covariance(let a, let b): return "\\text{Cov}(\(a.latex),\(b.latex))"
        case .normal(let e): return "\\Phi(\(e.latex))"
        }
    }

    mutating func note(_ tokens: [String]) {
        for token in tokens where token.hasPrefix("\\event{") {
            for sign in ["\\overline", "\\bar"] where token.contains(sign + "{") { bar = sign }
            if token.contains("^{\\prime}") { bar = "'" }
            for sign in ["^{c}", "^{C}", "^{\\complement}"] where token.contains(sign) { bar = sign }
            let body = token.dropFirst(7), head = String(body.prefix { !"([_".contains($0) })
            if body.contains("_{"), !head.isEmpty, body.first == "P" { isIndex = true }
            if body.contains("|") || body.contains("\\mid") { isIndex = false }
            if let bracket = body.first(where: { "([".contains($0) }) { (open, close) = bracket == "(" ? ("(", ")") : ("[", "]") }
            switch ChanceParser.kind(head) {
            case .chance: chance = head
            case .mean: mean = head
            case .variance: variance = head
            case .deviation: deviation = head
            default: break
            }
        }
    }
}

/// Reads what stands behind an `\event{...}`.
struct ChanceParser {
    enum Kind { case chance, mean, variance, deviation, covariance, normal }

    static func kind(_ head: String) -> Kind? {
        switch head {
        case "P", "p", "Pr", "\\Pr", "\\mathbb{P}": return .chance
        case "E", "\\mathbb{E}": return .mean
        case "V", "Var", "\\text{Var}", "\\mathbb{V}": return .variance
        case "SD", "\\text{Sd}", "\\sigma": return .deviation
        case "Cov", "\\text{Cov}": return .covariance
        case "\\Phi": return .normal
        default: return nil
        }
    }

    /// `nil` for something that is no rule about chances, such as the volume `V(\text{cone})`.
    static func quantity(_ name: String) -> ChanceQuantity? {
        guard name.hasPrefix("\\event{"), name.last == "}" else { return nil }
        let body = name.dropFirst(7).dropLast()
        // P(...), P_{B}(...), \mathbb{E}[...], \text{Var}(...)
        var depth = 0, start: String.Index?
        for i in body.indices {
            if body[i] == "{", i == body.startIndex || body[body.index(before: i)] != "\\" { depth += 1 }
            if body[i] == "}", body[body.index(before: i)] != "\\" { depth -= 1 }
            if depth == 0, "([".contains(body[i]) { start = i; break }
        }
        guard let start, body.count > 3 else { return nil }
        let parts = body[..<start].split(separator: "_", maxSplits: 1).map(String.init)
        guard let head = parts.first, let kind = kind(head), let inside = Lexer.raw(String(body[body.index(after: start)...].dropLast())) else { return nil }
        let tokens = inside[...]
        func expr(_ tokens: ArraySlice<String>) -> Expr? { Self.expr(tokens) }
        switch kind {
        case .chance:
            guard !tokens.isEmpty else { return nil }
            if parts.count == 2 {
                guard let index = Lexer.raw(parts[1]), let what = event(tokens) else { return nil }
                // P_{10;0,3}(X\leq 3)
                if index.contains(where: ExpressionParser.isNumber) || index.contains("n") { return .chance(what, given: nil) }
                return event(Self.unwrapped(index[...])).map { .chance(what, given: $0) }
            }
            let bars = tokens.indices.filter { tokens[$0] == "|" || tokens[$0] == "\\mid" }
            if bars.count == 1 {
                guard let what = event(tokens[..<bars[0]]), let given = event(tokens[(bars[0] + 1)...]) else { return nil }
                return .chance(what, given: given)
            }
            return event(tokens).map { .chance($0, given: nil) }
        case .mean: return expr(tokens).map { .mean($0) }
        case .variance: return expr(tokens).map { .variance($0) }
        case .deviation: return expr(tokens).map { .deviation($0) }
        case .normal: return expr(tokens).map { .normal($0) }
        case .covariance:
            let both = tokens.split(separator: ",")
            guard both.count == 2, let a = expr(both[0]), let b = expr(both[1]) else { return nil }
            return .covariance(a, b)
        }
    }

    /// `+`, `-`, `T^{+}` and `T^{-}`: a test is positive or it is not.
    static func testResult(_ text: String) -> ChanceEvent? {
        guard let sign = text.last(where: { $0 != "}" }), sign == "+" || sign == "-" else { return nil }
        let name = text.replacingOccurrences(of: "-", with: "+")
        guard name == "+" || name.first!.isASCII && name.first!.isUppercase && ["^+", "^{+}"].contains(String(name.dropFirst())) else { return nil }
        return sign == "+" ? .name(name) : .not(.name(name))
    }

    private static func unwrapped(_ tokens: ArraySlice<String>) -> ArraySlice<String> { tokens.first == "{" && tokens.last == "}" ? tokens.dropFirst().dropLast() : tokens }

    private static func expr(_ tokens: ArraySlice<String>) -> Expr? {
        guard !tokens.isEmpty, tokens.count < 30 else { return nil }
        var seen: Reading = []
        return try? ExpressionParser.parse(Array(tokens), seen: &seen)
    }

    private static let unions: Set<String> = ["\\cup", "\\lor", "\\vee", "\"or", "\"oder", "\"ou"], cuts: Set<String> = ["\\cap", "\\land", "\\wedge", "\"and", "\"und", "\"et", "\"&"]

    static func event(_ tokens: ArraySlice<String>) -> ChanceEvent? {
        guard !tokens.isEmpty else { return nil }
        func parts(at marks: Set<String>) -> [ArraySlice<String>] {
            var depth = 0, all: [ArraySlice<String>] = [], start = tokens.startIndex
            for i in tokens.indices {
                if ExpressionParser.opening.contains(tokens[i]) { depth += 1 }
                if ExpressionParser.closing.contains(tokens[i]) { depth -= 1 }
                if depth == 0, marks.contains(tokens[i]) { all.append(tokens[start..<i]); start = i + 1 }
            }
            return all + [tokens[start...]]
        }
        func joined(_ all: [ArraySlice<String>], _ join: (ChanceEvent, ChanceEvent) -> ChanceEvent) -> ChanceEvent? {
            let events = all.compactMap { event($0) }
            guard events.count == all.count else { return nil }
            return events.dropFirst().reduce(events[0], join)
        }
        let either = parts(at: unions)
        if either.count > 1 { return joined(either) { .either($0, $1) } }
        let without = parts(at: ["\\setminus"])
        if without.count == 2, let a = event(without[0]), let b = event(without[1]) { return .both(a, .not(b)) }
        let both = parts(at: cuts)
        if both.count > 1 { return joined(both) { .both($0, $1) } }
        // X \in \{1, 2\}
        if let i = tokens.firstIndex(of: "\\in"), tokens.dropFirst(i + 1 - tokens.startIndex).first == "\\{", tokens.last == "\\}", let x = expr(tokens[..<i]) {
            let all = tokens[(i + 2)...].dropLast().split(separator: ",").map { expr($0) }
            return all.contains { $0 == nil } || all.isEmpty ? nil : .oneOf(x, all.compactMap { $0 })
        }
        let marks = tokens.indices.filter { Relation(rawValue: tokens[$0]) != nil }
        if !marks.isEmpty {
            let list = parts(at: [","])
            if list.count > 1 { return joined(list) { .both($0, $1) } }
            let ends = [tokens.startIndex - 1] + marks + [tokens.endIndex]
            let sides = zip(ends, ends.dropFirst()).map { expr(tokens[($0 + 1)..<$1]) }
            guard marks.count < 3, sides.allSatisfy({ $0 != nil }) else { return nil }
            let all = marks.indices.map { ChanceEvent.compare(sides[$0]!, Relation(rawValue: tokens[marks[$0]])!, sides[$0 + 1]!) }
            return all.dropFirst().reduce(all[0]) { .both($0, $1) }
        }
        if tokens.first == "\\neg" || tokens.first == "\\lnot" { return event(tokens.dropFirst()).map { .not($0) } }
        if tokens.first == "(", tokens.last == ")" { return event(tokens.dropFirst().dropLast()) }
        if tokens.first == "\\overline", tokens.dropFirst().first == "{", tokens.last == "}" { return event(tokens.dropFirst(2).dropLast()).map { .not($0) } }
        // A', A^{c}
        let text = tokens.joined()
        if let result = testResult(text) { return result }
        for end in ["^{\\prime}", "\\prime", "^{c}", "^{C}", "^{\\complement}", "^c", "^C", "'"] where text.hasSuffix(end) {
            let rest = text.dropLast(end.count)
            if rest.count == 1, rest.first!.isLetter { return .not(.name(String(rest))) }
            if rest.first == "(", let inside = Lexer.raw(String(rest)), inside.last == ")" { return event(inside[...]).map { .not($0) } }
            return nil
        }
        guard tokens.count == 1, let token = tokens.first else { return nil }
        for bar in ["\\bar{", "\\overline{"] where token.hasPrefix(bar) && token.last == "}" { return Lexer.raw(String(token.dropFirst(bar.count).dropLast())).flatMap { event($0[...]) }.map { .not($0) } }
        if token.first == "\"" {
            let word = token.dropFirst().lowercased()
            if ["at least one", "at least once", "mindestens ein", "mindestens eine", "mindestens einer", "mindestens eins", "mindestens einmal", "au moins un", "au moins une"].contains(word) { return .not(.name("\\text{none}")) }
            if ["none", "never", "kein", "keine", "keiner", "keins", "nie", "aucun", "aucune"].contains(word) { return .name("\\text{none}") }
            for no in ["not ", "no ", "nicht ", "kein ", "keine ", "non ", "pas "] where word.hasPrefix(no) { return .not(.name("\\text{\(word.dropFirst(no.count))}")) }
            return .name("\\text{\(word)}")
        }
        return ExpressionParser.isLetter(token) ? .name(token) : nil
    }
}

/// How a made-up `Experiment` is built.
enum Luck: Hashable {
    /// Whole numbers from `from` on, with nothing above the largest number of the line if `isShort`
    case discrete(from: Int, isShort: Bool)
    case continuous
    /// Events and variables that have nothing to do with each other
    case independent(isContinuous: Bool)
    /// At most one of the events happens.
    case disjoint
    /// Every event is part of the next one.
    case nested(isReversed: Bool)
    /// The mean is 0.
    case centred
    /// Only 0 and 1
    case indicator
    /// The same on both sides of the middle of the numbers that occur
    case symmetric
    /// The same on both sides of zero, so that `P(|X|>2) = 2P(X>2)`
    case mirrored
    /// Two variables of the same kind, such as two dice: `P(X>Y) = P(Y>X)`
    case twins
    case binomial(Int, Double)
    case gaussian(mean: Double, deviation: Double)
}

/// An experiment with made-up chances, in which rules can be tried.
final class Experiment {
    private var weights: [Double] = []
    private var truths: [[String: Bool]] = []
    private var points: [[String: Double]] = []
    private let letters: [String: Double]
    private var vectors: [Expr: [Double]] = [:]
    private var chances: [ChanceEvent: [Bool]] = [:]
    private var quantities: [ChanceQuantity: Double] = [:]

    static func isRandom(_ name: String) -> Bool { ["X", "Y", "Z"].contains(name) || name.count > 2 && ["X", "Y", "Z"].contains(String(name.prefix(1))) && name.dropFirst().first == "_" }

    /// Values for the letters that stand for numbers, the first in the alphabet the smallest.
    static func values(_ names: [String], isWhole: Bool, _ seed: Int) -> [String: Double] {
        var result: [String: Double] = [:]
        for (i, name) in names.sorted().enumerated() { result[name] = Double(2 + 3 * i + seed % 3) + (isWhole ? 0 : 0.37 + 0.11 * Double(seed)) }
        return result
    }

    /// `nil` if the experiment does not fit, such as whole numbers for `X > 1.5`.
    init?(_ all: [ChanceQuantity], _ luck: Luck, letters given: [String: Double] = [:], seed: Int) {
        var random = SeededRandom(UInt64(seed + 1) &* 0x9e37_79b9_7f4a_7c15)
        let events = all.flatMap(\.events), names = events.reduce(into: Set<String>()) { $0.formUnion($1.names) }.sorted()
        let inside = all.flatMap(\.exprs), found = inside.variables.sorted(), variables = found.filter(Self.isRandom)
        guard names.count <= 3, variables.count <= 2, names.isEmpty || variables.isEmpty else { return nil }
        var isWhole = true
        switch luck {
        case .continuous, .independent(isContinuous: true), .gaussian, .symmetric, .mirrored, .twins: isWhole = false
        default: break
        }
        var letters = Self.values(found.filter { !Self.isRandom($0) && given[$0] == nil }, isWhole: isWhole, seed)
        letters.merge(given) { $1 }
        self.letters = letters
        // Where something changes
        var limits: [Expr] = events.flatMap(\.exprs)
        for case .normal(let e) in all { limits.append(e) }
        limits.removeAll { $0.variables.contains(where: Self.isRandom) }
        let bounds = Set(limits.map { (e: Expr) -> Double in (e.number(letters) * 1e9).rounded() / 1e9 }).sorted()
        guard bounds.allSatisfy(\.isFinite), bounds.count < 20 else { return nil }
        if !names.isEmpty {
            for bits in 0..<(1 << names.count) {
                let truth = Dictionary(uniqueKeysWithValues: names.enumerated().map { ($1, bits >> $0 & 1 == 1) }), count = truth.values.filter { $0 }.count
                switch luck {
                case .disjoint where count > 1: continue
                case .nested(let isReversed):
                    let order = (isReversed ? names.reversed() : names).map { truth[$0]! }
                    if zip(order, order.dropFirst()).contains(where: { $0 && !$1 }) { continue }
                default: break
                }
                truths.append(truth)
                weights.append(Double.random(in: 0.2...1, using: &random))
            }
            if case .independent = luck {
                let single = names.map { _ in Double.random(in: 0.2...0.8, using: &random) }
                weights = truths.map { truth in
                    var product = 1.0
                    for (i, name) in names.enumerated() { product *= truth[name]! ? single[i] : 1 - single[i] }
                    return product
                }
            }
        } else if !variables.isEmpty {
            var line: [Double] = [], own: [Double]?
            let isPlain = events.isEmpty
            func spread() -> [Double] {
                guard let low = bounds.first, let high = bounds.last else {
                    return (0..<5).map { (i: Int) -> Double in
                        let step = Double.random(in: 0...1, using: &random)
                        return Double(i) * 1.3 - 1.7 + step
                    }
                }
                var all: [Double] = [low - 2.1, low - 0.6]
                for (a, b) in zip(bounds, bounds.dropFirst()) {
                    let width: Double = b - a, first = Double.random(in: 0.1...0.4, using: &random), second = Double.random(in: 0.6...0.9, using: &random)
                    all.append(a + width * first)
                    all.append(a + width * second)
                }
                all.append(high + 0.4)
                all.append(high + 1.7)
                return all
            }
            switch luck {
            case .discrete(let from, let isShort):
                // X > Y has no limits.
                guard isPlain || !bounds.isEmpty, bounds.allSatisfy({ $0.rounded() == $0 && abs($0) < 1e6 }) else { return nil }
                if isPlain { line = spread(); break }
                let low = Int(bounds[0]), high = Int(bounds.last!), first = low < 0 ? low - 3 : min(from, low), last = isShort ? high : high + 3
                var whole = Set<Int>()
                if last - first < 70 { whole.formUnion(first...last) } else {
                    whole.formUnion(first...(first + 3))
                    for bound in bounds { whole.formUnion((Int(bound) - 2)...(Int(bound) + 2)) }
                    whole.insert(last)
                }
                line = whole.filter { $0 >= first && $0 <= last }.sorted().map { Double($0) }
            case .continuous, .independent, .disjoint, .nested: line = spread()
            case .twins:
                guard variables.count == 2 else { return nil }
                line = spread()
            case .mirrored:
                guard !isPlain, !bounds.isEmpty else { return nil }
                let half = spread().map { abs($0) }, chances = half.map { _ in Double.random(in: 0.2...1, using: &random) }
                (line, own) = (half.map { -$0 } + half, chances + chances)
            case .centred:
                // Whoever writes E(X) does not mean 0.
                guard isPlain, !all.contains(where: { if case .mean(.variable) = $0 { return true } else { return false } }) else { return nil }
                line = spread()
            case .indicator:
                guard isPlain else { return nil }
                line = [0, 1]
            case .symmetric:
                guard !isPlain, let low = bounds.first, let high = bounds.last else { return nil }
                let middle = (low + high) / 2, half = spread().map { abs($0 - middle) }
                let chances = half.map { _ in Double.random(in: 0.2...1, using: &random) }
                (line, own) = (half.map { middle - $0 } + half.map { middle + $0 }, chances + chances)
            case .binomial(let n, let p):
                guard n < 2000 else { return nil }
                line = (0...n).map(Double.init)
                own = (0...n).map { (k: Int) -> Double in
                    let ways: Double = lgamma(Double(n + 1)) - lgamma(Double(k + 1)) - lgamma(Double(n - k + 1))
                    let hits: Double = Double(k) * log(p), misses: Double = Double(n - k) * log(1 - p)
                    return exp(ways + hits + misses)
                }
            case .gaussian(let mean, let deviation):
                guard !isPlain else { return nil }
                let ends = [-Double.infinity] + bounds + [.infinity]
                for (a, b) in zip(ends, ends.dropFirst()) {
                    if a.isFinite, b.isFinite { line.append((a + b) / 2) } else if a.isFinite { line.append(a + 1) } else { line.append(b.isFinite ? b - 1 : mean) }
                    let above = Self.normal((b - mean) / deviation), below = Self.normal((a - mean) / deviation)
                    own = (own ?? []) + [above - below]
                }
            }
            if case .independent(false) = luck, !isPlain {
                guard !bounds.isEmpty, bounds.allSatisfy({ $0.rounded() == $0 && abs($0) < 60 }) else { return nil }
                let from = min(0, Int(bounds[0]) - 1), to = Int(bounds.last!) + 2
                line = (from...to).map { Double($0) }
            }
            if variables.count == 1 {
                points = line.map { [variables[0]: $0] }
                weights = own ?? line.map { _ in Double.random(in: 0.2...1, using: &random) }
                if luck == .centred {
                    let total = weights.reduce(0, +), mean = zip(weights, line).reduce(0) { $0 + $1.0 * $1.1 } / total
                    points = line.map { [variables[0]: $0 - mean] }
                }
            } else {
                guard own == nil, luck != .centred, line.count < 14 else { return nil }
                let areTwins = luck == .twins, other: [Double] = isPlain && !areTwins ? line.map { $0 * 0.7 + 0.9 } : line
                let first = line.map { _ in Double.random(in: 0.2...1, using: &random) }, second = areTwins ? first : other.map { _ in Double.random(in: 0.2...1, using: &random) }
                for (i, x) in line.enumerated() {
                    for (j, y) in other.enumerated() {
                        points.append([variables[0]: x, variables[1]: y])
                        if case .independent = luck { weights.append(first[i] * second[j]) } else if areTwins { weights.append(first[i] * second[j]) } else { weights.append(Double.random(in: 0.05...1, using: &random)) }
                    }
                }
            }
        } else {
            weights = [1]
        }
        let total = weights.reduce(0, +)
        guard total > 0 else { return nil }
        weights = weights.map { $0 / total }
    }

    /// The chance of a value below `z` for the standard normal distribution
    static func normal(_ z: Double) -> Double { 0.5 * erfc(-z / 2.0.squareRoot()) }

    /// A letter for the mean or the deviation of the only variable
    func moment(_ name: String) -> Double? {
        guard letters[name] == nil, let x = points.first?.keys.first, points[0].count == 1 else { return nil }
        switch name {
        case "\\mu": return value(.mean(.variable(x)))
        case "\\sigma": return value(.deviation(.variable(x)))
        default: return nil
        }
    }

    private func vector(_ e: Expr) -> [Double] {
        if let known = vectors[e] { return known }
        let result: [Double]
        if let name = e.name, let first = points.first, first[name] != nil { result = points.map { $0[name]! } } else if e.variables.contains(where: Self.isRandom) {
            result = points.map { e.number($0.merging(letters) { $1 }) }
        } else {
            result = Array(repeating: e.number(letters), count: weights.count)
        }
        vectors[e] = result
        return result
    }

    /// Where the event happens
    func holds(_ event: ChanceEvent) -> [Bool] {
        if let known = chances[event] { return known }
        let result: [Bool]
        switch event {
        case .name(let name): result = truths.map { $0[name] ?? false }
        case .not(let a): result = holds(a).map { !$0 }
        case .both(let a, let b): result = zip(holds(a), holds(b)).map { $0 && $1 }
        case .either(let a, let b): result = zip(holds(a), holds(b)).map { $0 || $1 }
        case .oneOf(let x, let all):
            let values = all.map { vector($0) }, x = vector(x)
            result = x.indices.map { i in values.contains { abs($0[i] - x[i]) < 1e-9 } }
        case .compare(let a, let relation, let b):
            result = zip(vector(a), vector(b)).map { p, q in
                let isSame = abs(p - q) < 1e-9
                switch relation {
                case .less: return p < q && !isSame
                case .greater: return p > q && !isSame
                case .lessOrEqual: return p < q || isSame
                case .greaterOrEqual: return p > q || isSame
                case .unequal: return !isSame
                default: return isSame
                }
            }
        }
        chances[event] = result
        return result
    }

    /// The place in the experiment as words: the value of the variable, or the names that happen there
    func place(_ i: Int) -> (value: Double?, names: [String: Bool]) { (points.isEmpty ? nil : points[i].count == 1 ? points[i].values.first : nil, truths.isEmpty ? [:] : truths[i]) }
    var count: Int { weights.count }

    func value(_ q: ChanceQuantity) -> Double {
        if let known = quantities[q] { return known }
        func mean(_ values: [Double]) -> Double { zip(weights, values).reduce(0) { $0 + $1.0 * $1.1 } }
        func chance(_ all: [Bool]) -> Double { zip(weights, all).reduce(0) { $1.1 ? $0 + $1.0 : $0 } }
        func covariance(_ a: [Double], _ b: [Double]) -> Double { mean(zip(a, b).map(*)) - mean(a) * mean(b) }
        let result: Double
        switch q {
        case .chance(let event, nil): result = chance(holds(event))
        case .chance(let event, let given?):
            let base = holds(given)
            result = chance(zip(holds(event), base).map { $0 && $1 }) / chance(base)
        case .mean(let e): result = mean(vector(e))
        case .variance(let e): result = covariance(vector(e), vector(e))
        case .deviation(let e): result = max(0, covariance(vector(e), vector(e))).squareRoot()
        case .covariance(let a, let b): result = covariance(vector(a), vector(b))
        case .normal(let e): result = e.variables.contains(where: Self.isRandom) ? .nan : Self.normal(e.number(letters))
        }
        quantities[q] = result
        return result
    }

    /// A side of an equation; NaN if it has a letter whose value nobody knows.
    func value(_ e: Expr, _ names: [String: ChanceQuantity]) -> Double {
        var values = letters
        for name in e.variables where values[name] == nil {
            guard let value = names[name].map({ self.value($0) }) ?? moment(name) else { return .nan }
            values[name] = value
        }
        return e.number(values)
    }
}
