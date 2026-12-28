import Foundation

/// What a page says about chances: how its variables are distributed, and the values it found.
struct ChancePage: Equatable {
    enum Distribution: Equatable {
        case binomial(Int, Double)
        /// `N(100, 15)` may give the deviation or the variance.
        case gaussian(mean: Double, deviations: [Double])

        var all: [Luck] {
            switch self {
            case .binomial(let n, let p): return [.binomial(n, p)]
            case .gaussian(let mean, let deviations): return deviations.map { .gaussian(mean: mean, deviation: $0) }
            }
        }

        var latex: String {
            switch self {
            case .binomial(let n, let p): return "n=\(n),\\ p=\(ChanceRules.shown(p, 6))"
            case .gaussian(let mean, let deviations): return "\\mu=\(ChanceRules.shown(mean, 6)),\\ \\sigma=\(ChanceRules.shown(deviations[0], 6))"
            }
        }
    }

    struct Known: Equatable {
        var quantity: ChanceQuantity
        var value: Double, unit: Double
        var latex: String
        var line: Int
    }

    fileprivate(set) var distributions: [String: Distribution] = [:]
    /// Whole numbers only, as with coins and dice
    fileprivate(set) var isDiscrete = false
    fileprivate(set) var isContinuous = false
    fileprivate(set) var known: [Known] = []
    fileprivate(set) var style = ChanceStyle()
    /// The last side of the line above, for one that starts with `=`
    fileprivate(set) var last: Expr?
    /// `\Phi(z) = 0.95`: the value that `z` has to have
    fileprivate(set) var wanted: [String: Double] = [:]

    var isEmpty: Bool { self == ChancePage() }
}

/// `P(X\geq 3) = 1-P(X\leq 2)`, `P(A\cup B) = P(A)+P(B)-P(A\cap B)`, `V(2X+1) = 4V(X)`: every rule is tried on made-up experiments.
struct ChanceRules {
    private(set) var page: ChancePage
    /// Values of letters on the page: `n = 10`, `p = 0.3`
    let values: [String: Expr]
    let line: Int
    private let context: NameContext
    /// Right for some experiments only, so nobody can say more about it.
    private(set) var isConditional = false
    private var names: [String: ChanceQuantity] = [:]
    /// `\Phi` is no function that the page has a formula for.
    var isPhiFree = true

    init(_ page: ChancePage, values: [String: Expr], context: NameContext = .init(), line: Int) { (self.page, self.values, self.context, self.line) = (page, values, context, line) }

    /// Whether it is worth a closer look.
    static func isAbout(_ latex: String) -> Bool {
        var isCapital = false, hasBracket = false
        for c in latex.utf8 {
            // P E V X Z and the h of \Phi, with something in brackets
            if c == 80 || c == 69 || c == 86 || c == 88 || c == 90 { isCapital = true }
            if c == 40 || c == 91 { hasBracket = true }
        }
        return isCapital && hasBracket || latex.contains("\\sigma")
    }

    static func shown(_ value: Double, _ places: Int) -> String {
        var text = String(format: "%.\(places)f", value)
        while text.contains("."), text.last == "0" || text.last == "." { let c = text.removeLast(); if c == "." { break } }
        return text == "-0" ? "0" : text
    }

    // MARK: Reading

    private static let cuts: Set<String> = [",", ";", "\\Rightarrow", "\\Leftrightarrow", "\\Longrightarrow", "\\Longleftrightarrow", "\\implies", "\\iff", "\\rightarrow", "\\to", "\\therefore", "\\quad", "\\qquad"]

    /// One piece of the line: sides that could not be read are `nil`.
    private struct Piece {
        var sides: [Expr?], relations: [Relation]
        var startsOpen: Bool
    }

    /// `\Phi(1.5)` as a name of its own
    private func withPhi(_ tokens: [String]) -> [String] {
        guard isPhiFree, tokens.contains("\\Phi") else { return tokens }
        var result: [String] = [], i = 0
        while i < tokens.count {
            if tokens[i] == "\\Phi", i + 1 < tokens.count, tokens[i + 1] == "(" {
                var depth = 0, j = i + 1
                while j < tokens.count {
                    if tokens[j] == "(" { depth += 1 }
                    if tokens[j] == ")" { depth -= 1 }
                    if depth == 0 { break }
                    j += 1
                }
                if j < tokens.count {
                    result.append("\\event{\\Phi" + tokens[(i + 1)...j].reduce("") { Printer.join($0, $1) } + "}")
                    i = j + 1
                    continue
                }
            }
            result.append(tokens[i])
            i += 1
        }
        return result
    }

    private func pieces(_ tokens: [String]) -> [Piece] {
        var all: [[String]] = [[]], depth = 0
        for token in tokens {
            if ExpressionParser.opening.contains(token) { depth += 1 }
            if ExpressionParser.closing.contains(token) { depth -= 1 }
            if depth <= 0, Self.cuts.contains(token) { all.append([]) } else { all[all.count - 1].append(token) }
        }
        return all.filter { !$0.isEmpty }.map { part in
            var sides: [[String]] = [[]], relations: [Relation] = [], depth = 0
            for token in part {
                if ExpressionParser.opening.contains(token) { depth += 1 }
                if ExpressionParser.closing.contains(token) { depth -= 1 }
                if depth <= 0, let relation = Relation(rawValue: token) { sides.append([]); relations.append(relation) } else { sides[sides.count - 1].append(token) }
            }
            var seen: Reading = []
            return Piece(sides: sides.map { $0.isEmpty ? nil : try? ExpressionParser.parse($0, seen: &seen) }, relations: relations, startsOpen: sides[0].isEmpty)
        }
    }

    // MARK: A line

    /// - Parameter finding: What is known about the line without these rules
    mutating func judge(_ latex: String, _ finding: Finding, hasOpenLink: Bool) -> Finding? {
        guard let start = Lexer.raw(latex) else { return nil }
        var context = context
        if latex.range(of: "0\\{?,\\}?[0-9]", options: .regularExpression) != nil { context.hasDecimalComma = true }
        var notation = Notation(context: context, reading: [])
        let raw = notation.plain(start)
        note(latex)
        let tokens = withPhi(raw)
        defer { page.style.note(tokens) }
        page.style.note(tokens)
        let all = pieces(tokens)
        var worst: Finding?, isWhole = true
        for piece in all {
            guard !piece.relations.isEmpty, piece.relations.allSatisfy(\.claimsEquality) else { isWhole = false; page.last = nil; continue }
            var sides = piece.sides
            if piece.startsOpen { sides[0] = page.last }
            for case let side? in sides { for name in side.variables where names[name] == nil { names[name] = ChanceParser.quantity(name) } }
            page.last = sides.last ?? nil
            let (result, isSure) = judge(sides, piece.relations, finding)
            if !isSure { isWhole = false }
            if let result, result.rank > worst?.rank ?? 0 { worst = result }
        }
        if finding.rank == 3 { return nil }
        if let worst, worst.rank == 3 { return worst }
        if worst?.rank == 1, isWhole, finding == .silent || hasOpenLink { return .correct() }
        return nil
    }

    /// Whether another reading of the ink would be right.
    func settles(_ latex: String) -> Bool {
        var copy = self
        copy.names = [:]
        return copy.judge(latex, .silent, hasOpenLink: true)?.rank == 1
    }

    /// The verdict, and whether every link was looked at.
    private mutating func judge(_ sides: [Expr?], _ relations: [Relation], _ finding: Finding) -> (Finding?, Bool) {
        var isSure = true, hasRight = false
        for i in relations.indices {
            guard let a = sides[i], let b = sides[i + 1] else { isSure = false; continue }
            let used = a.variables.union(b.variables).filter { names[$0] != nil }
            if used.isEmpty {
                // The numbers are checked elsewhere.
                if let hits = onlyHits, case let (p, q) = (a.number(hits), b.number(hits)), abs(p - q) <= 1e-9 + max(numberSlack(a), numberSlack(b)) { continue }
                if !a.variables.isEmpty || !b.variables.isEmpty { isSure = false }
                continue
            }
            switch link(a, b, used) {
            case .right: hasRight = true
            case .wrong(let mistake, let correction): return (.wrong(mistake, correction: correction), true)
            case .depends: (isConditional, isSure) = (true, false)
            case .unknown: isSure = false
            case .data: break
            }
        }
        if finding.rank < 3 {
            switch number(sides, relations) {
            case .right: return (.correct(), isSure || !hasRight && sides.count == 2)
            case .wrong(let mistake, let correction): return (.wrong(mistake, correction: correction), true)
            case .depends, .unknown, .data: break
            }
        }
        return (hasRight ? .correct() : nil, isSure)
    }

    /// Words and signs that tell what kind of variable it is
    private mutating func note(_ latex: String) {
        if ["inomial", "oisson", "ernoulli", "\\binom", "dice", "ürfel", "coin", "Münz", "\\sim B", "\\sim \\mathcal{B}"].contains(where: latex.contains) { page.isDiscrete = true }
        if ["\\Phi", "ormalvert", "normal dist", "normally", "\\mathcal{N}", "\\sim N", "\\sigma-", "Z=\\frac{X-"].contains(where: latex.contains) { page.isContinuous = true }
        if latex.contains("Z"), latex.range(of: #"\(\s*(-?[0-9.,{}]+\s*(<|\\leq?)\s*)?Z\s*(<|>|\\leq?|\\geq?)\s*(z|-?[0-9]*[.,{])"#, options: .regularExpression) != nil { page.isContinuous = true }
        if let match = latex.range(of: #"P\s*(\\left)?\(\s*[XYZ]\s*=\s*[0-9k]+\s*(\\right)?\)\s*(=|\\approx)\s*([^0 ]|0\s*[.,{])"#, options: .regularExpression), !match.isEmpty { page.isDiscrete = true }
        // X\sim B(10;0,3), X\sim\mathcal{N}(100,15^{2})
        let pattern = #"([XYZ])\s*(\\text\{[^}]*\})?\s*\\sim\s*(\\mathcal\s*\{?|\\text\s*\{|\\mathrm\s*\{|\\operatorname\s*\{)?\s*(Bin|B|N)\s*\}?\s*(_\{[^}]*\})?\s*(\\left)?\("#
        if let match = latex.range(of: pattern, options: .regularExpression), let name = latex[match].first(where: { "XYZ".contains($0) }) {
            var depth = 1, inside = ""
            for c in latex[match.upperBound...] {
                if c == "(" { depth += 1 }
                if c == ")" { depth -= 1 }
                if depth == 0 { break }
                inside.append(c)
            }
            if inside.hasSuffix("\\right") { inside.removeLast(6) }
            let isNormal = latex[match].contains("N")
            page.distributions[String(name)] = Self.distribution(inside, isNormal: isNormal)
            (page.isDiscrete, page.isContinuous) = (!isNormal, isNormal)
            page.known = []
        }
        // P_{10;0,3}(X\leq 3)
        if let match = latex.range(of: #"P_\{[0-9]+\s*;[^}]*\}\s*(\\left)?\(\s*[XYZ]"#, options: .regularExpression), let name = latex[match].last {
            page.distributions[String(name)] = Self.distribution(String(latex[match].drop { $0 != "{" }.dropFirst().prefix { $0 != "}" }), isNormal: false)
            page.isDiscrete = true
        }
    }

    private static func numbers(_ inside: String) -> [Double] {
        let parts = inside.contains(";") ? inside.split(separator: ";").map(String.init) : inside.split(separator: ",", maxSplits: 1).map(String.init)
        return parts.compactMap { part in
            guard let tokens = Lexer.tokens(part) else { return nil }
            var seen: Reading = []
            guard let e = try? ExpressionParser.parse(tokens, seen: &seen), e.variables.isEmpty else { return nil }
            let value = e.number()
            return value.isFinite ? value : nil
        }
    }

    private static func distribution(_ inside: String, isNormal: Bool) -> ChancePage.Distribution? {
        let all = numbers(inside)
        guard all.count == 2 else { return nil }
        if !isNormal { return all[0].rounded() == all[0] && all[0] > 0 && all[0] < 2000 && all[1] > 0 && all[1] < 1 ? .binomial(Int(all[0]), all[1]) : nil }
        guard all[1] > 0 else { return nil }
        return .gaussian(mean: all[0], deviations: inside.contains("^") ? [all[1].squareRoot()] : [all[1].squareRoot(), all[1]])
    }

    /// The distribution of the variables in a quantity, from its name or from `n = 10`, `p = 0.3` on the page
    private func distribution(of quantities: [ChanceQuantity]) -> ChancePage.Distribution? {
        let variables = quantities.flatMap(\.exprs).variables.filter(Experiment.isRandom)
        guard variables.count == 1, let x = variables.first else { return nil }
        if let known = page.distributions[x] { return known }
        guard page.distributions.isEmpty else { return nil }
        func value(_ name: String) -> Double? { values[name].flatMap { $0.variables.isEmpty ? $0.number() : nil } }
        if !page.isContinuous, let n = value("n"), let p = value("p"), n.rounded() == n, n > 0, n < 2000, p > 0, p < 1 { return .binomial(Int(n), p) }
        if page.isContinuous, !page.isDiscrete, x != "Z", let mean = value("\\mu"), let deviation = value("\\sigma"), deviation > 0 { return .gaussian(mean: mean, deviations: [deviation]) }
        return x == "Z" && page.isContinuous ? .gaussian(mean: 0, deviations: [1]) : nil
    }

    /// `n`, `p` and `q` of the only distribution on the page
    private var onlyHits: [String: Double]? {
        guard page.distributions.count == 1, case .binomial(let n, let p)? = page.distributions.values.first else { return nil }
        return ["n": Double(n), "p": p, "q": 1 - p]
    }

    /// Sides with every chance and moment worked out, where the page gives the distribution of every variable. `N(100, 15)` has two readings.
    private func values(_ sides: [Expr], _ quantities: [ChanceQuantity], _ reading: Int, shift: Int = 0) -> (values: [Double], isNormal: Bool)? {
        let all = sides.reduce(into: quantities.flatMap(\.exprs).variables) { $0.formUnion($1.variables) }.filter { names[$0] == nil && !Experiment.isRandom($0) }
        let hasPhi = quantities.contains { if case .normal = $0 { return true } else { return false } }
        // P(X\leq x) = \Phi(\frac{x-\mu}{\sigma})
        var isGeneral = hasPhi && all.isSuperset(of: ["\\mu", "\\sigma"]), isNormal = isGeneral
        if isGeneral, let mean = values["\\mu"], let deviation = values["\\sigma"], mean.variables.isEmpty, deviation.variables.isEmpty { isGeneral = false }
        var lucks: [Luck] = [], hits: (n: Int, p: Double)?
        for q in quantities {
            let random = q.exprs.variables.filter(Experiment.isRandom)
            if random.isEmpty {
                guard case .normal = q else { return nil }
                (lucks, isNormal) = (lucks + [.gaussian(mean: 0, deviation: 1)], true)
            } else if isGeneral, random != ["Z"] {
                lucks.append(.gaussian(mean: 3.1, deviation: 1.9))
            } else {
                guard let known = distribution(of: [q]) ?? (hasPhi && random == ["Z"] ? .gaussian(mean: 0, deviations: [1]) : nil) else { return nil }
                if case .gaussian = known { isNormal = true }
                if case .binomial(let n, let p) = known { hits = (n, p) }
                lucks.append(known.all[min(reading, known.all.count - 1)])
            }
        }
        var letters = Experiment.values(all.sorted(), isWhole: !isNormal, 0)
        if isGeneral {
            // The first letters in the alphabet are the smaller ones.
            if shift > 0 { for (i, name) in all.subtracting(["\\mu", "\\sigma", "n"]).sorted().enumerated() { letters[name] = (name.hasPrefix("z") ? 0 : 3.1) + (name.hasPrefix("z") ? 1 : 1.9) * (Double(shift) * 0.55 - 1.4 + 0.5 * Double(i)) } }
            (letters["\\mu"], letters["\\sigma"]) = (3.1, 1.9)
        } else {
            for name in ["\\mu", "\\sigma"] where all.contains(name) {
                guard let value = values[name], value.variables.isEmpty else { return nil }
                letters[name] = value.number()
            }
            // P(X = 0) = (1-p)^{n}, where p and n are known, but a and b in P(X = 0) = ab could be anything.
            let own = quantities.flatMap(\.exprs).variables
            for name in all where name != "\\mu" && name != "\\sigma" {
                if let hits, let value = ["n": Double(hits.n), "p": hits.p, "q": 1 - hits.p][name] { letters[name] = value } else if let value = values[name], value.variables.isEmpty, value.number().isFinite { letters[name] = value.number() } else if !own.contains(name) { return nil }
            }
        }
        var known = letters
        for (q, luck) in zip(quantities, lucks) {
            guard let world = Experiment([q], luck, letters: letters, seed: 0) else { return nil }
            for (name, other) in names where other == q { known[name] = world.value(q) }
        }
        let result = sides.map { $0.number(known) }
        return result.allSatisfy(\.isFinite) ? (result, isNormal) : nil
    }

    // MARK: A rule

    private enum Verdict {
        case right, depends, unknown
        /// `P(X\leq 2) = 0.6`: a value, not a rule
        case data
        case wrong(Mistake, String?)
    }

    /// Whether both sides are the same in three experiments of this kind; `nil` if there is none.
    private func holds(_ a: Expr, _ b: Expr, _ used: [ChanceQuantity], _ luck: Luck, _ names: [String: ChanceQuantity]? = nil) -> Bool? {
        var isCertain = a != .one && b != .one
        for seed in 0..<3 {
            guard let world = Experiment(used, luck, seed: seed) else { return nil }
            let (p, q) = (world.value(a, names ?? self.names), world.value(b, names ?? self.names))
            guard p.isFinite, q.isFinite else { return nil }
            // 0 = 0 says nothing.
            if abs(p - q) > 1e-9 * max(1, abs(p), abs(q)) || abs(p) < 1e-12 { return false }
            if abs(p - 1) > 1e-9 { isCertain = false }
        }
        // Nor does 1 = 1, if it is not written there.
        return !isCertain
    }

    private mutating func link(_ a: Expr, _ b: Expr, _ used: Set<String>) -> Verdict {
        guard a != b else { return .unknown }
        let quantities = used.sorted().compactMap { names[$0] }
        let isLetters = quantities.allSatisfy { q in !q.events.contains { $0.names.isEmpty } } || quantities.allSatisfy { $0.events.isEmpty }
        let hasRandom = quantities.flatMap(\.exprs).variables.contains(where: Experiment.isRandom), hasPhi = quantities.contains { if case .normal = $0 { return true } else { return false } }
        if let name = a.name, let q = names[name], let verdict = binomialTerm(q, b) { return verdict }
        if let sum = wrongJoin(a, b) { return sum }
        // \Phi(x) may be any function.
        if hasRandom || hasPhi && (hasChances || quantities.count > 1) {
            var isKnown = false
            // The numbers of the working may be rounded.
            let rough: Double = quantities.count == 1 || b.variables.isEmpty ? max(numberSlack(a), numberSlack(b)) : 0
            for reading in 0..<2 {
                guard let found = values([a, b], quantities, reading) else { continue }
                // z = 1.67 for \frac{5}{3}
                if abs(found.values[0] - found.values[1]) <= (found.isNormal ? tableSlack(quantities) : 1e-7) + rough, isEverywhere(a, b, quantities, reading) { return .right }
                isKnown = true
            }
            if isKnown {
                // The value itself is looked at with the whole line.
                if quantities.count == 1, a.name != nil, !b.variables.isEmpty, let known = distribution(of: quantities), case .binomial = known, let found = values([a, b], quantities, 0)?.values, let hint = hitSlip(quantities[0], found[1], unit: 0, known) { return .wrong(Mistake(.probability, hint, weight: 7), nil) }
                if quantities.count > 1, b.variables.isEmpty, let known = distribution(of: quantities) { return .wrong(Mistake(.probability, "These values do not belong to $\(given(known))$. Look them up again.", weight: 6), nil) }
                guard quantities.count == 1, a.variables.isEmpty || b.variables.isEmpty else { return explained(a, b, used, quantities, isSure: hasRandom || hasChances) }
                if a.name != nil || b.name != nil { return .data }
                let (side, result) = b.variables.isEmpty ? (a, b) : (b, a), name = latex(.variable(used.first!))
                guard let written = WrittenNumber(result), let exact = values([side, .variable(used.first!)], quantities, 0)?.values else { return .unknown }
                let places = max(3, min(6, written.hasPoint ? Int(clamped: (-log10(written.unit)).rounded()) : 4))
                return .wrong(Mistake(.probability, "$\(name)$ is about $\(Self.shown(exact[1], places))$. Put it in and work it out again.", weight: 6), "\(latex(side))\\approx \(Self.rounded(exact[0], places))")
            }
        }
        if quantities.count == 1 {
            if a.variables.isEmpty || b.variables.isEmpty { return .data }
            // V(X) = \sigma^{2}
            guard quantities[0].events.isEmpty, !hasPhi, a.variables.union(b.variables).subtracting(used).isSubset(of: ["\\mu", "\\sigma"]) else { return .unknown }
        }
        if hasPhi { return .unknown }
        let discrete = holds(a, b, quantities, .discrete(from: 0, isShort: false)), continuous = isLetters ? discrete : holds(a, b, quantities, .continuous)
        guard discrete != nil || continuous != nil else { return .unknown }
        if discrete == true, continuous == true { return .right }
        if discrete == true { return page.isContinuous && !page.isDiscrete ? .depends : .right }
        if continuous == true {
            if discrete == nil || page.isContinuous && !page.isDiscrete { return .right }
            return page.isDiscrete && !page.isContinuous ? explained(a, b, used, quantities, isSure: true) : .depends
        }
        let others: [Luck] = [.independent(isContinuous: false), .independent(isContinuous: true), .disjoint, .nested(isReversed: false), .nested(isReversed: true), .centred, .indicator, .symmetric, .mirrored, .twins]
        // Whoever writes the covariance does not mean 0.
        let hasCovariance = quantities.contains { if case .covariance = $0 { return true } else { return false } }
        func isIndependent(_ luck: Luck) -> Bool { if case .independent = luck { return true } else { return luck == .twins } }
        let isCertain = page.isDiscrete && !page.distributions.isEmpty
        if (isCertain ? [] : others.filter { luck in !hasCovariance || !isIndependent(luck) } + [.discrete(from: 1, isShort: false), .discrete(from: 0, isShort: true), .discrete(from: 1, isShort: true)]).contains(where: { holds(a, b, quantities, $0) == true }) {
            return needsProduct(a, b, quantities) ?? otherSign(a, b, quantities) ?? .depends
        }
        return explained(a, b, used, quantities, isSure: false)
    }

    /// `P(A\cup B) = P(A)+P(B)` where the page knows that both can happen at once
    private func needsProduct(_ a: Expr, _ b: Expr, _ all: [ChanceQuantity]) -> Verdict? {
        guard case .chance(.either(let p, let q), nil)? = a.name.flatMap({ names[$0] }), b == .sum(b.terms), b.terms.count == 2, b.terms.allSatisfy({ $0.name != nil }) else { return nil }
        guard page.known.contains(where: { $0.value > 0 && ($0.quantity == .chance(.both(p, q), given: nil) || $0.quantity == .chance(.both(q, p), given: nil)) }) else { return nil }
        let common = page.style.latex(.chance(.both(p, q), given: nil))
        return .wrong(Mistake(.probability, "Both can happen at once here, and this counts it twice: subtract $\(common)$.", weight: 7), Printer.join(a.latex + "=", b.latex) + "-" + common)
    }

    /// `P(A) = P(A\cap B)-P(A\cap\overline{B})`: with another sign it is a rule, and as it stands it only holds where one of the chances is 0.
    private func otherSign(_ a: Expr, _ b: Expr, _ all: [ChanceQuantity]) -> Verdict? {
        for (side, other, isRight) in [(b, a, true), (a, b, false)] {
            guard case .sum(let terms) = side, terms.count < 5 else { continue }
            for i in terms.indices {
                var new = terms
                let (isNegative, plain) = terms[i].unsigned
                new[i] = isNegative ? plain : .negative(plain)
                guard holds(.sum(new), other, all, .discrete(from: 0, isShort: false)) == true, holds(.sum(new), other, all, .independent(isContinuous: false)) != false else { continue }
                let sides = isRight ? (other, Expr.sum(new)) : (Expr.sum(new), other)
                return .wrong(Mistake(.probability, "Check the sign in front of $\(latex(plain))$.", weight: 6), Printer.join(latex(sides.0) + "=", latex(sides.1)))
            }
        }
        return nil
    }

    /// The page is about chances, so that `\Phi` is the normal distribution.
    private var hasChances: Bool { !page.distributions.isEmpty || !page.known.isEmpty || names.values.contains { !$0.events.isEmpty } }

    /// How far a chance may be off because z is rounded for the table: `\Phi(1.93)` for 1.9333, but not `\Phi(2)`
    private func tableSlack(_ all: [ChanceQuantity]) -> Double {
        let units = all.compactMap { q -> Double? in
            guard case .normal(let z) = q else { return nil }
            return WrittenNumber(z).map { $0.hasPoint ? max(0.01, $0.unit) : 0.01 } ?? 0.01
        }
        let isBetween = all.contains { q in q.events.contains { if case .both = $0 { return true } else { return false } } }
        return min(0.004, max(units.reduce(0) { $0 + 0.2 * $1 }, isBetween ? 0.004 : 0.002) + 0.0002)
    }

    /// `P(X \leq x) = \Phi(\frac{x+\mu}{\sigma})` has to hold for more than one x.
    private func isEverywhere(_ a: Expr, _ b: Expr, _ quantities: [ChanceQuantity], _ reading: Int) -> Bool {
        guard a.variables.union(b.variables).union(quantities.flatMap(\.exprs).variables).isSuperset(of: ["\\mu", "\\sigma"]) else { return true }
        return (1...3).allSatisfy { shift in values([a, b], quantities, reading, shift: shift).map { abs($0.values[0] - $0.values[1]) <= 0.004 } ?? true }
    }

    /// How far the value of a side may be off because its numbers are rounded
    private func numberSlack(_ e: Expr) -> Double {
        var units: Double = 0
        for node in e.terms + e.factors + [e] { if let written = WrittenNumber(node.unsigned.1), written.hasPoint, written.unit < 0.02 { units = max(units, written.unit) } }
        return 3 * units
    }

    /// `P(X=2) = \binom{5}{2}\cdot 0.3^{2}\cdot 0.7^{3}`: do the two chances and the exponents belong together?
    private func binomialTerm(_ q: ChanceQuantity, _ side: Expr) -> Verdict? {
        guard case .chance(.compare(let x, .equal, let count), nil) = q, x.name.map(Experiment.isRandom) == true else { return nil }
        let factors = side.factors
        guard factors.count == 3 || factors.count == 2, case .binomial(let n, let k)? = factors.first(where: { if case .binomial = $0 { return true } else { return false } }) else { return nil }
        let rest = factors.filter { if case .binomial = $0 { return false } else { return true } }
        guard rest.count == 2 else { return nil }
        let parts = rest.map { factor -> (base: Expr, exponent: Expr) in if case .power(let base, let exponent) = factor { return (base, exponent) } else { return (factor, .one) } }
        let names = side.variables.union(count.variables)
        guard names.isSubset(of: ["n", "k", "p", "q", "N", "i", "j", "r", "x", "m"]) else { return nil }
        let point: [String: Double] = ["n": 11, "N": 11, "k": 4, "i": 4, "j": 4, "r": 4, "x": 4, "m": 4, "p": 0.37, "q": 0.63]
        func value(_ e: Expr) -> Double { e.number(point) }
        let bases = parts.map { value($0.base) }, exponents = parts.map { value($0.exponent) }, size = value(n), chosen = value(k), wanted = value(count)
        guard (bases + exponents + [size, chosen, wanted]).allSatisfy(\.isFinite), bases.allSatisfy({ $0 > 0 && $0 < 1 }), chosen <= size, wanted <= size else { return nil }
        func isSame(_ a: Double, _ b: Double) -> Bool { abs(a - b) < 1e-9 }
        let isPair = isSame(bases[0] + bases[1], 1) || abs(bases[0] + bases[1] - 1) < 0.006 && side.hasDecimals, isTotal = isSame(exponents[0] + exponents[1], size)
        let isCount = isSame(chosen, wanted) || isSame(size - chosen, wanted), fits = isCount && (isSame(exponents[0], wanted) || isSame(exponents[1], wanted))
        // p^{n-k}(1-p)^{k}: p has to be the chance that is counted
        if isPair, isTotal, fits {
            if case .variable("p") = parts[0].base, !isSame(exponents[0], wanted) { return .wrong(Mistake(.probability, "The exponents are swapped: $p$ belongs to the $\(count.latex)$ hits.", weight: 6), nil) }
            return side.variables.isEmpty ? nil : .right
        }
        if isPair, !isTotal, isCount { return .wrong(Mistake(.probability, "Check the exponents: together they have to make $\(n.latex)$, one for every try.", weight: 7), nil) }
        if isPair, isTotal, isCount { return .wrong(Mistake(.probability, "Check the exponents: $\(count.latex)$ hits need the exponent $\(count.latex)$, and the rest are misses.", weight: 7), nil) }
        if !isPair, isTotal, fits { return .wrong(Mistake(.probability, "The chances of a hit and of a miss have to add up to $1$: check $\(parts[0].base.latex)$ and $\(parts[1].base.latex)$.", weight: 7), nil) }
        return nil
    }

    /// `P(A\cap B) = P(A)+P(B)` and `P(A\cup B) = P(A)\cdot P(B)`
    private func wrongJoin(_ a: Expr, _ b: Expr) -> Verdict? {
        guard case .chance(let event, nil)? = a.name.flatMap({ names[$0] }) else { return nil }
        func parts(_ all: [Expr]) -> [ChanceEvent] { all.compactMap { if case .chance(let event, nil)? = $0.name.flatMap({ names[$0] }) { return event } else { return nil } } }
        switch event {
        case .both(let p, let q) where b == .sum(b.terms) && b.terms.count == 2 && Set(parts(b.terms)) == [p, q]:
            return .wrong(Mistake(.probability, "Both at once is less likely than each alone, so the chances are multiplied and not added.", weight: 7), nil)
        case .either(let p, let q) where b == .product(b.factors) && b.factors.count == 2 && Set(parts(b.factors)) == [p, q]:
            return .wrong(Mistake(.probability, "The product is the chance that both happen. At least one of them is more likely than each alone.", weight: 7), nil)
        default: return nil
        }
    }

    // MARK: Why it is wrong

    private struct Change {
        var e: Expr
        var hint: String
        var order: Int
    }

    private mutating func explained(_ a: Expr, _ b: Expr, _ used: Set<String>, _ quantities: [ChanceQuantity], isSure: Bool) -> Verdict {
        if let moment = momentRule(a, b) ?? momentRule(b, a) { return moment }
        // P(\hat{X}\neq X) = P(E=1) and P(M\geq a, W\leq b) = P(W\geq 2a-b): how these variables belong together is said elsewhere, if at all.
        guard quantities.flatMap(\.events).allSatisfy(\.isAboutRandom) else { return .unknown }
        let endpoint = endpoint(a, b, quantities), hasPhi = quantities.contains { if case .normal = $0 { return true } else { return false } }
        if let endpoint, isSure || endpoint.isClear { return .wrong(Mistake(.probability, endpoint.hint, weight: 7), nil) }
        // \Phi(\frac{115-100}{15}) = \Phi(1.5)
        if hasPhi, quantities.count == 2, a.variables.count == 1, let first = a.variables.first, let second = b.variables.first, a.replacing(first, with: .variable(second)) == b, case .normal(let z)? = names[first], case .normal(let own)? = names[second], z.variables.isEmpty, own.variables.isEmpty, z.steps > 0, own.steps == 0, abs(z.number() - own.number()) > 0.011, abs(z.number() + own.number()) > 0.011 {
            return .wrong(Mistake(.arithmetic, "Check \(z.inline): it is $\(Self.shown(z.number(), 2))$, not \(own.inline).", weight: 7), nil)
        }
        if hasPhi, let hint = otherStandard(quantities) { return .wrong(Mistake(.probability, hint, weight: 7), nil) }
        // V(X) = \sigma
        let isMoment = a.variables.union(b.variables).contains { $0 == "\\mu" || $0 == "\\sigma" }
        // One thing written differently makes it a rule.
        for (side, other, isRight) in [(b, a, true), (a, b, false)] {
            for change in changes(side).sorted(by: { $0.order < $1.order }) {
                guard change.e != other, !Deadline.isOver else { continue }
                let found = change.e.variables.union(other.variables).compactMap { names[$0] }
                guard !found.isEmpty else { continue }
                let isRule: Bool
                if hasPhi {
                    isRule = (0..<2).contains { reading in
                        guard let new = values([change.e, other], found, reading)?.values else { return false }
                        return abs(new[0] - new[1]) < 0.004
                    }
                } else {
                    guard found.count > 1 || isMoment || other == .one else { continue }
                    isRule = holds(change.e, other, found, .discrete(from: 0, isShort: false)) == true || holds(change.e, other, found, .continuous) == true
                }
                guard isRule else { continue }
                let (new, old) = (latex(change.e), latex(other))
                // P(A|B) = P(A|B) is no help.
                return .wrong(Mistake(.probability, change.hint, weight: 6), new == old ? nil : Printer.join((isRight ? old : new) + "=", isRight ? new : old))
            }
        }
        return isSure ? .wrong(Mistake(.probability, "These two are not the same for this distribution: check which values each side counts.", weight: 5), nil) : .unknown
    }

    /// `P(X < 129) = \Phi(2)` with a mean of 100 and a standard deviation of 15
    private func otherStandard(_ quantities: [ChanceQuantity]) -> String? {
        let bounds = quantities.compactMap { q -> Expr? in if case .chance(.compare(_, let relation, let bound), nil) = q, relation.isInequality { return bound } else { return nil } }, places = quantities.compactMap { q -> Expr? in if case .normal(let z) = q { return z } else { return nil } }
        guard bounds.count == 1, places.count == 1, quantities.count == 2, bounds[0].variables.isEmpty, places[0].variables.isEmpty, page.distributions.count == 1, case .gaussian(let mean, let all)? = page.distributions.values.first, all.count == 1, all[0] > 0 else { return nil }
        let z = (bounds[0].number() - mean) / all[0], own = places[0].number()
        guard z.isFinite, own.isFinite, WrittenNumber(places[0]) != nil || WrittenNumber(places[0].unsigned.1) != nil, abs(abs(z) - abs(own)) > 0.011 else { return nil }
        let shift = Self.shown(abs(mean), 4), top = "\(bounds[0].latex)\(mean < 0 ? "+" : "-")\(shift)"
        return "Here $z=\\frac{\(top)}{\(Self.shown(all[0], 4))}$ is about $\(Self.shown(z, 2))$, not \(places[0].inline)."
    }

    private func latex(_ e: Expr) -> String {
        e.map { node in node.name.flatMap { names[$0] }.map { q in .variable(page.style.latex(q)) } ?? node }.latex
    }

    /// Values that one side counts and the other does not: `P(X\geq 3) = 1-P(X\leq 3)`
    private func endpoint(_ a: Expr, _ b: Expr, _ all: [ChanceQuantity]) -> (hint: String, isClear: Bool)? {
        guard all.allSatisfy({ if case .chance(_, nil) = $0 { return true } else { return false } }), let world = Experiment(all, .discrete(from: 0, isShort: false), seed: 0) else { return nil }
        /// How often every place is counted, if the side is a sum of chances and whole numbers.
        func counted(_ e: Expr) -> [Double]? {
            let used = e.variables.sorted()
            guard used.allSatisfy({ names[$0] != nil }) else { return nil }
            var zero: [String: Double] = [:]
            for name in used { zero[name] = 0 }
            let start = e.number(zero)
            var counts = Array(repeating: start, count: world.count), check = start
            var random = SeededRandom(7), point = zero
            for name in used {
                var one = zero
                one[name] = 1
                let factor = e.number(one) - start
                for (i, holds) in world.holds(names[name]!.events[0]).enumerated() where holds { counts[i] += factor }
                let value = Double.random(in: 0...1, using: &random)
                point[name] = value
                check += factor * value
            }
            return abs(e.number(point) - check) < 1e-9 && counts.allSatisfy(\.isFinite) ? counts : nil
        }
        guard let left = counted(a), let right = counted(b) else { return nil }
        let off = left.indices.filter { abs(left[$0] - right[$0]) > 1e-9 }, same = left.indices.filter { abs(left[$0] - right[$0]) < 1e-9 && left[$0] != 0 }
        guard !off.isEmpty, off.count <= 2, !same.isEmpty, let i = off.first(where: { world.place($0).value != nil }), let value = world.place(i).value else { return nil }
        guard all.flatMap(\.exprs).variables.allSatisfy(Experiment.isRandom) else {
            return ("Check the endpoints: one value is counted on one side only.", off.count == 1)
        }
        let shown = Self.shown(value, 0), x = all.flatMap(\.exprs).variables.first ?? "X"
        let hint = left[i] > right[i] && left[i] > 0 && right[i] <= 0 ? "Check the endpoints: the right side leaves out $\(x)=\(shown)$, which belongs to the left side."
            : right[i] > left[i] && left[i] <= 0 ? "Check the endpoints: the right side counts $\(x)=\(shown)$ as well, which does not belong to the left side."
            : "Check the endpoints: $\(x)=\(shown)$ is not counted the same on both sides."
        return (hint, off.count == 1 && same.count > 1 || same.count > 2)
    }

    /// Factors and constants in a mean, a variance or a deviation: `V(2X+1) = 2V(X)+1`
    private func momentRule(_ a: Expr, _ b: Expr) -> Verdict? {
        guard let name = a.name, let q = names[name], let inside = q.inside.first, q.inside.count == 1 else { return nil }
        let variables = inside.variables.filter(Experiment.isRandom).sorted(), own = b.variables.filter { names[$0] != nil }
        guard !own.isEmpty, own.allSatisfy({ names[$0]!.events.isEmpty }) else { return nil }
        func has(_ make: (Expr) -> ChanceQuantity, _ e: Expr) -> Bool { own.contains { names[$0] == make(e) } }
        if variables.count == 1, case let x = Expr.variable(variables[0]), inside != x {
            // The slope and the constant of the expression in the brackets
            func isLinear() -> Bool {
                var letters = Experiment.values(inside.variables.subtracting(variables).sorted(), isWhole: false, 1)
                let points = [0.0, 1, 2.5].map { value -> Double in letters[variables[0]] = value; return inside.number(letters) }
                return points.allSatisfy(\.isFinite) && abs(points[0] + 2.5 * (points[1] - points[0]) - points[2]) < 1e-9
            }
            let isOnly = own.count == 1
            switch q {
            case .mean where isLinear() && isOnly && has(ChanceQuantity.mean, x):
                return .wrong(Mistake(.probability, "The mean follows the same steps as the variable: multiply $\(page.style.latex(.mean(x)))$ by the factor, then add the constant once.", weight: 7), nil)
            case .variance where isLinear() && isOnly && has(ChanceQuantity.variance, x):
                return .wrong(Mistake(.probability, "In a variance a constant that is added drops out, and a factor is squared.", weight: 7), nil)
            case .deviation where isLinear() && isOnly && has(ChanceQuantity.deviation, x):
                return .wrong(Mistake(.probability, "In a standard deviation a constant that is added drops out, and a factor comes out as its absolute value.", weight: 7), nil)
            case .mean where isOnly && has(ChanceQuantity.mean, x) && b != a:
                guard case .power(.variable, _) = inside else { return nil }
                return .wrong(Mistake(.probability, "The mean of the squares is not the square of the mean.", weight: 7), nil)
            default: return nil
            }
        }
        if variables.count == 2, case .deviation = q, own.count == 2, own.allSatisfy({ if case .deviation = names[$0]! { return true } else { return false } }), b == .sum(b.terms) {
            return .wrong(Mistake(.probability, "Standard deviations do not add. Add the variances and take the root at the end.", weight: 7), nil)
        }
        if variables.count == 2, case .variance = q, inside == .sum(inside.terms), inside.terms.count == 2, inside.terms[1].unsigned.isNegative, own.count == 2, own.allSatisfy({ if case .variance = names[$0]! { return true } else { return false } }), case .sum(let terms) = b, terms.count == 2, terms[1].unsigned.isNegative {
            return .wrong(Mistake(.probability, "Variances add, also for a difference: subtracting $\(variables[1])$ does not make the result less uncertain.", weight: 7), nil)
        }
        return nil
    }

    private mutating func named(_ q: ChanceQuantity) -> Expr {
        let name = "\\event{" + page.style.latex(q) + "}"
        names[name] = q
        return .variable(name)
    }

    /// Every version of a side with one thing written differently
    private mutating func changes(_ side: Expr) -> [Change] {
        var rules = self
        let letters = side.variables.compactMap { names[$0] }.flatMap(\.events).reduce(into: Set<String>()) { $0.formUnion($1.names) }.union(names.values.flatMap(\.events).reduce(into: Set<String>()) { $0.formUnion($1.names) }).sorted()
        let hasMoments = names.values.contains { if case .normal = $0 { return false } else { return $0.events.isEmpty } }, hasCovariance = names.values.contains { if case .covariance = $0 { return true } else { return false } }
        // 1-2\Phi(1)
        let turned: Expr = side.terms.count == 2 && side.terms[1].unsigned.isNegative && !side.terms[0].unsigned.isNegative ? .sum([side.terms[1].unsigned.1, .negative(side.terms[0])]) : .negative(side)
        var all: [(Expr, (String, Int))] = side.changed { node in
            var found: [(Expr, (String, Int))] = []
            switch node {
            case .product(let factors) where factors.count == 2:
                // 2P(X=0): the factor is one that nobody needs.
                for (i, j) in [(0, 1), (1, 0)] {
                    guard case .chance(.name(let name), nil)? = factors[i].name.flatMap({ rules.names[$0] }), case .chance(_, .name(let given)?)? = factors[j].name.flatMap({ rules.names[$0] }), given != name else { continue }
                    let new = rules.named(.chance(.name(given), given: nil))
                    found.append((.product(i == 0 ? [new, factors[1]] : [factors[0], new]), ("$\(rules.latex(factors[j]))$ has to be multiplied by the chance of its condition, not by $\(rules.latex(factors[i]))$.", 0)))
                }
                if factors[0].int != nil { found.append((factors[1], ("The factor $\(factors[0].latex)$ does not belong here.", 5))) }
            case .number(let value) where value.isInteger:
                if value != .one { found.append((.one, ("All chances together make $1$, so the opposite has $1$ minus the chance.", 0))) }
            case .sum(let terms) where terms.count < 8:
                for i in terms.indices {
                    var new = terms
                    let (isNegative, plain) = terms[i].unsigned
                    new[i] = isNegative ? plain : .negative(plain)
                    let what = "$\(rules.latex(plain))$", isCommon = plain.name.flatMap { rules.names[$0] }.map { if case .chance(.both, nil) = $0 { return true } else { return false } } == true
                    found.append((.sum(new), (isCommon && !isNegative ? "What lies in both is counted twice already: subtract \(what) once." : "Check the sign in front of \(what).", 1)))
                    new.remove(at: i)
                    if new.count > 1 { found.append((.sum(new), ("The term \(what) does not belong here.", 6))) }
                }
            case .variable(let name):
                guard let q = rules.names[name] else { break }
                if case .covariance = q { found.append((.product([.two, node]), ("The covariance counts twice here.", 1))) }
                if case .normal(let z) = q {
                    if case .quotient(.sum(let terms), let width) = z, terms.count == 2, !terms[1].unsigned.isNegative { found.append((rules.named(.normal(.quotient(.sum([terms[0], .negative(terms[1])]), width))), ("Subtract the mean from the value.", 0))) }
                    if case .quotient(.sum(let terms), let width) = z, terms.count == 2, terms[1].unsigned.isNegative {
                        for deviation in rules.deviations where abs(width.number() - deviation) > 1e-9 {
                            guard let exact = Rational(near: deviation) else { continue }
                            found.append((rules.named(.normal(.quotient(.sum(terms), Expr(exact)))), ("Divide by the standard deviation.", 0)))
                        }
                        found.append((rules.named(.normal(.quotient(.sum([terms[1].unsigned.1, .negative(terms[0])]), width))), ("Subtract the mean from the value, not the value from the mean.", terms[0].name == "\\mu" || z.number() < 0 ? 0 : 3)))
                    }
                    found.append((.sum([.one, .negative(node)]), ("$\\Phi(\(z.latex))$ is the chance to stay below $\(z.latex)$. The chance to be above is $1$ minus it.", 1)))
                    break
                }
                for (new, hint, order) in rules.variants(q, letters) { found.append((rules.named(new), (hint, order))) }
                if hasMoments, case .mean(let x) = q, x.name != nil { found.append((.power(node, 2), ("The mean has to be squared here: the variance is the mean of the squares minus the square of the mean.", 2))) }
            case .quotient(let a, let b):
                if case .chance(.name(let name), nil)? = b.name.flatMap({ rules.names[$0] }) {
                    for other in letters where other != name { found.append((.quotient(a, rules.named(.chance(.name(other), given: nil))), ("Divide by the chance of the condition, not by $\(rules.latex(b))$.", 0))) }
                }
                found.append((.quotient(b, a), ("The fraction is upside down.", 2)))
            case .power(let base, 2) where base.name.flatMap({ rules.names[$0] }) != nil: found.append((base, ("There is no square here.", 3)))
            case .function, .root: break
            default: break
            }
            return found
        }
        if hasMoments {
            all.append((turned, ("The two parts are the wrong way round: the \(hasCovariance ? "covariance is the mean of the product minus the product of the means" : "variance is the mean of the squares minus the square of the mean").", 1)))
            all.append((.root(side, index: 2), ("The standard deviation is the root of the variance.", 1)))
            all.append((.power(side, 2), ("The variance is the square of the standard deviation.", 1)))
        }
        if !hasMoments, side.terms.count == 2 { all.append((turned, ("The two parts are the wrong way round: a chance is never negative.", 0))) }
        // P(A) = P(A|B)+P(A|\overline{B})
        let conditional = side.map { node in
            guard case .chance(let event, let given?)? = node.name.flatMap({ rules.names[$0] }) else { return node }
            return rules.named(.chance(event, given: nil)) == node ? node : .product([rules.named(.chance(given, given: nil)), node])
        }
        if conditional != side { all.append((conditional, ("A conditional chance counts only within its condition: multiply each one by the chance of the condition.", 4))) }
        // P(A|B) = P(B|A)P(B)/P(A)
        let single = side.variables.filter { if case .chance(.name, nil)? = rules.names[$0] { return true } else { return false } }.sorted()
        if single.count == 2 {
            let swapped = side.map { $0.name == single[0] ? .variable(single[1]) : $0.name == single[1] ? .variable(single[0]) : $0 }
            all.append((swapped, ("$\(rules.latex(.variable(single[0])))$ and $\(rules.latex(.variable(single[1])))$ are the wrong way round.", 2)))
        }
        self = rules
        return all.map { Change(e: $0.0, hint: $0.1.0, order: $0.1.1) }
    }

    /// Every standard deviation that the page gives
    private var deviations: [Double] {
        var all: [Double] = []
        for case .gaussian(_, let some) in page.distributions.values { all += some }
        if let e = values["\\sigma"], e.variables.isEmpty { all.append(e.number()) }
        return all.filter(\.isFinite)
    }

    private func variants(_ q: ChanceQuantity, _ letters: [String]) -> [(ChanceQuantity, String, Int)] {
        var all: [(ChanceQuantity, String, Int)] = []
        guard case .chance(let event, let given) = q else { return [] }
        let shown = page.style.latex(q)
        if let given {
            all.append((.chance(given, given: event), "Event and condition are the wrong way round in $\(shown)$.", 3))
            all.append((.chance(event.opposite, given: given.opposite), "The opposite belongs to the event, not to the condition: the condition stays the same.", 2))
        }
        all.append((.chance(event.opposite, given: given), "$\(shown)$ is the chance of the opposite event.", 3))
        switch event {
        case .both(let a, let b):
            if case .not(let inner) = b { all.append((.chance(.both(a, inner), given: given), "Check the bar in $\(shown)$.", 3)) }
            if case .not(let inner) = a {
                all.append((.chance(.both(inner, b), given: given), "Check the bar in $\(shown)$.", 3))
                all.append((.chance(.both(inner, .not(b)), given: given), "The bar stands above the wrong event in $\(shown)$.", 0))
            }
            all.append((.chance(.either(a, b), given: given), "Check $\\cap$ and $\\cup$ in $\(shown)$.", 2))
        case .either(let a, let b): all.append((.chance(.both(a, b), given: given), "Check $\\cap$ and $\\cup$ in $\(shown)$.", 2))
        case .not(.both(let a, let b)): all.append((.chance(.not(.either(a, b)), given: given), "Check $\\cap$ and $\\cup$ in $\(shown)$: the opposite of \"both\" is \"at least one not\".", 2))
        case .not(.either(let a, let b)): all.append((.chance(.not(.both(a, b)), given: given), "Check $\\cap$ and $\\cup$ in $\(shown)$: the opposite of \"at least one\" is \"none\".", 2))
        case .name(let name) where given == nil:
            for other in letters where other != name { all.append((.chance(.name(other), given: nil), "$\(shown)$ is the chance of the wrong event here.", 1)) }
        case .compare(let x, let relation, let bound):
            if relation.isInequality { all.append((.chance(.compare(x, relation.otherStrictness, bound), given: given), "Check the endpoint in $\(shown)$.", 2)) }
            for step in [-1, 1] {
                let new = bound.int.map { Expr($0 + step) } ?? (step < 0 ? bound - .one : bound + .one)
                all.append((.chance(.compare(x, relation, new), given: given), "Check the endpoint in $\(shown)$.", 2))
            }
            if case .sum(let terms) = bound, terms.count == 2, terms[1].unsigned.1.int != nil {
                let (isNegative, plain) = terms[1].unsigned
                all.append((.chance(.compare(x, relation, .sum([terms[0], isNegative ? plain : .negative(plain)])), given: given), "Check the endpoint in $\(shown)$.", 2))
            }
            if relation.isInequality { all.append((.chance(.compare(x, relation.flipped, bound), given: given), "Check the direction in $\(shown)$.", 2)) }
        default: break
        }
        return all
    }

    // MARK: Numbers

    /// `P(X\leq 3) = 0.65`: is it possible, does it fit the distribution, and does it fit what is known from above?
    private mutating func number(_ sides: [Expr?], _ relations: [Relation]) -> Verdict {
        guard sides.count > 1, let first = sides[0], let last = sides[sides.count - 1], last.variables.isEmpty else { return .unknown }
        guard let name = first.name, let q = names[name] else { return found(first, last) }
        let value = last.number()
        guard value.isFinite else { return .unknown }
        let written = WrittenNumber(last), unit = written.map { $0.hasPoint ? $0.unit : 0 } ?? 0, shown = page.style.latex(q)
        // P(A) = 1.2
        switch q {
        case .chance(let event, let given):
            let isPlain = given == nil && event.names.contains { $0.count == 1 } && page.known.isEmpty && !page.isDiscrete && !page.isContinuous
            if value < -1e-9, !isPlain || value > -1 { return .wrong(Mistake(.probability, "A chance is never negative.", weight: 6), nil) }
            if value > 1 + 2 * unit + 1e-6, isPlain ? value < 2 : true {
                return .wrong(Mistake(.probability, last.percentage == nil && value > 1.9 && value <= 100 ? "A chance is at most $1$. Is this meant in per cent?" : "A chance is never larger than $1$, which is $100\\%$.", weight: 6), nil)
            }
        case .variance where value < -1e-9: return .wrong(Mistake(.probability, "A variance is a mean of squares, so it is never negative.", weight: 6), nil)
        case .deviation where value < -1e-9: return .wrong(Mistake(.probability, "A standard deviation is never negative.", weight: 6), nil)
        default: break
        }
        if case .mean(.variable) = q, let sum = sides[1], let total = totalChance(sum), total > 1.011 {
            return .wrong(Mistake(.probability, "The chances add up to $\(Self.shown(total, 3))$ here, but together they have to make $1$.", weight: 7), nil)
        }
        // Steps before the last one may have been rounded.
        var slack: Double = 1.01 * unit + 1e-9
        if sides.count > 2, unit > 0 { slack = 3 * unit + 0.0015 * max(abs(value), 0.2) }
        var verdict = Verdict.unknown
        if case .normal(let z) = q, let exact = z.variables.isEmpty ? Experiment.normal(z.number()) : nil, value > 0, value < 1, unit > 0 {
            if abs(exact - value) <= slack + 2e-4 { return .right }
            // \Phi may be another function.
            guard hasChances || abs(exact - value) < 0.12 && unit < 0.002 else { return .unknown }
            let isTurned = abs(1 - exact - value) <= slack + 2e-4
            return .wrong(Mistake(.probability, isTurned ? "This is the chance to be above $\(z.latex)$. $\\Phi$ gives the chance to stay below." : "Look up this value again.", weight: 6), "\\Phi(\(z.latex))\\approx \(Self.shown(exact, max(3, Int(clamped: (-log10(unit)).rounded()))))")
        }
        if q.exprs.variables.allSatisfy(Experiment.isRandom), let known = distribution(of: [q]), !page.isContinuous || page.isContinuous != page.isDiscrete {
            let exact = known.all.compactMap { Experiment([q], $0, seed: 0)?.value(q) }.filter(\.isFinite)
            let more = page.isContinuous ? tableSlack([q]) : 0
            if !exact.isEmpty {
                if exact.contains(where: { abs($0 - value) <= slack + more }) { verdict = .right } else {
                    // P(X\geq1) = 1 may be 0.9999 cut off.
                    if value == 1, exact[0] > 0.995, exact[0] < 1 { return .unknown }
                    let digits: Int = unit > 0 ? Int(clamped: (-log10(unit)).rounded()) : 4, places = max(3, min(6, digits))
                    var isCounted = false
                    if case .binomial = known { isCounted = true }
                    // 0.6496 is P(X\leq 3), not P(X<3).
                    for (other, _, order) in variants(q, []) where order == 2 && (page.isDiscrete || isCounted) {
                        if case .chance(let event, _) = other, event == q.events[0] { continue }
                        guard let near = known.all.compactMap({ Experiment([other], $0, seed: 0)?.value(other) }).first(where: { abs($0 - value) <= slack }), near > 20 * unit, near < 1 - unit || value == 1 else { continue }
                        var isValue = false
                        if case .chance(.compare(_, .equal, _), _) = q { isValue = true }
                        let hint = "This is the value of $\(page.style.latex(other))$. " + (isValue ? "Check the number of hits and the exponents." : "Look at the endpoint again.")
                        return .wrong(Mistake(.probability, hint, weight: 7), "\(shown)\\approx \(Self.rounded(exact[0], places))")
                    }
                    if let hint = hitSlip(q, value, unit: unit, known) { return .wrong(Mistake(.probability, hint, weight: 7), "\(shown)\\approx \(Self.rounded(exact[0], places))") }
                    return .wrong(Mistake(.probability, "With $\(given(known))$ this chance has another value. Work it out again.".replacingOccurrences(of: "chance", with: q.events.isEmpty ? "number" : "chance"), weight: 6), "\(shown)\\approx \(Self.rounded(exact[0], places))")
                }
            }
        }
        if case .unknown = verdict { verdict = fits(q, value, unit) }
        if case .wrong = verdict { return verdict }
        if let i = page.known.firstIndex(where: { $0.quantity == q }) {
            // P(A) = 0.3 and later P(A) = 0.5: another exercise
            if abs(page.known[i].value - value) > page.known[i].unit + unit + 1e-9 { page.known = [] } else { page.known.remove(at: i) }
        }
        var isPhi = false
        if case .normal = q { isPhi = true }
        if !isPhi || hasChances { page.known.append(.init(quantity: q, value: value, unit: unit, latex: last.latex, line: line)) }
        if page.known.count > 8 { page.known.removeFirst() }
        if case .normal(let z) = q, let letter = z.name { wants(letter, value) }
        if case .chance(.compare(.variable("Z"), let relation, let z), nil) = q, let letter = z.name, !Experiment.isRandom(letter), page.isContinuous { wants(letter, relation == .less || relation == .lessOrEqual ? value : 1 - value) }
        return verdict
    }

    /// `1\cdot 0.2+2\cdot 0.5+3\cdot 0.4`: the sum of the chances
    private func totalChance(_ sum: Expr) -> Double? {
        guard case .sum(let terms) = sum, terms.count > 1 else { return nil }
        let pairs = terms.map { $0.factors.count == 2 ? $0.factors.map { $0.number() } : [] }
        guard pairs.allSatisfy({ $0.count == 2 && $0[0].isFinite && $0[1].isFinite }) else { return nil }
        for i in [1, 0] where pairs.allSatisfy({ $0[i] > 0 && $0[i] < 1 }) && pairs.allSatisfy({ $0[1 - i].rounded() == $0[1 - i] }) { return pairs.reduce(0) { $0 + $1[i] } }
        return nil
    }

    /// The `z` with `\Phi(z) = p`
    private mutating func wants(_ letter: String, _ p: Double) {
        guard p > 1e-6, p < 1 - 1e-6 else { return }
        var (low, high) = (-8.0, 8.0)
        for _ in 0..<60 {
            let middle = (low + high) / 2
            if Experiment.normal(middle) < p { low = middle } else { high = middle }
        }
        page.wanted[letter] = (low + high) / 2
    }

    /// `z = 1.645` below `\Phi(z) = 0.95`
    private mutating func found(_ first: Expr, _ last: Expr) -> Verdict {
        guard let letter = first.name, let exact = page.wanted[letter], let written = WrittenNumber(last), written.hasPoint else { return .unknown }
        page.wanted[letter] = nil
        // Tables give the nearest of their rows.
        if abs(Experiment.normal(written.value) - Experiment.normal(exact)) < 0.0012 || abs(written.value - exact) <= 1.01 * written.unit { return .right }
        let hint = abs(written.value + exact) < 0.011 ? "Check the sign: for a chance below $0.5$ the value is negative, above it is positive." : "This does not belong to the chance above: $\\Phi(\(Self.shown(written.value, 3)))$ is about $\(Self.shown(Experiment.normal(written.value), 4))$."
        return .wrong(Mistake(.probability, hint, weight: 6), "\(letter)\\approx \(Self.shown(exact, 3))")
    }

    /// `P(X>2) = 0.4` below `P(X\leq 2) = 0.6`
    private mutating func fits(_ q: ChanceQuantity, _ value: Double, _ unit: Double) -> Verdict {
        let near = page.known.filter { $0.quantity != q && line - $0.line <= 5 }.suffix(5)
        guard !near.isEmpty, case .chance = q else { return .unknown }
        let olds = Array(near), all = [q] + olds.map(\.quantity)
        func experiments(_ luck: Luck) -> [Experiment]? {
            let all = (0..<3).compactMap { Experiment(all, luck, seed: $0) }
            return all.count == 3 ? all : nil
        }
        let discrete = experiments(.discrete(from: 0, isShort: false)), continuous = q.events.contains { !$0.names.isEmpty } ? discrete : experiments(.continuous)
        typealias Rule = (parts: [Int], value: ([Double]) -> Double, hint: String)
        var rules: [Rule] = []
        let n = olds.count
        let shown = olds.map { "$" + page.style.latex($0.quantity) + "$" }
        func add(_ parts: [Int], _ hint: String, _ value: @escaping ([Double]) -> Double) { rules.append((parts, value, hint)) }
        for i in 0..<n {
            add([i], "Together with $\(page.style.latex(olds[i].quantity))=\(olds[i].latex)$ this has to make $1$.") { (v: [Double]) -> Double in 1 - v[i] }
            add([i], "This is the same event as \(shown[i]) above, so it has the same chance.") { (v: [Double]) -> Double in v[i] }
            for j in 0..<n where j != i {
                let start = "This does not fit \(shown[i]) and \(shown[j]) above: "
                add([i, j], start + "it is their difference.") { (v: [Double]) -> Double in v[i] - v[j] }
                add([i, j], start + "divide the first by the second.") { (v: [Double]) -> Double in v[i] / v[j] }
                guard i < j else { continue }
                add([i, j], start + "it is their sum.") { (v: [Double]) -> Double in v[i] + v[j] }
                add([i, j], start + "all three together make $1$.") { (v: [Double]) -> Double in 1 - v[i] - v[j] }
                add([i, j], start + "it is their product.") { (v: [Double]) -> Double in v[i] * v[j] }
                for k in 0..<n where k != i && k != j {
                    add([i, j, k], "This does not fit the values above: add \(shown[i]) and \(shown[j]), then subtract \(shown[k]), which is counted twice.") { (v: [Double]) -> Double in v[i] + v[j] - v[k] }
                }
            }
        }
        // All parts of the line above
        if n > 2 {
            for bits in 0..<(1 << n) where bits.nonzeroBitCount > 2 {
                let parts = (0..<n).filter { bits >> $0 & 1 == 1 }
                add(parts, "This does not fit the values above: add them up.") { (v: [Double]) -> Double in parts.reduce(0) { $0 + v[$1] } }
                add(parts, "This does not fit the values above: together they have to make $1$.") { (v: [Double]) -> Double in 1 - parts.reduce(0) { $0 + v[$1] } }
            }
        }
        func holds(_ rule: Rule, _ worlds: [Experiment]) -> Bool {
            worlds.allSatisfy { world in abs(world.value(q) - rule.value(olds.map { world.value($0.quantity) })) < 1e-9 }
        }
        for rule in rules {
            let isDiscrete = discrete.map { holds(rule, $0) }, isContinuous = continuous.map { holds(rule, $0) }
            guard isDiscrete == true || isContinuous == true else { continue }
            let expected: Double = rule.value(olds.map(\.value))
            // 0.3 is exact, 0.333 may be rounded.
            let units = ([unit] + rule.parts.map { olds[$0].unit }).filter { $0 < 0.05 }, step = units.max() ?? 0
            let error: Double = 1e-9 + (rule.parts.count == 1 ? 0.51 : 0.51 * Double(rule.parts.count + 1)) * step, far: Double = 1e-9 + 1.01 * Double(rule.parts.count + 1) * step
            let isGeneral: Bool = isDiscrete != false && isContinuous != false
            if abs(expected - value) <= error {
                let isRight: Bool = isDiscrete == true ? !page.isContinuous : page.isContinuous
                return isGeneral || isRight ? .right : .unknown
            }
            // Only where it holds for every kind of variable, or where the page says which kind it is
            var isSure = isGeneral
            if isDiscrete == true, page.isDiscrete, !page.isContinuous { isSure = true }
            if isContinuous == true, page.isContinuous, !page.isDiscrete { isSure = true }
            guard isSure, expected > -error, expected < 1 + error, abs(expected - value) > far else { return .unknown }
            return .wrong(Mistake(.probability, rule.hint, weight: 6), nil)
        }
        // P(A) = 0.4 and P(A\cap B) = 0.5
        guard case .chance(let event, nil) = q, let world = discrete?.first else { return .unknown }
        let other = continuous?.first ?? world
        for old in olds {
            guard case .chance(let before, nil) = old.quantity, abs(old.value - value) > 1.5 * ((unit < 0.05 ? unit : 0) + (old.unit < 0.05 ? old.unit : 0)) + 1e-9 else { continue }
            func isPart(_ a: ChanceEvent, _ b: ChanceEvent) -> Bool { [world, other].allSatisfy { w in zip(w.holds(a), w.holds(b)).allSatisfy { !$0 || $1 } } }
            if value > old.value ? isPart(event, before) : isPart(before, event) {
                let (less, more) = value > old.value ? (q, old.quantity) : (old.quantity, q)
                return .wrong(Mistake(.probability, "$\(page.style.latex(less))$ cannot be larger than $\(page.style.latex(more))$: whenever the first happens, the second does as well.", weight: 6), nil)
            }
        }
        return .unknown
    }
}
