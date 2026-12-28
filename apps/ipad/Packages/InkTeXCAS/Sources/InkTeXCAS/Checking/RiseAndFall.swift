import Foundation

/// `f'(x) > 0 \text{ for } x > 1`, `f\text{ is increasing on }(1,\infty)`, `x < 0 \Rightarrow \text{concave down}`: how a graph runs in a part of the plane.
struct RiseAndFall {
    /// `f'(x) > 0` and "increasing" are about the first derivative, `f''(x) > 0` and "concave up" about the second.
    struct Trait: Equatable {
        var order: Int
        var isPositive: Bool
        /// Said in words
        var isWord: Bool
        /// `f'(x) > 0`, where 0 itself is not enough
        var isStrict = false
    }

    private let name: String, letter: String
    private let body: Expr
    private var claims: [(traits: [Trait], zone: Zone)] = []
    /// `x \geq 0` behind the formula. `nil` for a range that is no single inequality.
    private var limits: [Chain?] = []
    /// `f'(x) > 0 \Rightarrow \text{decreasing}`: the sign that the words do not fit
    private var misread: Trait?
    /// `f'(x) = 3x^{2}-3 > 0`: the formula in the middle is not looked at here.
    private(set) var hasFormula = false

    /// - Parameter page: The functions so far. The words have to be about one of them.
    init?(_ latex: String, _ page: Derivation) {
        guard latex.utf8.count < 300, latex.contains(":") || latex.contains("\\text") || latex.contains("arrow") else { return nil }
        let isPrimed = latex.contains("'") || latex.contains("prime")
        guard isPrimed || latex.contains("\\frac{d") || latex.lowercased().contains("concave") || Self.hasWord(latex) else { return nil }
        // y = x^{2}, A = x(20-x)
        let values = page.scope.values.filter { name, _ in name == "y" || isPrimed && (latex.contains(name + "'") || latex.contains(name + "^{\\prime")) }
        let functions = page.scope.functions.filter { $0.value.parameters.count == 1 }.map { ($0.key, $0.value.body) } + values.map { ($0.key, $0.value) }
        var found: RiseAndFall?
        for (name, body) in functions.sorted(by: { $0.0 < $1.0 }) where body.variables.count == 1 && !body.hasUnknownFunction && !body.usesCalculus && !body.hasOpenPart && !body.hasMatrix {
            guard let one = RiseAndFall(latex, name, body, isOnly: functions.count == 1 || page.slopes.entries.last?.name == name) else { continue }
            if found != nil { return nil }
            found = one
        }
        guard let found else { return nil }
        self = found
        limits = page.limits.filter { $0.variables == [letter] }.map(\.chain)
    }

    private init?(_ latex: String, _ name: String, _ body: Expr, isOnly: Bool) {
        guard let letter = body.variables.first, let pieces = Piece.all(latex, letter) else { return nil }
        (self.name, self.letter, self.body) = (name, letter, body)
        // Traits and zones take turns: what stands next to each other belongs together.
        enum Block { case traits([Trait]), zone([String], isOr: Bool) }
        var blocks: [Block] = [], isNamed = false, isOr = false, isForAll = false
        func add(_ trait: Trait) { if case .traits(let all)? = blocks.last { blocks[blocks.count - 1] = .traits(all + [trait]) } else { blocks.append(.traits([trait])) } }
        func add(_ part: String?) {
            if case .zone(let all, let before)? = blocks.last { blocks[blocks.count - 1] = .zone(all + [part].compactMap { $0 }, isOr: before || isOr) } else { blocks.append(.zone([part].compactMap { $0 }, isOr: false)) }
        }
        for piece in pieces {
            switch piece {
            case .arrow: break
            case .joint(let other): isOr = other
            case .words(let words):
                guard let (traits, isEverywhere) = Self.traits(words) else { return nil }
                traits.forEach(add)
                if isEverywhere { add(nil) }
                isForAll = words.contains { ["all", "alle", "every"].contains($0) }
            case .maths(let maths):
                if let (trait, hasFormula) = Self.sign(maths, name, letter) {
                    add(trait)
                    (isNamed, self.hasFormula) = (true, self.hasFormula || hasFormula)
                } else if [name, "\(name)(\(letter))", "G_\(name)", "G_{\(name)}"].contains(maths) { isNamed = true } else if maths == letter + "\\in\\mathbb{R}" || maths == "\\mathbb{R}" || maths == letter && isForAll { add(nil) } else if let but = maths.range(of: "^" + letter + #" ?\\neq? ?"#, options: .regularExpression) {
                    // x \neq 0
                    add(letter + "<" + maths[but.upperBound...])
                    add(letter + ">" + maths[but.upperBound...])
                } else if maths.contains(where: { "<>\\".contains($0) }) { add(maths) } else { return nil }
                isOr = false
            }
        }
        guard isNamed || isOnly, blocks.count < 9 else { return nil }
        if case .traits(let all)? = blocks.first, blocks.count == 1 {
            misread = all.first { sign in !sign.isWord && all.contains { $0.isWord && $0.order == sign.order && $0.isPositive != sign.isPositive } }
            if misread != nil { return } else { return nil }
        }
        func pair(_ a: Block, _ b: Block) -> (traits: [Trait], zone: Zone)? {
            guard case (.traits(let traits), .zone(let parts, let isOr)) = (a, b), let zone = Zone(parts, letter, isOr: isOr) else { return nil }
            return (traits, zone)
        }
        // f''(x) > 0 for x > 0 \Rightarrow concave up
        if blocks.count == 3, case .traits(let first) = blocks[0], case .traits(let last) = blocks[2] { blocks = [.traits(first + last), blocks[1]] }
        guard blocks.count % 2 == 0 else { return nil }
        for i in stride(from: 0, to: blocks.count, by: 2) {
            guard let claim = pair(blocks[i], blocks[i + 1]) ?? pair(blocks[i + 1], blocks[i]) else { return nil }
            claims.append(claim)
        }
    }

    private static let glue: Set<String> = [
        "is", "are", "and", "for", "on", "in", "if", "when", "where", "while", "with", "the", "graph", "function", "curve", "of", "f", "g", "h", "y", "it", "so", "then", "thus", "hence", "therefore", "strictly", "monotonically", "monotonic", "monotone", "interval", "intervals", "all", "x", "every", "at", "values", "an", "stelle", "der", "slope", "to",
        "ist", "der", "die", "das", "funktion", "kurve", "für", "auf", "im", "wenn", "falls", "und", "streng", "monoton", "also", "daher", "somit", "damit", "intervall", "alle", "graf", "est", "sur", "pour", "la", "fonction", "strictement",
    ]
    private static let words: [(String, Int, Bool)] = [
        ("increas", 1, true), ("rising", 1, true), ("rises", 1, true), ("steig", 1, true), ("wachsend", 1, true), ("wächst", 1, true), ("croissant", 1, true), ("\\nearrow", 1, true),
        ("decreas", 1, false), ("falling", 1, false), ("falls", 1, false), ("fallend", 1, false), ("fällt", 1, false), ("sinkt", 1, false), ("décroissant", 1, false), ("\\searrow", 1, false),
        ("linksgekr", 2, true), ("linkskr", 2, true), ("rechtsgekr", 2, false), ("rechtskr", 2, false),
    ]

    /// Whether anything about rising and falling is said at all
    static func hasWord(_ latex: String) -> Bool { let text = latex.lowercased(); return words.contains { text.contains($0.0) } }

    /// `true` for "is increasing at", `nil` inside for words such as "the graph is". `nil` if anything else is said.
    static func direction(_ words: [String]) -> (isRising: Bool?, Void)? {
        guard let (traits, isEverywhere) = traits(words), !isEverywhere, traits.count < 2, traits.allSatisfy({ $0.order == 1 }) else { return nil }
        return (traits.first?.isPositive, ())
    }

    /// `nil` if the words say anything else. "Convex" and "concave" alone mean different things in different countries.
    private static func traits(_ words: [String]) -> (traits: [Trait], isEverywhere: Bool)? {
        var traits: [Trait] = [], isEverywhere = false
        for (i, word) in words.enumerated() {
            // "Steigung" is the slope.
            if word.hasPrefix("steigung") { return nil }
            // "falls" is German for "if" as well.
            if word != "falls" || i > 0 && ["f", "g", "h", "graph", "curve", "function", "it", "and"].contains(words[i - 1]), let (_, order, isPositive) = Self.words.first(where: { word.hasPrefix($0.0) }) { traits.append(.init(order: order, isPositive: isPositive, isWord: true)) }
            else if ["up", "upwards", "upward", "down", "downwards", "downward"].contains(word), i > 0, words[i - 1] == "concave" { traits.append(.init(order: 2, isPositive: word.hasPrefix("up"), isWord: true)) }
            else if ["everywhere", "überall", "partout", "always", "immer", "toujours"].contains(word) { isEverywhere = true }
            else if word != "concave", !glue.contains(word) { return nil }
        }
        return (traits, isEverywhere)
    }

    /// `f'(x) > 0`, `y'' = 6x < 0`, `\frac{dy}{dx} > 0`
    private static func sign(_ maths: String, _ name: String, _ letter: String) -> (Trait, hasFormula: Bool)? {
        let f = NSRegularExpression.escapedPattern(for: name)
        let pattern = #"^(?:"# + f + #" ?('{1,2}) ?(?:\( ?"# + letter + #" ?\))?|\\frac ?\{ ?d(\^\{?2\}?)? ?"# + f + #" ?\} ?\{ ?d ?"# + letter + #" ?(?:\^\{?2\}?)? ?\})( ?=[^<>]+)? ?([<>]|\\[lg]eq) ?0$"#
        guard let groups = Piece.matches(pattern, in: maths).first else { return nil }
        return (Trait(order: groups[1]?.count ?? (groups[2] == nil ? 1 : 2), isPositive: [">", "\\geq"].contains(groups[4]), isWord: false, isStrict: groups[4]!.count == 1), groups[3] != nil)
    }

    func judge(_ page: Derivation) -> Finding {
        if let misread {
            let derivative = "$\(name)\(Self.primes(misread.order))\(name == "y" ? "" : "(\(letter))")$"
            return .wrong(Mistake(.derivative, "Where \(derivative) is \(misread.isPositive ? "positive" : "negative"), \(Self.meaning(misread.order, misread.isPositive)).", weight: 6))
        }
        func derivative(_ order: Int) -> Expr { (0..<order).reduce(body) { e, _ in e.differentiated(by: letter) } }
        // The student may go on from an own derivative with a slip.
        let own = page.slopes.entries.last { $0.name == name && $0.value.fault != nil }
        var follows: Int?
        for claim in claims {
            for trait in claim.traits {
                let right = derivative(trait.order)
                if let place = exception(claim.zone, trait, right) {
                    if let own, own.path.count <= trait.order, exception(claim.zone, trait, (own.path.count..<trait.order).reduce(own.value.written) { e, _ in e.differentiated(by: letter) }) == nil { follows = own.value.fault; continue }
                    if isSize, let near = claim.zone.nearest, exception(claim.zone, trait, right, at: [near]) == nil { return .silent }
                    guard own == nil, page.claim?.fault == nil, !page.hasGap, !page.versions.contains(where: { $0.name == name }) else { return .silent }
                    return .wrong(mistake(trait, place, right.number([letter: place])))
                }
                if trait.isStrict, own == nil, let place = Zone.places.first(where: { claim.zone.surrounds($0) && (!isSize || $0 > 0) && isFine($0) && isZero(right, $0) }) { return .wrong(mistake(trait, place, 0)) }
                guard Zone.places.contains(where: { claim.zone.contains($0) && isFine($0) && (trait.isPositive ? 1 : -1) * right.number([letter: $0]) > 1e-9 }) else { return .silent }
            }
        }
        return .correct(follows: follows)
    }

    /// `V = x(20-2x)^{2}` and `s(t)` are about lengths and times: the letter is positive, and what is far away may be out of the question.
    private var isSize: Bool { letter == "t" || !["f", "g", "h", "y", "k", "p", "q", "F", "G"].contains(name) }

    private func isFine(_ x: Double) -> Bool { limits.allSatisfy { $0.map { Zone.holds($0, letter, x) } == true } && body.number([letter: x]).isFinite }

    /// Whether `e` is zero at `x` and not also next to it, as `e^{-x}` seems to be at 1000.
    private func isZero(_ e: Expr, _ x: Double) -> Bool { e.number([letter: x]) == 0 && [x - 0.04, x + 0.04].allSatisfy { e.number([letter: $0]) != 0 } }

    /// A place in the zone where the derivative has the other sign, also a little to the left and to the right.
    private func exception(_ zone: Zone, _ trait: Trait, _ derivative: Expr, at places: [Double] = Zone.places) -> Double? {
        places.first { x in
            (x > 0 || !isSize) && zone.surrounds(x) && [x - 0.04, x, x + 0.04].allSatisfy { isFine($0) && (trait.isPositive ? -1 : 1) * derivative.number([letter: $0]) > 1e-9 }
        }
    }

    private func mistake(_ trait: Trait, _ x: Double, _ value: Double) -> Mistake {
        let place = Difference.text(x), primes = Self.primes(trait.order), call = name == "y" ? "\(name)\(primes)" : "\(name)\(primes)(\(place))", equals = abs(value - (value * 1000).rounded() / 1000) < 1e-12 ? "=" : "\\approx "
        return Mistake(.derivative, "Try $\(letter)=\(place)$: $\(call)\(equals)\(Difference.text(value))$ is \(value == 0 ? "not \(trait.isPositive ? "positive" : "negative")" : value > 0 ? "positive" : "negative")\(trait.isWord ? ", so \(Self.meaning(trait.order, !trait.isPositive)) there" : "").", weight: 6)
    }

    private static func primes(_ order: Int) -> String { "^{" + String(repeating: "\\prime", count: order) + "}" }
    private static func meaning(_ order: Int, _ isPositive: Bool) -> String { order == 1 ? "the graph \(isPositive ? "rises" : "falls")" : "the graph bends \(isPositive ? "upwards" : "downwards")" }
}
