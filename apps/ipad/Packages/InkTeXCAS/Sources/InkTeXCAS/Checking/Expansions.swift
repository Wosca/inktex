import Foundation

/// A line with a sum that goes on for ever, such as `\sin x = x-\frac{x^{3}}{3!}+\cdots` or `\ln(1+x) = x-\frac{x^{2}}{2}+O(x^{3})`.
struct Expansion {
    enum Side {
        case closed(Expr)
        case open(Tail)
    }

    struct Tail {
        /// What stands before the dots.
        var terms: [Expr]
        /// `\frac{x^{n}}{n!}` between two groups of dots
        var general: Expr?
        /// The 3 in `O(x^{3})`
        var order: Int?
        /// `\cdots` or `O(x^{3})`
        var ending = "\\cdots"
        var latex: String
    }

    /// The first one is `nil` if the line starts with `=`.
    var sides: [Side?]

    /// `nil` for a line without such a sum, or with something that cannot be read.
    init?(_ latex: String, context: NameContext, reading: Reading) {
        guard latex.contains("dots") || latex.contains("...") || latex.contains("…") || latex.contains("O") || latex.contains("o("), var tokens = Lexer.tokens(latex), tokens.count < 120 else { return nil }
        while let last = tokens.last, [",", ";", "."].contains(last) { tokens.removeLast() }
        guard tokens.contains("\\ldots") || tokens.contains("O") || tokens.contains("o") else { return nil }
        let parts = Self.split(tokens, at: ["=", "\\approx"])
        guard parts.count > 1, parts.count < 6 else { return nil }
        sides = []
        for (i, part) in parts.enumerated() {
            if i == 0, part.isEmpty { sides.append(nil); continue }
            guard let side = Self.side(part, context, reading) else { return nil }
            sides.append(side)
        }
        guard sides.contains(where: { if case .open? = $0 { return true } else { return false } }) else { return nil }
    }

    /// The tokens between the signs in `marks`, as far as those stand outside of brackets. A `-` stays with what follows.
    private static func split(_ tokens: [String], at marks: Set<String>) -> [[String]] {
        var parts: [[String]] = [[]], depth = 0
        for token in tokens {
            if ExpressionParser.opening.contains(token) { depth += 1 } else if ExpressionParser.closing.contains(token) { depth -= 1 }
            if depth == 0, marks.contains(token) { parts.append(token == "-" ? ["-"] : []) } else { parts[parts.count - 1].append(token) }
        }
        return parts
    }

    /// Where the bracket opens that the last token closes.
    private static func opening(_ tokens: [String]) -> Int? {
        var depth = 0
        for i in tokens.indices.reversed() {
            if ExpressionParser.closing.contains(tokens[i]) { depth += 1 } else if ExpressionParser.opening.contains(tokens[i]) { depth -= 1 }
            if depth == 0 { return i }
        }
        return nil
    }

    private static func side(_ tokens: [String], _ context: NameContext, _ reading: Reading) -> Side? {
        var seen: Reading = []
        func parsed(_ tokens: [String]) -> Expr? { try? ExpressionParser.parse(tokens, context: context, reading: reading, seen: &seen) }
        let groups = split(tokens, at: ["+", "-"]).filter { !$0.isEmpty }
        func isDots(_ group: [String]) -> Bool { group == ["\\ldots"] || group == ["-", "\\ldots"] }
        func isRest(_ group: [String]) -> Bool { group.count > 3 && ["O", "o"].contains(group[0]) && group[1] == "(" && group.last == ")" }
        guard let first = groups.firstIndex(where: { isDots($0) || isRest($0) }) else {
            // \frac{1}{x}(x-\frac{x^{3}}{3!}+\cdots)
            if groups.count == 1, tokens.contains("\\ldots"), tokens.last == ")", let open = opening(tokens), case .open(var tail)? = side(Array(tokens[(open + 1)..<(tokens.count - 1)]), context, reading), tail.order == nil {
                let front = Array(tokens[..<open])
                guard let factor = front.isEmpty ? .one : front == ["-"] ? .minusOne : parsed(front) else { return nil }
                tail.terms = tail.terms.map { factor * $0 }
                tail.general = tail.general.map { factor * $0 }
                tail.latex = Lexer.latex(tokens)
                return .open(tail)
            }
            return parsed(tokens).map { .closed($0) }
        }
        guard first > 0, case let terms = groups[..<first].compactMap(parsed), terms.count == first else { return nil }
        var tail = Tail(terms: terms, latex: Lexer.latex(tokens))
        if isRest(groups[first]) {
            guard first == groups.count - 1, let inside = parsed(Array(groups[first][2..<(groups[first].count - 1)])) else { return nil }
            // o(x^{2}) starts behind x^{2}.
            switch inside {
            case .variable: tail.order = 1
            case .power(_, let n): tail.order = n.int
            default: return nil
            }
            if tail.order != nil, groups[first][0] == "o" { tail.order! += 1 }
            tail.ending = Lexer.latex(groups[first])
            return tail.order == nil ? nil : .open(tail)
        }
        if groups.count > first + 1 {
            guard groups.count == first + 3, isDots(groups[first + 2]), let general = parsed(groups[first + 1]) else { return nil }
            tail.general = general
        }
        return .open(tail)
    }
}

/// Functions as power series.
extension Judge {
    enum Agreement {
        case right, unknown
        case wrong(Mistake, correction: String?)
    }

    /// Judges a line with dots; `nil` if there is nothing to say about it.
    mutating func judge(_ line: Expansion) -> Finding? {
        // (I-zA)^{-1} = I+zA+\cdots is about matrices.
        func hasUnit(_ e: Expr) -> Bool { e.variables.contains { ["E", "I"].contains($0) } && e.variables.filter(MatrixLetters.isName).count > 1 }
        func isKnown(_ e: Expr) -> Bool { e.name == nil && !e.hasOpenPart && !e.hasMatrix && !e.hasMatrixLetters && !hasUnit(e) }
        var closed: [Expr] = []
        // 1+\frac{1}{2}+\frac{1}{4}+\cdots = \frac{a}{1-r} is about numbers.
        let hasLetters = line.sides.contains { if case .open(let tail)? = $0 { return tail.terms.contains { !$0.variables.isEmpty } } else { return false } }
        let values = hasLetters ? [:] : state.scope.values.filter(\.value.variables.isEmpty)
        for case .closed(let e)? in line.sides { closed.append(state.scope.resolve(e).replacing(values)) }
        let known = closed.filter(isKnown), above = line.sides[0] == nil ? state.expression?.written : nil
        var result: Finding?
        func add(_ finding: Finding?) { if let finding { result = result.map { .worse($0, finding) } ?? finding } }
        guard let whole = above.flatMap({ isKnown($0) ? $0 : nil }) ?? known.first else { return nil }
        for (i, side) in line.sides.enumerated() {
            guard case .open(let tail)? = side else { continue }
            // 1+x+\frac{x^{2}}{2}+\cdots = \frac{1}{1-x} asks for the function of a series.
            let isGiven = above == nil && i == 0
            switch fit(whole, tail, isGiven: isGiven) {
            case .right: add(.correct())
            case .wrong(let mistake, let correction): add(.wrong(mistake, correction: correction))
            case .unknown: add(.silent)
            }
        }
        if case .silent? = result { return nil }
        for other in known where other != whole {
            let verdict = measure(whole, other)
            add(finding(verdict, whole, other, isCertain: true))
        }
        state.expression = Strand(written: whole, line: self.line)
        return result
    }

    /// - Parameter isGiven: Whether the series stands first, so that the function has to fit.
    private func fit(_ f: Expr, _ tail: Expansion.Tail, isGiven: Bool) -> Agreement {
        guard !f.variables.isEmpty else { return numbers(f, tail) }
        guard tail.terms.contains(where: { !$0.variables.isEmpty }) else { return .unknown }
        guard let x = expansionLetter(f) else { return .unknown }
        // Letters in the terms that are not in the function are values that nobody knows.
        guard tail.terms.allSatisfy({ $0.variables.isSubset(of: f.variables) }) else { return .unknown }
        let result = fit(f, tail.terms, x, upTo: tail.order.map { $0 - 1 }, ending: tail.ending, isGiven: isGiven)
        guard case .right = result, let general = tail.general else { return result }
        return self.general(f, general, x) ? result : .unknown
    }

    private func isPolynomial(_ e: Expr, _ x: String) -> Bool {
        guard let f = algebra.form(e) else { return false }
        return !f.bottom.atoms.union(f.top.atoms).contains { algebra.atoms[$0] != .variable(x) && algebra.atoms[$0].depends(on: x) } && !f.bottom.atoms.contains { algebra.atoms[$0].depends(on: x) }
    }

    func expansionLetter(_ f: Expr) -> String? {
        let names = f.variables
        return names.count == 1 ? names.first : ["x", "z", "t", "h", "q", "r", "u", "\\theta"].first(where: names.contains)
    }

    /// Whether `\frac{x^{n}}{n!}` is a term of the series for every n.
    private func general(_ f: Expr, _ term: Expr, _ x: String) -> Bool {
        let names = term.variables.subtracting(f.variables)
        guard names.count == 1, let n = names.first, let right = f.powerSeries(in: x, count: 16, sample(f, x)) else { return false }
        return (1...5).allSatisfy { i in
            guard let own = term.replacing(n, with: Expr(i)).powerSeries(in: x, count: 16, sample(f, x)), let k = own.c.firstIndex(where: { $0.size > 1e-14 }) else { return true }
            return CoefficientDiagnosis.isSame(own.c[k], right.c[k])
        }
    }

    private func sample(_ f: Expr, _ x: String) -> [String: Complex] {
        Dictionary(uniqueKeysWithValues: f.variables.filter { $0 != x }.sorted().enumerated().map { ($1, Complex(1.37 + 0.41 * Double($0))) })
    }

    // MARK: Coefficients

    /// Compares written terms with the power series of `f`, up to the last power that was written, or up to `order`.
    func fit(_ f: Expr, _ terms: [Expr], _ x: String, upTo order: Int? = nil, ending: String? = nil, isGiven: Bool = false) -> Agreement {
        let a = center(terms, x), values = sample(f, x)
        guard terms.allSatisfy({ !$0.usesCalculus && !$0.hasOpenPart }) else { return .unknown }
        let point = Complex(a.number()), count = 18
        var own = PowerSeries(constant: Complex(0), count: count)
        for term in terms {
            guard let next = term.powerSeries(in: x, around: point, count: count, values) ?? tidy(term).powerSeries(in: x, around: point, count: count, values) else { return .unknown }
            own = own + next
        }
        guard let highest = own.c.lastIndex(where: { $0.size > 1e-14 }), highest < 15, order ?? 0 < 15, let right = f.powerSeries(in: x, around: point, count: count, values)?.c, right.count > max(highest, order ?? 0) else { return .unknown }
        let check = CoefficientDiagnosis(f: f, x: x, center: a, right: right), last = order ?? highest
        guard let k = check.gap(own.c, upTo: last) else { return .right }
        if isGiven, values.isEmpty, let known = KnownSeries(Array(own.c[...highest]), a.isZero ? .variable(x) : (.variable(x) - a).neat) { return .wrong(known.mistake(f, right), correction: known.function.latex) }
        let hasFactorials = terms.contains { $0.contains { if case .function(.factorial, _) = $0 { return true } else { return false } } }
        return .wrong(check.mistake(own.c[k], k), correction: values.isEmpty ? check.corrected(upTo: last, likeFactorials: hasFactorials, ending: ending) : nil)
    }

    /// The a in `(x-a)^{2}`, if the terms are written that way.
    private func center(_ terms: [Expr], _ x: String) -> Expr {
        var found: Expr?
        func look(_ e: Expr) {
            for factor in e.unsigned.1.factors {
                switch factor {
                case .quotient(let p, _): look(p)
                case .power(let base, _): look(base)
                case .sum(let all) where all.count == 2 && all.contains(.variable(x)):
                    let a = tidy(.variable(x) - factor)
                    if a.variables.isEmpty, found == nil { found = a }
                default: break
                }
            }
        }
        terms.forEach(look)
        return found ?? .zero
    }

    // MARK: Numbers

    /// `\sum_{n=0}^{\infty}\frac{1}{2^{n}} = 1+\frac{1}{2}+\frac{1}{4}+\cdots = 2`
    private func numbers(_ whole: Expr, _ tail: Expansion.Tail) -> Agreement {
        guard tail.terms.allSatisfy({ $0.variables.isEmpty }) else { return .unknown }
        if case .series(let a, let k, let from, .constant(.infinity), false) = whole, let start = from.int {
            for (i, term) in tail.terms.enumerated() {
                let right = a.replacing(k, with: Expr(start + i))
                switch Compare.values(right, term) {
                case .equal, .equalAfterRounding: continue
                case .different where i > 0 || tail.terms.count > 2:
                    let rest = (0..<tail.terms.count).map { tidy(a.replacing(k, with: Expr(start + $0))) }
                    return .wrong(Mistake(.series, "For $\(k)=\(start + i)$ the term is \(tidy(right).inline), not \(term.inline).", weight: 5), correction: rest.count < 9 ? Expr.total(rest).latex + "+\\cdots" : nil)
                default: return .unknown
                }
            }
            return .right
        }
        // 1+\frac{1}{2}+\frac{1}{4}+\cdots = 2
        let values = tail.terms.compactMap { algebra.form($0)?.constant }
        guard values.count == tail.terms.count, values.count > 2, let ratio = values[1].divided(by: values[0]), !ratio.isZero, zip(values, values.dropFirst()).allSatisfy({ $0 * ratio == $1 }) else { return .unknown }
        let first = Expr(values[0]), below = Rational(1) - ratio
        guard ratio.magnitude < .one, let sum = values[0].divided(by: below) else {
            if ratio.magnitude == .one || whole.isInfinite { return .unknown }
            return .wrong(Mistake(.series, "Every term is \(Expr(ratio).inline) times the one before. So the terms do not get small, and the sum has no value.", weight: 6), correction: nil)
        }
        switch Compare.values(whole, Expr(sum)) {
        case .equal, .equalAfterRounding: return .right
        case .different: return .wrong(Mistake(.series, "This is a geometric series: the first term is \(first.inline), and every term is \(Expr(ratio).inline) times the one before. Its sum is $\\frac{a}{1-r}$.", weight: 5), correction: tail.latex + "=" + Expr(sum).latex)
        default: return .unknown
        }
    }

    // MARK: Taylor polynomials

    /// `T_{2}(x) = 1+2x+2x^{2}` for a known f
    mutating func taylor(_ claim: Claim) -> Finding? {
        guard let chain = claim.chain, chain.sides.count == 2, chain.relations[0].claimsEquality, let left = chain.left?.expr, let right = chain.right?.expr else { return nil }
        let name: String
        switch left {
        case .variable(let own): name = own
        case .apply(let own, 0, let arguments) where arguments.count == 1 && arguments[0].name != nil: name = own
        default: return nil
        }
        guard ["T", "P", "p"].contains(name.prefix(1)), name.dropFirst().hasPrefix("_{"), name.hasSuffix("}"), let n = Int(name.dropFirst(3).dropLast()), n < 12 else { return nil }
        let known = state.scope.functions.filter { $0.value.parameters.count == 1 && !$0.key.contains("_") }
        guard let f = known["f"] ?? (known.count == 1 ? known.first?.value : nil), case let x = f.parameter, right.variables == [x], !right.hasOpenPart, !right.usesCalculus else { return nil }
        let body = state.scope.resolve(f.body)
        guard body.variables == [x], !isPolynomial(body, x) else { return nil }
        defer { define(claim) }
        switch fit(body, right.terms, x, upTo: n) {
        case .right: return .correct()
        // P_{2} may be another polynomial.
        case .wrong(let mistake, let correction) where name.hasPrefix("T") || mistake.weight > 5: return .wrong(mistake, correction: correction.map { left.latex + "=" + $0 })
        default: return nil
        }
    }

    /// `\sin x \approx x-\frac{x^{3}}{6}`
    func approximated(_ f: Expr, _ right: Expr) -> Finding? {
        guard let x = expansionLetter(f), right.depends(on: x), right.variables.isSubset(of: f.variables), !f.usesCalculus, !f.hasOpenPart, algebra.form(right)?.bottom.isOne == true, !isPolynomial(f, x) else { return nil }
        switch fit(f, right.terms, x) {
        case .right: return .correct()
        case .wrong(let mistake, let correction) where mistake.weight > 5: return .wrong(mistake, correction: correction)
        default: return nil
        }
    }
}
