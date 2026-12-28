import Foundation

/// The sets that a page gives names to: `A = \{1, 2, 3\}`, and how many elements it says they have.
struct SetPage: Equatable {
    fileprivate(set) var values: [String: SetValue] = [:]
    fileprivate var counts: [String: Int] = [:]
    /// `A\cup B` for a line below that starts with `=`
    fileprivate var open: SetTerm?

    var isEmpty: Bool { values.isEmpty && counts.isEmpty && open == nil }

    /// Below a line about something else, `=` does not go on with a set.
    mutating func close() { open = nil }
}

/// A set that is known: a list of elements, or parts of the number line.
enum SetValue: Equatable {
    case list([Element])
    case line([Piece])

    struct Element: Equatable {
        /// The same for `0.5` and `\frac{1}{2}`
        var key: String
        var latex: String
        var number: Double?
        static func == (a: Element, b: Element) -> Bool { a.key == b.key }
    }

    struct Piece: Equatable {
        var from: Double, to: Double, hasFrom: Bool, hasTo: Bool

        func contains(_ x: Double) -> Bool { x > from && x < to || hasFrom && x == from || hasTo && x == to }
    }
}

indirect enum SetTerm: Equatable {
    case name(String), value(SetValue, latex: String), empty, all
    case union(SetTerm, SetTerm), intersection(SetTerm, SetTerm), without(SetTerm, SetTerm), either(SetTerm, SetTerm), complement(SetTerm)
}

/// `A\cup B = \{1, 2, 3\}`, `\overline{A\cup B} = \overline{A}\cap\overline{B}`, `|A\cup B| = |A|+|B|-|A\cap B|`
struct SetAlgebra {
    private(set) var page: SetPage

    init(_ page: SetPage) { self.page = page }

    /// Whether it is worth a closer look.
    static func isAbout(_ latex: String, _ page: SetPage) -> Bool {
        if ["\\cup", "\\cap", "\\setminus", "\\triangle", "∪", "∩"].contains(where: latex.contains) { return true }
        guard latex.contains("\\{") || !page.isEmpty || latex.contains("P(") || latex.contains("P\\left(") || latex.hasPrefix("|") || latex.hasPrefix("n(") || latex.hasPrefix("\\#") else { return false }
        return latex.contains("=") || latex.contains("\\in") || latex.contains("\\notin") || latex.contains("\\subset")
    }

    /// `nil` if there is nothing to say. Names and numbers of elements are remembered all the same.
    mutating func judge(_ latex: String) -> Finding? {
        guard latex.utf8.count < 400, let tokens = Self.tokens(latex) else { return nil }
        // A = \{1, 2, 3\}, B = \{2, 3, 4\}
        if case let parts = Self.split(tokens, at: [",", ";"]).0, parts.count > 1, parts.allSatisfy({ $0.count > 2 && ($0.contains("=") || $0.contains("\\subset") || $0.contains("\\subseteq")) }) { return statements(parts) }
        return statement(tokens)
    }

    /// Several statements side by side. The worst one counts.
    private mutating func statements(_ parts: [[String]]) -> Finding? {
        var all: [Finding?] = []
        for part in parts { all.append(statement(part)) }
        let found = all.compactMap { $0 }
        return found.contains { $0.rank > 1 } || found.count == parts.count ? found.max { $0.rank < $1.rank } : nil
    }

    private mutating func statement(_ tokens: [String]) -> Finding? {
        let above = page.open
        page.open = nil
        let (sides, signs) = Self.split(tokens, at: ["=", "\\neq", "\\subset", "\\subseteq", "\\supset", "\\supseteq", "\\in", "\\notin"])
        guard sides.count < 8, sides.dropFirst().allSatisfy({ !$0.isEmpty }) else { return nil }
        if signs.contains("\\in") || signs.contains("\\notin") { return signs.count == 1 ? member(sides[0], sides[1], isNot: signs[0] == "\\notin") : nil }
        // |A| = 3
        if tokens.contains("P") { return probabilities(sides, signs) }
        if sides.contains(where: { Self.split($0, at: ["|"]).1.count > 1 }) || tokens.contains("\\#") || tokens.contains("n") { return numbers(sides, signs) }
        var terms = sides.enumerated().map { i, side in side.isEmpty && i == 0 ? above : term(side) }
        guard sides.count > 1 else {
            if let e = terms[0], e.isCompound { page.open = e }
            return nil
        }
        // A = \{1, 2, 3\}, C = A\cup B
        let isWhole = sides[0] == ["U"] || sides[0] == ["\\Omega"]
        if let name = sides[0].first, isWhole || { if case .name? = terms[0] { return true } else { return false } }(), signs[0] == "=" {
            guard let second = terms[1] else {
                page.values[name] = nil
                return nil
            }
            if second.isCompound || second.literal != nil {
                page.values[name] = value(second)
                terms.removeFirst()
                if terms.count == 1 {
                    if second.isCompound { page.open = second }
                    return nil
                }
                return chain(terms, Array(signs.dropFirst()))
            }
        }
        page.open = terms.last ?? nil
        guard terms.contains(where: { $0?.isCompound == true }) || terms.allSatisfy({ $0 != nil }) && !page.isEmpty else { return nil }
        return chain(terms, signs)
    }

    /// Whether another reading of the ink would be right.
    func settles(_ latex: String) -> Bool {
        var copy = self
        return copy.judge(latex)?.rank == 1
    }

    // MARK: Comparing

    private func chain(_ terms: [SetTerm?], _ signs: [String]) -> Finding? {
        var isRight = false
        for (i, sign) in signs.enumerated() {
            guard let a = terms[i], let b = terms[i + 1] else { continue }
            switch compare(a, b, sign) {
            case .wrong(let mistake, let correction, _)?: return .wrong(mistake, correction: correction)
            case .correct?: isRight = true
            default: break
            }
        }
        return isRight ? .correct() : nil
    }

    private func compare(_ a: SetTerm, _ b: SetTerm, _ sign: String) -> Finding? {
        if let p = value(a), let q = value(b) {
            switch sign {
            case "=": return p.isSame(as: q) ? .correct() : slip(a, b, p, q)
            case "\\neq": return p.isSame(as: q) ? .wrong(Mistake(.sets, "Both sides have the same elements, so they are equal.", weight: 6)) : .correct()
            default:
                let isTurned = sign.hasPrefix("\\sup"), (small, large) = isTurned ? (q, p) : (p, q)
                guard case let rest = small.combined(with: large, { $0 && !$1 }), !rest.isEmpty else { return sign.hasSuffix("eq") || !p.isSame(as: q) ? .correct() : nil }
                return .wrong(Mistake(.sets, "Every element of $\((isTurned ? b : a).latex)$ would have to be in $\((isTurned ? a : b).latex)$, but \(rest.sample) is not.", weight: 6))
            }
        }
        // Rules for any sets
        guard let (left, right) = truth(a, b) else { return nil }
        if sign == "=" {
            if left == right { return a.isCompound || b.isCompound ? .correct() : nil }
            for (term, other) in [(a, b), (b, a)] {
                for (wrong, rule, right) in term.slips where truth(wrong, other).map({ $0.0 == $0.1 }) == true {
                    return .wrong(Mistake(.sets, rule, weight: 7), correction: term == a ? "\(a.latex)=\(right.latex)" : "\(right.latex)=\(b.latex)")
                }
            }
            return nil
        }
        let isTurned = sign.hasPrefix("\\sup")
        return sign != "\\neq" && zip(left, right).allSatisfy({ isTurned ? !$1 || $0 : !$0 || $1 }) ? .correct() : nil
    }

    /// What was mixed up, if both sides are known.
    private func slip(_ a: SetTerm, _ b: SetTerm, _ right: SetValue, _ written: SetValue) -> Finding? {
        guard a.isCompound || b.isCompound else { return nil }
        // \{1,2,3\} = A\cup B
        if !a.isCompound { return slip(b, a, written, right) }
        let correction = "\(a.latex)=\(right.latex)"
        func wrong(_ hint: String, _ weight: Int = 7) -> Finding { .wrong(Mistake(.sets, hint, weight: weight), correction: right.latex == "" ? nil : correction) }
        if let (p, q, sign) = a.parts, let u = value(p), let v = value(q) {
            let union = u.combined(with: v) { $0 || $1 }, common = u.combined(with: v) { $0 && $1 }
            switch sign {
            case "\\cap":
                if written.isSame(as: union) { return wrong("This is the union. The intersection $\(a.latex)$ only has what is in both sets.") }
                if common.isEmpty { return wrong("The two sets have nothing in common, so the intersection is $\\emptyset$.") }
            case "\\cup":
                if written.isSame(as: common) { return wrong("This is the intersection. The union $\(a.latex)$ has everything that is in at least one of the sets.") }
                if written.isSame(as: u.combined(with: v) { $0 != $1 }) { return wrong("What is in both sets belongs to the union, too: \(common.sample) is missing.") }
            case "\\setminus":
                if written.isSame(as: v.combined(with: u) { $0 && !$1 }) { return wrong("The other way round: $\(a.latex)$ keeps what is in $\(p.latex)$ and not in $\(q.latex)$.") }
                if written.isSame(as: common) { return wrong("This is what both sets have in common. $\(a.latex)$ takes exactly that away from $\(p.latex)$.") }
                if written.isSame(as: u) { return wrong("Take away what is also in $\(q.latex)$: \(common.sample).") }
            default: break
            }
            let ends = "\(sign == "\\cap" ? "It has to be in both sets" : sign == "\\cup" ? "One of the two sets is enough" : "It has to be in $\(p.latex)$ and not in $\(q.latex)$")."
            let missing = right.combined(with: written) { $0 && !$1 }, extra = written.combined(with: right) { $0 && !$1 }
            // (1,4]\cup(4,6) = (1,4)\cup(4,6)
            if case .line(let gaps) = missing, !gaps.isEmpty, extra.isEmpty, gaps.allSatisfy({ $0.from == $0.to }) { return wrong("Look at the end \(missing.sample): it belongs to the set. " + ends) }
            if case .line(let gaps) = extra, !gaps.isEmpty, missing.isEmpty, gaps.allSatisfy({ $0.from == $0.to }) { return wrong("Look at the end \(extra.sample): it does not belong to the set. " + ends) }
            if case .line = right { return wrong("Try \((missing.isEmpty ? extra : missing).sample): it \(missing.isEmpty ? "does not belong" : "belongs") to $\(a.latex)$. " + ends) }
            if extra.isEmpty { return wrong("\(missing.sample) is missing. " + ends) }
            return wrong("\(extra.sample) does not belong here. " + ends)
        }
        let missing = right.combined(with: written) { $0 && !$1 }, extra = written.combined(with: right) { $0 && !$1 }
        return wrong(missing.isEmpty ? "\(extra.sample) does not belong to $\(a.latex)$." : "\(missing.sample) belongs to $\(a.latex)$.", 5)
    }

    /// Which combinations of being in `A`, in `B` and so on belong to either side.
    private func truth(_ a: SetTerm, _ b: SetTerm) -> ([Bool], [Bool])? {
        let names = Array(Set(a.names + b.names)).sorted()
        guard !names.isEmpty, names.count < 6, !a.hasValues, !b.hasValues else { return nil }
        func table(_ e: SetTerm) -> [Bool] { (0..<(1 << names.count)).map { row in e.holds { name in row >> names.firstIndex(of: name)! & 1 == 1 } } }
        return (table(a), table(b))
    }

    /// The elements, if everything in it is known.
    private func value(_ e: SetTerm) -> SetValue? {
        switch e {
        case .name(let name): return page.values[name]
        case .value(let value, _): return value
        case .empty: return .list([])
        case .all: return page.values["U"] ?? page.values["\\Omega"]
        case .union(let a, let b): return combined(a, b) { $0 || $1 }
        case .intersection(let a, let b): return combined(a, b) { $0 && $1 }
        case .without(let a, let b): return combined(a, b) { $0 && !$1 }
        case .either(let a, let b): return combined(a, b) { $0 != $1 }
        case .complement(let a):
            guard let a = value(a) else { return nil }
            if let whole = page.values["U"] ?? page.values["\\Omega"] { return whole.combined(with: a) { $0 && !$1 } }
            guard case .line = a else { return nil }
            return SetValue.reals.combined(with: a) { $0 && !$1 }
        }
    }

    private func combined(_ a: SetTerm, _ b: SetTerm, _ rule: (Bool, Bool) -> Bool) -> SetValue? {
        guard let p = value(a), let q = value(b) else { return nil }
        return p.combined(with: q, rule)
    }

    /// `3 \in A\cap B`
    private func member(_ element: [String], _ set: [String], isNot: Bool) -> Finding? {
        guard let e = Self.element(element), let term = term(set), let value = value(term), e.number != nil || e.key.count == 1 && value.has(e), !(element.count == 1 && e.number == nil && !value.has(e)) else { return nil }
        guard value.has(e) == isNot else { return .correct() }
        return .wrong(Mistake(.sets, "$\(e.latex)$ is \(isNot ? "" : "not ")an element of $\(term.latex)$.", weight: 6))
    }

    // MARK: How many

    private mutating func numbers(_ sides: [[String]], _ signs: [String]) -> Finding? {
        guard signs.allSatisfy({ $0 == "=" }), sides.count > 1 else { return nil }
        let sums = sides.map(sum), values = sums.map { $0.flatMap(total) }
        guard sums.contains(where: { $0?.contains { $0.set != nil } == true }) else { return nil }
        defer {
            if let first = sums[0], first.count == 1, let set = first[0].set, first[0].count == 1, let n = values.last ?? nil, page.counts.count < 20 { page.counts[set.latex] = n }
        }
        // |A| = 8+5 = 13 is also what a determinant looks like.
        guard sums.contains(where: { $0?.contains { $0.set.map { $0.isCompound || count($0) != nil } ?? false } == true }) else { return nil }
        var isRight = false
        for i in signs.indices {
            guard let a = sums[i], let b = sums[i + 1] else { continue }
            if let p = values[i], let q = values[i + 1] {
                if p == q {
                    isRight = true
                    continue
                }
                if let twice = countedTwice(a, b, q - p) { return twice }
                guard a.count == 1, let set = a[0].set, a[0].count == 1 else { return .wrong(Mistake(.arithmetic, "This does not add up: the value before is $\(p)$, and here it is $\(q)$.", weight: 5)) }
                return .wrong(Mistake(.sets, "Count again: $\(set.latex)$ has \(p == 1 ? "one element" : "$\(p)$ elements").", weight: 6), correction: "\(Self.latex(a))=\(p)")
            }
            if let p = areas(a, b), p.0 == p.1 { isRight = true } else if let twice = countedTwice(a, b, nil) { return twice }
        }
        return isRight ? .correct() : nil
    }

    /// `P(A\cup B) = P(A)+P(B)-P(A\cap B)`, `P(\overline{A}) = 1-P(A)`: rules for any events. Without the last part it may be about events that exclude each other.
    private func probabilities(_ sides: [[String]], _ signs: [String]) -> Finding? {
        guard signs == ["="], !sides.joined().contains("n") else { return nil }
        let sums = sides.map { side in sum(side.map { $0 == "P" ? "n" : $0 })?.map { $0.set == nil ? Part(count: $0.count, set: .all) : $0 } }
        guard let a = sums[0], let b = sums[1], let (p, q) = areas(a, b, hasRest: true), p == q else { return nil }
        return .correct()
    }

    private struct Part {
        var count: Int
        var set: SetTerm?
    }

    private static func latex(_ all: [Part]) -> String {
        all.enumerated().map { i, part in (part.count < 0 ? "-" : i > 0 ? "+" : "") + (part.set.map { (abs(part.count) == 1 ? "" : "\(abs(part.count))") + "|\($0.latex)|" } ?? "\(abs(part.count))") }.joined()
    }

    /// `|A\cup B| = |A|+|B|`
    private func countedTwice(_ a: [Part], _ b: [Part], _ gap: Int?) -> Finding? {
        guard a.count == 1, a[0].count == 1, case .union(let p, let q)? = a[0].set else { return nil }
        let common = SetTerm.intersection(p, q), written = b.compactMap(\.set)
        let isPlain = b.count <= 2 && b.allSatisfy { $0.count > 0 }
        guard isPlain, written == [p, q] || written == [q, p] || written.isEmpty && gap != nil && count(common) == gap && gap != 0 else { return nil }
        if let common = count(common), common == 0 { return nil }
        return .wrong(Mistake(.sets, "What is in both sets is counted twice: subtract $|\(common.latex)|$ once.", weight: 7), correction: "|\(a[0].set!.latex)|=|\(p.latex)|+|\(q.latex)|-|\(common.latex)|")
    }

    private func total(_ all: [Part]) -> Int? {
        var sum = 0
        for part in all {
            guard let n = part.set.map({ count($0) }) ?? 1 else { return nil }
            sum += part.count * n
            guard abs(sum) <= .small else { return nil }
        }
        return sum
    }

    private func count(_ set: SetTerm) -> Int? {
        if case .list(let all)? = value(set) { return all.count }
        if let known = page.counts[set.latex] { return known }
        func known(_ e: SetTerm) -> Int? { if case .list(let all)? = value(e) { return all.count } else { return page.counts[e.latex] } }
        switch set {
        case .union(let a, let b):
            guard let p = known(a), let q = known(b), let r = known(.intersection(a, b)) ?? known(.intersection(b, a)) else { return nil }
            return p + q - r
        case .intersection(let a, let b):
            guard let p = known(a), let q = known(b), let r = known(.union(a, b)) ?? known(.union(b, a)) else { return nil }
            return p + q - r
        case .without(let a, let b):
            guard let p = known(a), let r = known(.intersection(a, b)) ?? known(.intersection(b, a)) else { return nil }
            return p - r
        default: return nil
        }
    }

    /// Both sides by the parts of a picture with overlapping circles, for sets that nothing is known about.
    private func areas(_ a: [Part], _ b: [Part], hasRest: Bool = false) -> ([Int], [Int])? {
        let names = Array(Set((a + b).flatMap { $0.set?.names ?? [] })).sorted()
        guard !names.isEmpty, names.count < 5, !(a + b).contains(where: { $0.set.map(\.hasValues) ?? true }) else { return nil }
        func table(_ all: [Part]) -> [Int] { ((hasRest ? 0 : 1)..<(1 << names.count)).map { row in all.reduce(0) { sum, part in sum + (part.set!.holds { row >> names.firstIndex(of: $0)! & 1 == 1 } ? part.count : 0) } } }
        return (table(a), table(b))
    }

    /// `|A|+|B|-5`, `n(A)`
    private func sum(_ tokens: [String]) -> [Part]? {
        var parts: [Part] = [], i = 0, sign = 1
        guard !tokens.isEmpty else { return nil }
        while i < tokens.count {
            if tokens[i] == "+" || tokens[i] == "-" {
                sign = tokens[i] == "-" ? -1 : 1
                i += 1
                continue
            }
            var factor = 1
            if let n = Int(small: tokens[i]) {
                i += 1
                guard i < tokens.count, tokens[i] != "+", tokens[i] != "-" else {
                    parts.append(Part(count: sign * n))
                    sign = 1
                    continue
                }
                if tokens[i] == "\\cdot" { i += 1 }
                factor = n
            }
            guard i < tokens.count else { return nil }
            let end: Int?, start: Int
            if tokens[i] == "|" { (start, end) = (i + 1, tokens[(i + 1)...].firstIndex(of: "|")) }
            else if tokens[i] == "n", i + 1 < tokens.count, tokens[i + 1] == "(" { (start, end) = (i + 2, Self.close(tokens, i + 1)) }
            else if tokens[i] == "\\#", i + 1 < tokens.count { (start, end) = (i + 1, i + 2) }
            else { return nil }
            guard let end, end > start, let set = term(Array(tokens[start..<end])), set.isCompound || page.values.keys.contains(where: set.names.contains) || set.literal != nil || tokens[i] == "n" || (sidesHaveSets(tokens)) else { return nil }
            parts.append(Part(count: sign * factor, set: set))
            sign = 1
            i = tokens[i] == "\\#" ? end : end + 1
        }
        return parts.isEmpty ? nil : parts
    }

    /// `|A|` is a number of elements if the letters are capitals and nothing else.
    private func sidesHaveSets(_ tokens: [String]) -> Bool {
        tokens.allSatisfy { ["|", "+", "-", "\\cup", "\\cap", "\\setminus", "(", ")"].contains($0) || Int($0) != nil || $0.count == 1 && $0.first!.isUppercase }
    }

    // MARK: Reading

    /// Commands, letters and numbers. `nil` for anything that has no place next to sets.
    private static func tokens(_ latex: String) -> [String]? {
        let other = ["∪": "\\cup", "∩": "\\cap", "∅": "\\emptyset", "∖": "\\setminus", "⊂": "\\subset", "⊆": "\\subseteq", "∈": "\\in"]
        let same = ["\\varnothing": "\\emptyset", "\\backslash": "\\setminus", "\\smallsetminus": "\\setminus", "\\lvert": "|", "\\rvert": "|", "\\vert": "|", "\\mid": "|", "\\lbrace": "\\{", "\\rbrace": "\\}", "\\bigcup": "\\cup", "\\bigcap": "\\cap", "\\ne": "\\neq", "\\bar": "\\overline", "\\bigtriangleup": "\\triangle", "\\complement": "c", "\\prime": "'", "\\infin": "\\infty", "\\times": "\\cdot"]
        let nothing: Set<String> = ["\\left", "\\right", "\\,", "\\;", "\\ ", "\\!", "\\:", "\\quad", "\\qquad", "\\displaystyle", "\\big", "\\Big", "\\bigl", "\\bigr"]
        var result: [String] = [], text = Substring(latex)
        while let c = text.first {
            var token: String
            if c == "\\" {
                let name = text.dropFirst().prefix { $0.isLetter && $0.isASCII }
                token = "\\" + String(name.isEmpty ? text.dropFirst().prefix(1) : name)
                text = text.dropFirst(token.count)
                if nothing.contains(token) { continue }
                token = same[token] ?? token
            } else if c.isNumber, c.isASCII {
                token = String(text.prefix { $0.isNumber && $0.isASCII || $0 == "." })
                while token.hasSuffix(".") { token.removeLast() }
                text = text.dropFirst(token.count)
            } else {
                text = text.dropFirst()
                if c == " " || c == "$" || c == "&" { continue }
                token = other[String(c)] ?? String(c)
            }
            if ["\\Rightarrow", "\\Leftrightarrow", "\\to", "\\text", "\\begin", "\\int", "\\iff", "\\implies", "<", ">", "\\leq", "\\geq", "\\le", "\\ge", "\\approx", "\\land", "\\lor"].contains(token), !latex.contains("\\{") { return nil }
            result.append(token)
        }
        return result.isEmpty ? nil : result
    }

    private static func close(_ tokens: [String], _ start: Int) -> Int? {
        var depth = 0
        for i in start..<tokens.count {
            if ["(", "[", "\\{", "{"].contains(tokens[i]) { depth += 1 }
            if [")", "]", "\\}", "}"].contains(tokens[i]) { depth -= 1 }
            if depth == 0 { return i }
        }
        return nil
    }

    private static func split(_ tokens: [String], at signs: Set<String>) -> ([[String]], [String]) {
        var parts: [[String]] = [[]], found: [String] = [], depth = 0
        for token in tokens {
            if ["(", "[", "\\{", "{"].contains(token) { depth += 1 }
            if [")", "]", "\\}", "}"].contains(token) { depth -= 1 }
            if depth == 0, signs.contains(token) {
                parts.append([])
                found.append(token)
            } else { parts[parts.count - 1].append(token) }
        }
        return (parts, found)
    }

    private func term(_ tokens: [String]) -> SetTerm? {
        guard let first = tokens.first else { return nil }
        let (parts, signs) = Self.split(tokens, at: ["\\cup", "\\cap", "\\setminus", "\\triangle", "-"])
        if parts.count > 1 {
            // A\cup B\cap C needs brackets.
            guard Set(signs).count == 1, signs.count == 1 || signs[0] != "\\setminus" && signs[0] != "-", !parts.contains(where: \.isEmpty) else { return nil }
            let all = parts.compactMap(term)
            guard all.count == parts.count, signs[0] != "-" || all.allSatisfy({ value($0) != nil }) else { return nil }
            return all.dropFirst().reduce(all[0]) { a, b in
                switch signs[0] {
                case "\\cup": return .union(a, b)
                case "\\cap": return .intersection(a, b)
                case "\\triangle": return .either(a, b)
                default: return .without(a, b)
                }
            }
        }
        // A^{c}, A', \overline{A}
        if tokens.count > 1 {
            for mark in [["'"], ["^", "c"], ["^", "C"], ["^", "{", "c", "}"], ["^", "{", "C", "}"], ["^", "{", "'", "}"]] where tokens.count > mark.count && Array(tokens.suffix(mark.count)) == mark {
                return term(Array(tokens.dropLast(mark.count))).map { .complement($0) }
            }
            if first == "\\overline" {
                if tokens.count == 2 { return term([tokens[1]]).map { .complement($0) } }
                guard tokens[1] == "{", Self.close(tokens, 1) == tokens.count - 1 else { return nil }
                return term(Array(tokens[2..<(tokens.count - 1)])).map { .complement($0) }
            }
        }
        if tokens.count == 1 {
            if first == "\\emptyset" { return .empty }
            if first == "U" || first == "\\Omega" { return page.values[first].map { .value($0, latex: first) } ?? .all }
            return first.count == 1 && first.first!.isUppercase && first.first!.isASCII ? .name(first) : nil
        }
        if first == "\\mathbb", tokens.contains("R"), tokens.count < 5 { return .value(.reals, latex: "\\mathbb{R}") }
        guard Self.close(tokens, 0) == tokens.count - 1 || ["(", "["].contains(first), let last = tokens.last else { return nil }
        let inner = Array(tokens.dropFirst().dropLast())
        if first == "\\{", last == "\\}" {
            if inner.isEmpty { return .empty }
            guard !inner.contains("|"), !inner.contains(":"), !inner.contains("\\ldots"), !inner.contains("\\dots") else { return Self.described(inner).map { .value($0, latex: Self.text(tokens)) } }
            let all = Self.split(inner, at: [",", ";"]).0.map(Self.element)
            guard all.allSatisfy({ $0 != nil }) else { return nil }
            return .value(.list(all.compactMap { $0 }.reduce(into: []) { if !$0.contains($1) { $0.append($1) } }), latex: Self.text(tokens))
        }
        guard ["(", "["].contains(first), [")", "]"].contains(last) else { return nil }
        let ends = Self.split(inner, at: [",", ";"]).0
        if ends.count == 2, let a = Self.element(ends[0])?.number, let b = Self.element(ends[1])?.number { return a < b ? .value(.line([.init(from: a, to: b, hasFrom: first == "[" && a.isFinite, hasTo: last == "]" && b.isFinite)]), latex: Self.text(tokens)) : nil }
        return first == "(" && last == ")" ? term(inner) : nil
    }

    private static func text(_ tokens: [String]) -> String { tokens.reduce("") { Printer.join($0, $1) } }

    /// `3`, `-\frac{1}{2}`, `a`, `\infty`
    private static func element(_ tokens: [String]) -> SetValue.Element? {
        guard !tokens.isEmpty, tokens.count < 16 else { return nil }
        let latex = text(tokens)
        if tokens.count == 1, let c = tokens[0].first, tokens[0].count == 1, c.isLetter { return .init(key: tokens[0], latex: latex) }
        if tokens.last == "\\infty", tokens.count < 3 { return .init(key: latex, latex: latex, number: tokens[0] == "-" ? -.infinity : .infinity) }
        guard let line = try? LineParser.parse(latex), line.steps.count == 1, let chain = line.steps[0].claim.chain, chain.sides.count == 1, let e = chain.sides[0]?.expr, e.variables.isEmpty, case let algebra = Algebra(), let f = algebra.form(e) else { return nil }
        var env = Env()
        let number = e.lanes(&env).v[0]
        return number.isFinite ? .init(key: algebra.expr(f).latex, latex: latex, number: number) : nil
    }

    /// `x \mid 2 < x \leq 5`
    private static func described(_ tokens: [String]) -> SetValue? {
        guard let bar = tokens.firstIndex(where: { $0 == "|" || $0 == ":" }), let x = tokens.first, x.count == 1, bar == 1 || tokens[1] == "\\in" && tokens[2..<bar].contains("R") else { return nil }
        let (sides, signs) = split(Array(tokens[(bar + 1)...]), at: ["<", ">", "\\leq", "\\geq", "\\le", "\\ge"])
        guard (2...3).contains(sides.count), let place = sides.firstIndex(of: [x]), sides.count == 2 || place == 1 else { return nil }
        var piece = SetValue.Piece(from: -.infinity, to: .infinity, hasFrom: false, hasTo: false)
        for (i, side) in sides.enumerated() where i != place {
            guard let number = element(side)?.number else { return nil }
            let sign = signs[min(i, place)], isUpper = (i > place) == ["<", "\\leq", "\\le"].contains(sign), isClosed = sign.count > 1
            if isUpper { (piece.to, piece.hasTo) = (number, isClosed) } else { (piece.from, piece.hasFrom) = (number, isClosed) }
        }
        return piece.from < piece.to ? .line([piece]) : nil
    }
}

extension SetValue {
    static let reals = SetValue.line([.init(from: -.infinity, to: .infinity, hasFrom: false, hasTo: false)])

    var isEmpty: Bool { switch self { case .list(let all): return all.isEmpty; case .line(let all): return all.isEmpty } }

    func has(_ e: Element) -> Bool {
        switch self {
        case .list(let all): return all.contains(e)
        case .line(let all): return e.number.map { x in all.contains { $0.contains(x) } } ?? false
        }
    }

    func isSame(as other: SetValue) -> Bool { combined(with: other) { $0 != $1 }.isEmpty }

    /// Points for single numbers.
    private var pieces: [Piece] {
        switch self {
        case .line(let all): return all
        case .list(let all): return all.compactMap(\.number).map { Piece(from: $0, to: $0, hasFrom: true, hasTo: true) }
        }
    }

    func combined(with other: SetValue, _ rule: (Bool, Bool) -> Bool) -> SetValue {
        if case .list(let a) = self, case .list(let b) = other {
            let all = a + b.filter { !a.contains($0) }
            return .list(all.filter { rule(a.contains($0), b.contains($0)) })
        }
        let (a, b) = (pieces, other.pieces), ends = Set((a + b).flatMap { [$0.from, $0.to] }).sorted()
        func holds(_ x: Double) -> Bool { rule(a.contains { $0.contains(x) }, b.contains { $0.contains(x) }) }
        var result: [Piece] = []
        func add(_ new: Piece) {
            if let last = result.last, last.to == new.from, last.hasTo || new.hasFrom { (result[result.count - 1].to, result[result.count - 1].hasTo) = (new.to, new.hasTo) } else { result.append(new) }
        }
        for (i, x) in ends.enumerated() {
            if x.isFinite, holds(x) { add(Piece(from: x, to: x, hasFrom: true, hasTo: true)) }
            guard i + 1 < ends.count else { break }
            let y = ends[i + 1], middle = x.isFinite && y.isFinite ? (x + y) / 2 : x.isFinite ? x + 1 : y.isFinite ? y - 1 : 0
            if holds(middle) { add(Piece(from: x, to: y, hasFrom: false, hasTo: false)) }
        }
        return .line(result)
    }

    private static func written(_ x: Double) -> String {
        if x.isInfinite { return x < 0 ? "-\\infty" : "\\infty" }
        return Rational(near: x, largestDivisor: 100, tolerance: 1e-9).map { Expr($0).latex } ?? String(format: "%.3f", x)
    }

    var latex: String {
        switch self {
        case .list(let all):
            if all.isEmpty { return "\\emptyset" }
            let sorted = all.allSatisfy { $0.number != nil } ? all.sorted { $0.number! < $1.number! } : all
            return "\\{" + sorted.map(\.latex).joined(separator: ",") + "\\}"
        case .line(let all):
            if all.isEmpty { return "\\emptyset" }
            return all.map { $0.from == $0.to ? "\\{\(Self.written($0.from))\\}" : "\($0.hasFrom ? "[" : "(")\(Self.written($0.from)),\(Self.written($0.to))\($0.hasTo ? "]" : ")")" }.joined(separator: "\\cup ")
        }
    }

    /// Up to two elements, for a hint.
    var sample: String {
        switch self {
        case .list(let all):
            let sorted = all.allSatisfy { $0.number != nil } ? all.sorted { $0.number! < $1.number! } : all
            return sorted.prefix(2).map { "$\($0.latex)$" }.joined(separator: sorted.count > 2 ? ", " : " and ") + (sorted.count > 2 ? " and more" : "")
        case .line(let all):
            guard let piece = all.first else { return "" }
            if piece.from == piece.to { return "$\(Self.written(piece.from))$" }
            let low = piece.from.isFinite ? piece.from : piece.to.isFinite ? piece.to - 2 : -1, high = piece.to.isFinite ? piece.to : low + 2
            let whole = (low + high) / 2
            return "$\(Self.written(whole.rounded() > low && whole.rounded() < high ? whole.rounded() : whole))$"
        }
    }
}

extension SetTerm {
    var isCompound: Bool { switch self { case .name, .value, .empty, .all: return false; default: return true } }
    var literal: SetValue? { if case .value(let value, _) = self { return value } else if self == .empty { return .list([]) } else { return nil } }

    /// The two sets and the sign between them.
    var parts: (SetTerm, SetTerm, String)? {
        switch self {
        case .union(let a, let b): return (a, b, "\\cup")
        case .intersection(let a, let b): return (a, b, "\\cap")
        case .without(let a, let b): return (a, b, "\\setminus")
        case .either(let a, let b): return (a, b, "\\triangle")
        default: return nil
        }
    }

    var names: [String] {
        if case .name(let name) = self { return [name] }
        if case .complement(let a) = self { return a.names }
        return parts.map { $0.0.names + $0.1.names } ?? []
    }

    var hasValues: Bool {
        if case .value = self { return true }
        if case .complement(let a) = self { return a.hasValues }
        return parts.map { $0.0.hasValues || $0.1.hasValues } ?? false
    }

    func holds(_ isIn: (String) -> Bool) -> Bool {
        switch self {
        case .name(let name): return isIn(name)
        case .all: return true
        case .empty, .value: return false
        case .complement(let a): return !a.holds(isIn)
        case .union(let a, let b): return a.holds(isIn) || b.holds(isIn)
        case .intersection(let a, let b): return a.holds(isIn) && b.holds(isIn)
        case .without(let a, let b): return a.holds(isIn) && !b.holds(isIn)
        case .either(let a, let b): return a.holds(isIn) != b.holds(isIn)
        }
    }

    var latex: String {
        switch self {
        case .name(let name): return name
        case .value(_, let latex): return latex
        case .empty: return "\\emptyset"
        case .all: return "U"
        case .complement(let a): return "\\overline{\(a.latex)}"
        default:
            guard let (a, b, sign) = parts else { return "" }
            func side(_ e: SetTerm) -> String { e.parts == nil || e.parts!.2 == sign && sign != "\\setminus" ? e.latex : "(\(e.latex))" }
            return Printer.join(side(a) + sign, side(b))
        }
    }

    /// Wrong forms of this one, why they are wrong, and the right form.
    var slips: [(wrong: SetTerm, rule: String, right: SetTerm)] {
        var result: [(SetTerm, String, SetTerm)] = []
        switch self {
        case .complement(.union(let a, let b)):
            let right = SetTerm.intersection(.complement(a), .complement(b))
            result.append((.union(.complement(a), .complement(b)), "De Morgan: the bar over the whole union turns $\\cup$ into $\\cap$. What is not in the union is in neither of the two.", right))
        case .complement(.intersection(let a, let b)):
            let right = SetTerm.union(.complement(a), .complement(b))
            result.append((.intersection(.complement(a), .complement(b)), "De Morgan: the bar over the whole intersection turns $\\cap$ into $\\cup$. What is not in both is missing in at least one of them.", right))
        case .intersection(let a, .union(let b, let c)), .intersection(.union(let b, let c), let a):
            let right = SetTerm.union(.intersection(a, b), .intersection(a, c)), rule = "$\(a.latex)\\cap$ goes with both sets in the brackets."
            for wrong in [SetTerm.union(.intersection(a, b), c), .union(b, .intersection(a, c)), .intersection(.union(a, b), .union(a, c))] { result.append((wrong, rule, right)) }
        case .union(let a, .intersection(let b, let c)), .union(.intersection(let b, let c), let a):
            let right = SetTerm.intersection(.union(a, b), .union(a, c)), rule = "$\(a.latex)\\cup$ goes with both sets in the brackets."
            for wrong in [SetTerm.intersection(.union(a, b), c), .intersection(b, .union(a, c)), .union(.intersection(a, b), .intersection(a, c))] { result.append((wrong, rule, right)) }
        case .without(let a, .union(let b, let c)):
            result.append((.union(.without(a, b), .without(a, c)), "What is taken away must be missing from both: between the two differences belongs $\\cap$.", .intersection(.without(a, b), .without(a, c))))
        case .without(let a, .intersection(let b, let c)):
            result.append((.intersection(.without(a, b), .without(a, c)), "Only what is in both sets is taken away: between the two differences belongs $\\cup$.", .union(.without(a, b), .without(a, c))))
        case .without(let a, let b):
            for wrong in [SetTerm.intersection(a, b), .intersection(.complement(a), b), .without(b, a)] { result.append((wrong, "$\(a.latex)\\setminus \(b.latex)$ keeps what is in $\(a.latex)$ and not in $\(b.latex)$.", .intersection(a, .complement(b)))) }
        case .intersection(let a, .empty), .intersection(.empty, let a): result.append((a, "Nothing is in the empty set, so nothing is in both.", .empty))
        case .union(let a, .empty), .union(.empty, let a): result.append((.empty, "The empty set adds nothing: $\(a.latex)$ stays.", a))
        case .union(let a, .all), .union(.all, let a): result.append((a, "Everything is in the larger set already.", .all))
        case .intersection(let a, .all), .intersection(.all, let a): result.append((.all, "Only what is in $\(a.latex)$ is in both.", a))
        case .complement(.complement(let a)): result.append((.complement(a), "Two bars undo each other.", a))
        case .union(let a, .complement(let b)) where a == b: result.append((.empty, "A set and its complement together are everything.", .all))
        case .intersection(let a, .complement(let b)) where a == b: result.append((.all, "Nothing is in a set and in its complement.", .empty))
        default: break
        }
        return result
    }
}
