import Foundation

/// What students write next to a statement: that a solution is thrown out, that it holds under a condition, or which case comes now.
enum Remarks {
    typealias Piece = (separator: String?, tokens: [String])

    /// Words that throw a value out: `x=-1 \text{ is not a solution}`.
    private static let refusals = [
        "reject", "extraneous", "invalid", "not valid", "discard", "disregard", "ignor", "neglect", "omit", "exclude", "inadmissible", "not a solution", "no solution", "not a root", "not possible", "impossible", "not allowed", "not permitted",
        "not in the domain", "not in domain", "outside", "out of domain", "not acceptable", "not applicable", "not work", "nt work", "not satisf", "nt satisf", "not solve", "nt solve", "not fit", "nt fit", "not check", "nt check", "not count",
        "fails", "false", "cannot be", "cant be", "is wrong", "leave out", "throw out", "left out", "not defined", "undefined", "not real", "not included", "too small", "too big", "is negative", "contradiction", "fake", "neither", "none of",
        "no sense", "not make sense", "nt make sense", "nonsense", "not meaningful", "meaningless", "realistic", "not relevant", "irrelevant", "not suitable", "not a length", "not a distance", "not a width", "not a height", "not a side", "not a radius", "not a time", "not a speed", "not an age", "not a price",
        "nicht möglich", "unmöglich", "entfällt", "scheidet aus", "nicht zulässig", "unzulässig", "ungültig", "nicht definiert", "nicht im definitionsbereich", "pas une solution", "pas solution", "no es solución", "non è soluzione", "non accettabile",
        "scheinlösung", "scheinlsg", "keine lsg", "falsch", "weglassen", "verworfen", "verwerfen", "stimmt nicht", "passt nicht", "geht nicht", "gilt nicht", "erfüllt nicht", "nicht erfüllt", "nicht in d", "nicht erlaubt", "nicht sinnvoll", "sinnlos",
        "à rejeter", "rejeté", "exclue", "à éliminer", "ne convient pas", "non valide", "ne vérifie pas", "faux", "no válid", "no vale", "no cumple", "no sirve", "se descarta", "descartad", "scartat", "si scarta", "si esclude", "non valid", "impossibile",
        "voldoet niet", "vervalt", "valt af", "geen oplossing", "ongeldig", "klopt niet", "odpada", "förkasta", "forkast", "falsk rot",
        "denominator zero", "denominator is zero", "denominator 0", "denominator is 0", "makes the denominator", "makes the bottom", "division by", "divide by zero", "dividing by zero",
    ]

    static func refuses(_ word: String) -> Bool { (refusals + Words.foreignNone).contains { word.contains($0) } }

    /// Also `\text{the denominator is } 0`, with the number behind the words
    static func refuses(_ tokens: [String], at i: Int) -> Bool {
        guard tokens[i].first == "\"" else { return false }
        let word = String(tokens[i].dropFirst())
        if refuses(word) { return true }
        guard i + 1 < tokens.count, tokens[i + 1] == "0", i + 2 == tokens.count || !ExpressionParser.isNumber(tokens[i + 2]) else { return false }
        return namesDenominator(word) || ["divide", "dividing", "dividiert"].contains { word.contains($0) } && !isDenied(word)
    }

    private static func isDenied(_ word: String) -> Bool { ["not ", "nt ", "nicht", "never", " no"].contains { word.contains($0) } }

    /// `\text{the denominator is}`, but not `\text{the denominator is not}`
    static func namesDenominator(_ word: String) -> Bool { ["denominator", "bottom", "nenner", "dénominateur", "denominador", "denominatore"].contains { word.contains($0) } && !isDenied(word) }

    /// Words that say why a negative solution is left out: `x = 5 \text{ since a length is positive}`.
    private static func wantsPositive(_ word: String) -> Bool { namesSign(word) && !word.contains("not positive") && !isGeneral(word) }

    /// Words about what is positive or not, whatever it is.
    static func namesSign(_ word: String) -> Bool {
        let positive = ["must be positive", "are positive", "is positive", "always positive", "has to be positive", "have to be positive", "be negative", "not negative", "negative length", "negative distance", "negative time", "negative speed", "positive value", "positive solution", "positive root", "positive only", "only positive", "greater than zero"]
        return word == "positive" || positive.contains { word.contains($0) } || refusesNegative(word)
    }

    /// "A square is never negative", "always positive", "the argument must be positive": a reason that says nothing about the unknown.
    private static func isGeneral(_ word: String) -> Bool {
        let others = ["discriminant", "square", "exponential", "power", "argument", "log", "absolute", "modulus", "right side", "left side", "hand side", "radical", "radicand", "inside", "denominator", "no solution", "root is", "root must", "root can", "root should", "roots are"]
        return !refusesNegative(word) && (others.contains { word.contains($0) } || word.contains("always") && !namesSize(word))
    }

    private static func namesSize(_ word: String) -> Bool {
        word.split(separator: " ").contains { name in ["time", "speed", "duration", "zeit", "geschwindigkeit"].contains(name) || Words.sizes.contains(String(name)) || name.hasSuffix("s") && Words.sizes.contains(String(name.dropLast())) }
    }

    /// "Positive" next to `x = 5` is about `x`, but next to `e^{x} = -2` about the left side.
    static func wantsPositive(_ words: [String], beside tokens: [String]) -> Bool {
        let rest = tokens.filter { $0.first != "\"" && ![":", ",", ";", "("].contains($0) }, isValue = rest.isEmpty || rest.count > 1 && ExpressionParser.isName(rest[0]) && (rest[1] == "_" || Relation(rawValue: rest[1]) != nil)
        return words.contains { wantsPositive($0) && (isValue || namesSize($0)) }
    }

    /// "Negative rejected", "ignoring the negative root"
    private static func refusesNegative(_ word: String) -> Bool {
        word.contains("negativ") && !["not negative", "never negative", " since", " because", " as ", " weil", " da "].contains { word.contains($0) } && ["reject", "ignor", "neglect", "discard", "disregard", "omit", "exclude", "leave out", "left out", "entfällt", "verworfen"].contains { word.contains($0) }
    }

    /// `x = 3 \text{ (double root)}`: how often a solution counts.
    static func countsRoots(_ word: String) -> Bool {
        let words = word.split(separator: " ").map(String.init)
        return words.contains(where: repeats.contains) && words.allSatisfy { repeats.contains($0) || besideRepeats.contains($0) }
    }
    private static let repeats: Set<String> = ["double", "twice", "repeated", "triple", "equal", "multiplicity", "doppelt", "doppelte", "zweifach", "zweifache", "dreifach", "dreifache", "doble", "doppia"]
    private static let besideRepeats: Set<String> = ["root", "roots", "solution", "solutions", "zero", "real", "a", "an", "of", "one", "two", "with", "counted", "counts", "is", "as", "nullstelle", "lösung", "racine", "raíz", "solución", "radice", "soluzione"]

    /// Words behind a solution that change nothing about it.
    static func isAside(_ word: String) -> Bool { countsRoots(word) || namesSign(word) }

    /// `\text{no solution in }\mathbb{R}` and `\nexists x \in \mathbb{R}` as `\text{no solution}`
    static func overReals(_ tokens: [String]) -> [String] {
        let none = "\"no solution", reals: Set<String> = ["\\mathbb{R}", "\\Re"]
        if tokens.count > 3, reals.contains(tokens.last!), tokens[tokens.count - 2] == "\\in", tokens[tokens.count - 4] == "\\nexists" { return tokens.dropLast(4) + [none] }
        guard let at = tokens.lastIndex(where: { $0.first == "\"" }), at + 1 == tokens.count || at + 2 == tokens.count && reals.contains(tokens[at + 1]) else { return tokens }
        let words = String(tokens[at].dropFirst()), endings = at + 1 < tokens.count ? [" in", " over", " on", " within"] : [" in the real numbers", " in the reals", " over the reals", " for real numbers", " with real numbers", " in real numbers"]
        guard let ending = endings.first(where: words.hasSuffix), case let start = String(words.dropLast(ending.count)), ["not possible"].contains(start) || Words.verdict(start) == .noSolution else { return tokens }
        return tokens[..<at] + [none]
    }

    /// Words that ask for one of the solutions: `x = 4 \text{ is the larger root}`.
    static func picks(_ word: String) -> Bool {
        ["larger", "largest", "bigger", "biggest", "greater root", "greater solution", "greater value", "greatest", "smaller", "smallest", "größere", "größte", "kleinere", "kleinste"].contains { word.contains($0) }
    }

    /// Where a statement is thrown out. In `\tan 90^{\circ} = \text{undefined}` the word is the value.
    private static func refusal(in tokens: [String]) -> Int? {
        tokens.indices.first { i in refuses(tokens, at: i) && !(i > 0 && Relation(rawValue: tokens[i - 1]) != nil) }
    }

    /// `rejected`, `isnotasolution`: the same words as the recogniser writes them, letter by letter and without spaces.
    static func refusal(inLetters text: String) -> Bool {
        var text = text[...]
        for filler in ["but", "so", "this", "is", "it"] where text.hasPrefix(filler) { text = text.dropFirst(filler.count) }
        return text.count > 4 && refusals.contains { refusal in text.hasPrefix(refusal.filter { $0 != " " }) }
    }

    /// `x_{1/2}`, and `x_{1}, x_{2} = \frac{5\pm 1}{2}`, `x_{1.2}` and `x_{\pm}` in front of an equals sign, as `x_{1,2}`
    static func paired(_ tokens: [String]) -> [String] {
        guard tokens.contains("_") else { return tokens }
        var tokens = tokens
        // T_{\frac{1}{2}} is a half-life like T_{1/2}.
        for half in [["_", "{", "\\frac", "{", "1", "}", "{", "2", "}", "}"], ["_", "{", "\\frac", "1", "2", "}"], ["_", "{", "\\frac", "12", "}"]] {
            guard let i = tokens.firstIndex(of: "_"), i > 0, tokens[i...].starts(with: half), ["t", "T", "\\tau"].contains(tokens[i - 1]) else { continue }
            tokens.replaceSubrange(i..<(i + half.count), with: ["_", "{", "1", "/", "2", "}"])
        }
        if tokens.contains("/") {
            for i in tokens.indices.dropLast(5) where tokens[i] == "_" && tokens[i + 1] == "{" && tokens[i + 3] == "/" && tokens[i + 5] == "}" && Int(tokens[i + 2]) != nil && Int(tokens[i + 4]) != nil {
                let isHalf = i > 0 && ["t", "T", "\\tau"].contains(tokens[i - 1]) && tokens[(i + 2)...(i + 4)] == ["1", "/", "2"] && !tokens.contains("\\pm") && !tokens.contains(",")
                if !isHalf { tokens[i + 3] = "," }
            }
        }
        guard let equals = tokens.firstIndex(of: "="), let start = tokens[..<equals].firstIndex(where: { ExpressionParser.isName($0) }), case let name = tokens[start], tokens[start + 1] == "_" else { return tokens }
        let index = tokens[(start + 1)..<equals].filter { $0 != "{" && $0 != "}" }, hasBoth = tokens[equals...].contains("\\pm")
        let isPair = hasBoth && [["1.2"], ["\\pm"], ["1", "-", "2"]].contains { index == ["_"] + $0 }
            || [",", "/", "\"and", "\"und", "\"or", "\"oder", "\"et", "\"y"].contains { index == ["_", "1", $0, name, "_", "2"] }
        return isPair ? tokens[...start] + ["_", "{", "1", ",", "2", "}"] + tokens[equals...] : tokens
    }

    private static func hasRelation(_ tokens: some Sequence<String>) -> Bool { tokens.contains { Relation(rawValue: $0) != nil || $0 == "\\in" || $0 == "\\notin" } }

    /// `x^{2} = 9 (x > 0)` as `x^{2} = 9, x > 0`, and `x = 3 (x = -2 \text{ rejected})` as two statements.
    static func opened(_ tokens: [String]) -> [String] {
        guard let last = tokens.lastIndex(of: ")"), last > 3 else { return tokens }
        var result: [String] = [], i = 0
        while i < tokens.count {
            guard tokens[i] == "(", let end = close(tokens, i), hasRelation(result), result.reduce(0, { $0 + (ExpressionParser.opening.contains($1) ? 1 : ExpressionParser.closing.contains($1) ? -1 : 0) }) == 0 else {
                result.append(tokens[i])
                i += 1
                continue
            }
            let inner = tokens[(i + 1)..<end], isLast = end + 1 == tokens.count || [",", ";", "\\vee", ")"].contains(tokens[end + 1]) || tokens[end + 1].first == "\""
            let isRefusal = inner.allSatisfy { $0.first == "\"" } && inner.contains { refuses(String($0.dropFirst())) }
            // P(X > 2) is a probability.
            let isOfName = result.last.map { ExpressionParser.isLetter($0) && $0.first!.isUppercase || $0.hasPrefix("\\mathbb") } ?? false
            guard isLast, isRefusal || hasRelation(inner) && !isOfName else {
                result.append(tokens[i])
                i += 1
                continue
            }
            if !isRefusal, let before = result.last, ![",", ";", "\\quad"].contains(before) { result.append(",") }
            result += inner
            i = end + 1
        }
        return result
    }

    /// `\sin\alpha = 0.4, \alpha \text{ obtuse}` as `\sin\alpha = 0.4, 90^{\circ} < \alpha < 180^{\circ}`. Other words about a letter, as in `x \text{ in degrees}`, say nothing that counts.
    static func described(_ tokens: [String]) -> [String] {
        let pieces = LineParser.split(tokens, at: [",", ";"], words: Words.and)
        guard pieces.count > 1, pieces.contains(where: { hasRelation($0.tokens) }) else { return tokens }
        var result: [String] = [], isChanged = false
        for (i, piece) in pieces.enumerated() {
            var part = piece.tokens
            if let name = part.first, ExpressionParser.isName(name), part.dropFirst().allSatisfy({ $0.first == "\"" }) {
                let words = part.dropFirst().map { $0.dropFirst() }.joined(separator: " ")
                // `x, y > 0` is about both.
                let isShared = words.isEmpty && pieces[(i + 1)...].contains { hasRelation($0.tokens) }
                let isIdle = !isShared && !refuses(words) && [",", ";"].contains(piece.separator) && pieces[..<i].contains { hasRelation($0.tokens) && $0.tokens.contains(name) }
                if let range = range(of: name, words) { (part, isChanged) = (range, true) } else if isIdle {
                    isChanged = true
                    continue
                }
            }
            if let separator = piece.separator { result.append(separator) }
            result += part
        }
        return isChanged ? result : tokens
    }

    /// `x > 0` for "positive" and "is a length", `90^{\circ} < x < 180^{\circ}` for "is an obtuse angle" and "in the second quadrant"
    private static func range(of name: String, _ words: String) -> [String]? {
        let all = Words.normal(words).replacingOccurrences(of: "non ", with: "non").split(separator: " ").map(String.init), isNegated = all.contains { ["not", "nt", "isnt", "nicht", "kein", "no"].contains($0) }
        guard !all.isEmpty else { return nil }
        func has(_ starts: String...) -> Bool { all.contains { word in starts.contains { word.hasPrefix($0) } } }
        func degrees(_ n: Int) -> [String] { ["\(n)", "^", "{", "\\circ", "}"] }
        func between(_ low: Int, _ high: Int) -> [String]? { isNegated ? nil : degrees(low) + ["<", name, "<"] + degrees(high) }
        if has("nonneg") || isNegated && has("negativ") { return [name, "\\geq", "0"] }
        if has("negativ") { return [name, "<", "0"] }
        if !isNegated, all.contains(where: Words.sizes.contains) { return [name, ">", "0"] }
        if has("positiv") { return [name, isNegated ? "\\leq" : ">", "0"] }
        if has("obtuse", "stumpf") { return between(90, 180) }
        if has("acute", "spitz") { return between(0, 90) }
        guard has("quadrant") else { return nil }
        let place = [["first", "i", "erste", "ersten"], ["second", "ii", "zweite", "zweiten"], ["third", "iii", "dritte", "dritten"], ["fourth", "iv", "vierte", "vierten"]].firstIndex { names in all.contains(where: names.contains) }
        return place.flatMap { between(90 * $0, 90 * $0 + 90) }
    }

    private static func close(_ tokens: [String], _ start: Int) -> Int? {
        var depth = 0
        for i in start..<tokens.count {
            if ExpressionParser.opening.contains(tokens[i]) { depth += 1 }
            if ExpressionParser.closing.contains(tokens[i]) { depth -= 1 }
            if depth == 0 { return i }
        }
        return nil
    }

    /// Names that students give the domain.
    static func isDomain(_ tokens: some Collection<String>) -> Bool {
        guard let first = tokens.first, ["D", "\\mathbb{D}", "\\mathcal{D}"].contains(first) else { return false }
        return tokens.count == 1 || tokens.dropFirst().first == "_"
    }

    /// Takes the statements out that are thrown out, as in `x = 3 \text{ or } x = -2 \text{ rejected}` or `x = 3 \notin D`.
    static func sorted(_ tokens: [String]) -> (kept: [String], refused: [[String]])? {
        guard tokens.contains(where: { $0.first != "\"" }), tokens.contains("\\notin") || tokens.contains("\\in") || refusal(in: tokens) != nil else { return nil }
        var kept: [String] = [], refused: [[String]] = []
        for piece in LineParser.split(tokens, at: [",", ";", "\\vee", "\\wedge"], words: Words.or.union(Words.and)) {
            var part = piece.tokens, isRefused = false
            if let at = part.firstIndex(where: { $0 == "\\in" || $0 == "\\notin" }), isDomain(part[(at + 1)...]), at > 1 || at == 1 && !ExpressionParser.isLetter(part[0]) {
                isRefused = part[at] == "\\notin"
                part = Array(part[..<at])
            }
            // `x = 4 \text{ (negative rejected)}` is about the other solution.
            if let at = refusal(in: part), refusesNegative(part[at]), let relation = part[..<at].lastIndex(where: { Relation(rawValue: $0) != nil }), !["-", "\\pm"].contains(part[relation + 1]) {
                part.removeAll { $0.first == "\"" }
            } else if let at = refusal(in: part) {
                isRefused = true
                part = at == 0 ? Array(part[1...]) : Array(part[..<at])
                part.removeAll { $0.first == "\"" }
                // `x = -2, \text{ rejected}`: the word belongs to the statement before.
                if part.isEmpty, refused.isEmpty, !kept.isEmpty {
                    let cut = kept.lastIndex { [",", ";", "\\vee", "\\wedge"].contains($0) || $0.first == "\"" }
                    part = cut.map { Array(kept[($0 + 1)...]) } ?? kept
                    kept = cut.map { Array(kept[..<$0]) } ?? []
                }
            }
            if isRefused {
                if !part.isEmpty { refused.append(part) }
            } else if !part.isEmpty {
                if !kept.isEmpty, let separator = piece.separator { kept.append(separator) }
                kept += part
            }
        }
        return (kept, refused)
    }
}
