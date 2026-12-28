import Foundation

/// `f''(2) = 6 > 0 \Rightarrow \text{minimum}`, `f'''(1) = 6 \neq 0 \Rightarrow \text{WP}`, `f'(1) = -2 \Rightarrow \text{decreasing}`: the sign of a derivative and the word that is drawn from it.
struct KindOfPoint {
    enum Kind { case top, low, bendsUp, bendsDown, inflection, rises, falls }
    /// `f''(2) = 6 > 0`, one for each word
    struct Sign {
        var name: String
        /// What stands in the brackets, `2`
        var place: String?
        /// `nil` for `\neq 0`
        var isPositive: Bool?
    }

    let signs: [Sign]
    let kinds: [Kind]
    /// The line without the words.
    let rest: String

    private static let second = #"(?:([a-zA-Z])(?:''|\^\{\(2\)\})(?:\(([^()<>=]*)\))?|\\frac\{ ?d\^\{?2\}? ?([a-zA-Z])\}\{ ?d ?[a-zA-Z]\^\{?2\}?\})"#
    private static let clause = second + #"(?: ?(?:=|\\approx)[^<>=]{1,40})* ?([<>]) ?0(?![.,]?[0-9])"#
    private static let third = #"([a-zA-Z])(?:'''|\^\{\(3\)\})(?:\(([^()<>=]*)\))?(?: ?(?:=|\\approx)[^<>=]{1,40})* ?\\(?:neq?|not ?=) ?0(?![.,]?[0-9])"#
    /// `x > 0: f''(x) > 0`
    private static let condition = #"(?<![a-zA-Z'\)\}])[a-z] ?[<>] ?-?[0-9]"#
    /// `\Rightarrow\text{ minimum}`, `, \text{min}` or `\Rightarrow HP`
    private static let word = #"((?:\\(?:Rightarrow|Longrightarrow|implies|rightarrow|longrightarrow|to|therefore|leadsto|quad|qquad)(?![a-zA-Z])|\\[ ,;:!]|[,;:( ])*)(?:\\(?:text|mathrm|textrm|operatorname|textbf)\{([^{}]*)\}|(HP|TP|\\max|\\min|[Mm]ax|[Mm]in)(?![a-zA-Z]))\)?"#

    private static let slope = #"^ ?([a-zA-Z])'(?:\(([^()<>=]*)\)) ?(?:=|\\approx)([^<>]{1,60}?)(?:([<>]) ?0)? ?(?:\\(?:Rightarrow|Longrightarrow|implies|rightarrow|to|therefore)(?![a-zA-Z])|,)(.*)$"#

    /// `nil` unless every sign of a second derivative has its own word.
    init?(_ latex: String) {
        if let slope = Self.slope(latex) {
            self = slope
            return
        }
        guard latex.count < 200, latex.contains("''") || latex.contains("prime") || latex.contains("d^") || latex.contains("^{(") else { return nil }
        let text = [("\\left(", "("), ("\\right)", ")"), ("\\gt", ">"), ("\\lt", "<"), ("^{\\prime\\prime\\prime}", "'''"), ("^{\\prime\\prime}", "''")].reduce(latex) { $0.replacingOccurrences(of: $1.0, with: $1.1) }
        let count = text.filter { "<>".contains($0) }.count
        if count == 0 {
            signs = Piece.matches(Self.third, in: text).map { Sign(name: $0[1]!, place: $0[2], isPositive: nil) }
        } else {
            signs = Piece.matches(Self.clause, in: text).map { Sign(name: $0[1] ?? $0[3] ?? "", place: $0[2], isPositive: $0[4] == ">") }
            // Another sign, as in f'(1) > 0, says something else.
            guard count == signs.count + Piece.matches(Self.condition, in: text).count else { return nil }
        }
        guard !signs.isEmpty, signs.count < 5 else { return nil }
        var kinds: [Kind] = [], rest = text
        for groups in Piece.matches(Self.word, in: text) {
            // HP only is a word behind an arrow.
            guard let word = groups[2] ?? groups[3], groups[2] != nil || groups[1]!.contains("\\") else { continue }
            let found = Self.kinds(word)
            if found.isEmpty { continue }
            guard found.count == 1 else { return nil }
            kinds.append(found[0])
            if let range = rest.range(of: groups[0]!) { rest.replaceSubrange(range, with: groups[1]!.contains(",") || groups[1]!.contains(";") ? ", " : " ") }
        }
        guard kinds.count == signs.count, zip(signs, kinds).allSatisfy({ ($0.isPositive == nil) == ($1 == .inflection) }) else { return nil }
        (self.kinds, self.rest) = (kinds, rest.trimmingCharacters(in: CharacterSet(charactersIn: " ,;")))
    }

    /// `f'(2) = 9 > 0 \Rightarrow f\text{ is increasing at }x = 2`
    private static func slope(_ latex: String) -> KindOfPoint? {
        guard latex.utf8.count < 200, latex.contains("'") || latex.contains("prime"), RiseAndFall.hasWord(latex) else { return nil }
        let text = [("\\left(", "("), ("\\right)", ")"), ("\\gt", ">"), ("\\lt", "<"), ("^{\\prime}", "'")].reduce(latex) { $0.replacingOccurrences(of: $1.0, with: $1.1) }
        guard let groups = Piece.matches(slope, in: text).first, let name = groups[1], let place = groups[2], let value = groups[3]?.components(separatedBy: "=").last?.trimmingCharacters(in: .whitespaces), let pieces = Piece.all(groups[5]!, "x") else { return nil }
        // The last number tells the sign if no other sign is there.
        guard let isPositive = groups[4].map({ $0 == ">" }) ?? Double(value).flatMap({ $0 == 0 ? nil : $0 > 0 }) else { return nil }
        var rises: Bool?
        for piece in pieces {
            switch piece {
            case .words(let words):
                guard let said = RiseAndFall.direction(words) else { return nil }
                if let word = said.isRising { rises = word }
            case .maths(let maths): guard [name, "\(name)(x)", "x=\(place)", "x = \(place)", place].contains(maths) else { return nil }
            default: break
            }
        }
        guard let rises, let arrow = text.range(of: #"\\(?:Rightarrow|Longrightarrow|implies|rightarrow|to|therefore)(?![a-zA-Z])|,"#, options: .regularExpression) else { return nil }
        return KindOfPoint(signs: [Sign(name: name, place: place, isPositive: isPositive)], kinds: [rises ? .rises : .falls], rest: String(text[..<arrow.lowerBound]))
    }

    private init(signs: [Sign], kinds: [Kind], rest: String) { (self.signs, self.kinds, self.rest) = (signs, kinds, rest) }

    /// Everything that the words say; two entries for `Max oder Min`, which decides nothing.
    private static func kinds(_ text: String) -> [Kind] {
        let text = text.lowercased(), words = Set(text.split { !$0.isLetter }.map(String.init))
        func has(_ all: [String]) -> Bool { all.contains { word in words.contains { $0.hasPrefix(word) } } }
        let isTop = !words.isDisjoint(with: ["hp", "hop"]) || text == "\\max" || has(["max", "hochpunkt", "highest"]), isLow = !words.isDisjoint(with: ["tp", "tip"]) || text == "\\min" || has(["min", "tiefpunkt", "lowest"]) && !words.contains("minus")
        // Convex and concave mean different things in different countries.
        let isUp = has(["linksgekr", "linkskr"]) || has(["concave", "concav"]) && has(["up"]), isDown = has(["rechtsgekr", "rechtskr"]) || has(["concave", "concav"]) && has(["down"])
        let isInflection = !words.isDisjoint(with: ["wp", "wep", "sp"]) || has(["wendep", "wendes", "sattel", "inflection", "inflexion"])
        let all: [Kind] = [(isTop, .top), (isLow, .low), (isUp, .bendsUp), (isDown, .bendsDown), (isInflection, .inflection)].compactMap { $0 ? $1 : nil }
        // \text{no maximum}, \text{max or min?}
        return !all.isEmpty && !words.isDisjoint(with: ["no", "not", "kein", "keine", "nicht", "neither", "pas", "or", "oder"]) ? [.top, .low] : all
    }

    /// What is wrong with the words, if anything is.
    func mistake(_ scope: Scope) -> Mistake? {
        for (sign, kind) in zip(signs, kinds) {
            guard let isPositive = sign.isPositive else {
                guard let bend = value(sign, 2, scope) else { continue }
                return Mistake(.derivative, "At a point of inflection the second derivative is $0$, but here $\(bend)$.", weight: 6)
            }
            if kind == .rises || kind == .falls {
                if isPositive == (kind == .rises) { continue }
                return Mistake(.derivative, "The derivative is \(isPositive ? "positive" : "negative") here, so the graph \(isPositive ? "rises" : "falls").", weight: 6)
            }
            let isPoint = kind == .top || kind == .low
            guard isPositive == (kind == .low || kind == .bendsUp) else {
                let bend = "The second derivative is \(isPositive ? "positive" : "negative") here, so the graph bends \(isPositive ? "upwards" : "downwards")"
                return Mistake(.derivative, bend + (isPoint ? ": think of the shape of a \(isPositive ? "valley" : "hill")." : "."), weight: 6)
            }
            guard isPoint, let slope = value(sign, 1, scope) else { continue }
            return Mistake(.derivative, "A \(kind == .top ? "highest" : "lowest") point also needs a slope of $0$, but here $\(slope)$.", weight: 6)
        }
        return nil
    }

    /// `f'(3) = 9` for `f''(3) = 12 > 0`, if that is not 0
    private func value(_ sign: Sign, _ order: Int, _ scope: Scope) -> String? {
        guard let place = sign.place, let x = Int(place.trimmingCharacters(in: .whitespaces)), let f = scope.functions[sign.name], f.parameters.count == 1, f.body.variables == [f.parameter], !f.body.hasUnknownFunction, !f.body.usesCalculus else { return nil }
        let value = (0..<order).reduce(f.body) { e, _ in e.differentiated(by: f.parameter) }.number([f.parameter: Double(x)])
        return value.isFinite && abs(value) > 1e-6 ? "\(sign.name)^{\(String(repeating: "\\prime", count: order))}(\(x))\(abs(value - value.rounded()) < 1e-9 ? "=" : "\\approx ")\(Difference.text(value))" : nil
    }
}
