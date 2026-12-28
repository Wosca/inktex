import Foundation

/// A line with one number or one sign written differently.
struct NearMiss {
    var latex: String
    var mistake: Mistake
    /// What is changed is on the last side of the line.
    var isAtEnd = false
    /// The number that stands there now, as it is written, the one that is tried, and the place of it.
    var number: String?
    var value: String?
    var place = 0
    /// The number is a whole side.
    var isSide = false
    /// The letter with the index that is changed: `N_{0}`
    var letter: String?
    var isIndex = false

    var isSign: Bool { number == nil && !isIndex }

    private static let taken: Set<String> = ["text", "mathrm", "operatorname", "begin", "end", "textbf", "textit", "mathbf", "mathbb", "vec", "label", "tag", "hspace", "vspace", "color"]
    private static let single: Set<String> = ["frac", "dfrac", "tfrac", "sqrt", "binom"]

    /// Every such line, the likely slips first.
    /// - Parameter above: The line above, whose numbers may have been meant.
    static func all(in latex: String, above: String?, place: String) -> [NearMiss] {
        let text = Array(latex)
        var signs: [NearMiss] = [], numbers: [(at: Range<Int>, isExponent: Bool)] = [], indices: [(at: Range<Int>, name: String)] = []
        /// Where the lower half of a fraction starts
        var below: Set<Int> = []
        let end = lastSide(text)
        var i = 0, argument = 0
        func last(_ i: Int) -> Int? { text[..<i].lastIndex { $0 != " " } }
        while i < text.count {
            let c = text[i]
            if c == "\\" {
                var j = i + 1
                while j < text.count, text[j].isLetter { j += 1 }
                let name = String(text[(i + 1)..<j])
                i = max(j, i + 2)
                if taken.contains(name), i < text.count, text[i] == "{" { i = Self.end(text, i) }
                argument = single.contains(name) ? name.hasSuffix("sqrt") ? 1 : 2 : 0
                continue
            }
            if c.isASCII, c.isNumber {
                var j = i + 1
                let before = last(i).map { text[$0] }, isBare = argument > 0 || before == "^" || before == "_"
                while !isBare, j < text.count, text[j].isASCII, text[j].isNumber || "., ".contains(text[j]) && text[j] != " " && j + 1 < text.count && text[j + 1].isNumber { j += 1 }
                if argument == 1, before.map({ $0.isNumber || $0 == "}" }) == true { below.insert(i) }
                argument = max(0, argument - 1)
                var from = last(i)
                if let k = from, text[k] == "-" { from = last(k) }
                let isGroup = from.map { text[$0] == "{" } == true && j < text.count && text[j] == "}", opener = isGroup ? last(from!) : from, sign = opener.map { text[$0] }
                if sign != "_" { numbers.append((i..<j, sign == "^")) } else if let k = opener, k > 0 {
                    let start = text[..<k].lastIndex { !$0.isLetter }.map { text[$0] == "\\" ? $0 : $0 + 1 } ?? 0
                    indices.append((i..<j, String(text[start..<k])))
                }
                if isGroup, let k = from.flatMap({ $0 > 0 ? last($0) : nil }), text[k] == "}" { below.insert(i) }
                i = j
                continue
            }
            // \hat{f}(-x)
            if c == "-", let k = last(i), text[k] == "(", let j = last(k), text[j].isLetter || text[j] == "}" { i += 1; continue }
            if c == "+" || c == "-" {
                let before = last(i).map { text[$0] }, isBinary = before.map { $0.isLetter || $0.isNumber || ")}]!'|".contains($0) } == true
                // (-1)^{n-k} and (-1)^{n+k} are the same.
                let isSignOfOne = text[..<i].last { $0 != " " } == "(" && text[i...].starts(with: "-1)^")
                // Nobody writes x^{1} either.
                if isSignOfOne || Self.isInExponentOfSign(text, i) || i > 1 && text[i - 2] == "^" && text[i...].starts(with: "-1}") { i += 1; continue }
                let term = String(text[(i + 1)..<term(text, i + 1)]).trimmingCharacters(in: .whitespaces)
                let new = String(text[..<i]) + (c == "+" ? "-" : isBinary ? "+" : "") + String(text[(i + 1)...])
                if !term.isEmpty, term != "0" { signs.append(NearMiss(latex: new, mistake: Mistake(.wrongSign, "Check the sign in front of $\(term)$: it does not fit \(place).", weight: 4), isAtEnd: i >= end, place: i, isSide: before.map("=<>".contains) == true)) }
            } else if c != "{", c != " " { argument = 0 }
            i += 1
        }
        // x = 2 for x = -2
        for i in text.indices where text[i] == "=" {
            guard let next = text[(i + 1)...].firstIndex(where: { $0 != " " }), !"+-\\".contains(text[next]) || text[next...].starts(with: "\\frac") || text[next...].starts(with: "\\sqrt") else { continue }
            if text[next] == "0", text[(next + 1)...].first(where: { $0 != " " }).map({ !$0.isNumber && !".,".contains($0) }) ?? true { continue }
            signs.append(NearMiss(latex: String(text[...i]) + "-" + String(text[next...]), mistake: Mistake(.wrongSign, "Check the sign of $\(String(text[next..<term(text, next)]).trimmingCharacters(in: .whitespaces))$: it does not fit \(place).", weight: 4), isAtEnd: i + 1 >= end, place: i, isSide: true))
        }
        let others = (above.map(Self.numbers) ?? []).prefix(6)
        var all: [(Int, NearMiss)] = []
        for number in numbers {
            let old = String(text[number.at]), name = number.isExponent ? "exponent" : "number"
            if Self.isListed(text, number.at) { continue }
            // 1M^{-1} for 0.20M^{-1}
            let hasUnit = ["\\,\\mathrm", "\\mathrm", "\\,\\text", "\\text"].contains { String(text[number.at.upperBound...].drop { $0 == " " }).hasPrefix($0) }
            let before = last(number.at.lowerBound).map { Self.isBehindRelation(text, $0) ? "=" : text[$0] }, after = text[number.at.upperBound...].firstIndex { $0 != " " }.map { Self.relation(text, $0) ? "=" : text[$0] }
            let isTerm = !number.isExponent && !(before == "[" && after == "]") && !below.contains(number.at.lowerBound) && before.map("+-=(<>[,{".contains) != false && after.map("+-=)<>],}".contains) != false
            let isSide = isTerm && before.map("=<>".contains) == true && after.map("=<>,".contains) != false
            // = 0 asks for something.
            if isSide, old == "0" { continue }
            // \lim_{x\to 0}\frac{x^{2}}{x} = 0,\ (2)
            if before == "(", after == ")", let k = last(number.at.lowerBound), k > 0, last(k).map({ ",. ;".contains(text[$0]) || text[$0].isNumber }) == true, text[number.at.upperBound...].allSatisfy({ ") ".contains($0) }) { continue }
            var values: [String] = []
            if let n = Int(old), n < 1_000_000 {
                values = number.isExponent ? ([n - 1, n + 1, n - 2, n + 2, 2 * n] + (n % 2 == 0 ? [n / 2] : []) + [1]).filter { $0 > 0 }.map(String.init) : ([n - 1, n + 1, 2 * n] + (n % 2 == 0 ? [n / 2] : []) + [n - 2, n + 2]).filter { $0 >= 0 }.map(String.init)
            }
            if !number.isExponent { values += others.filter { $0.count > 1 || old.count == 1 || Int(old) == nil } }
            var seen: Set<String> = [old]
            for (rank, value) in values.enumerated() where seen.insert(value).inserted {
                // Nor \frac{2}{2}
                if before == "{" && text[number.at.upperBound...].starts(with: "}{\(value)}") || before == "c" && text[number.at.upperBound...].starts(with: value) { continue }
                // Nobody writes 1x, x^{1} or +0.
                if value == "1" && hasUnit || value == "1" && !isTerm && !number.isExponent || value == "0" && !isSide { continue }
                let isBare = value.count > 1 && number.at.count == 1 && number.at.lowerBound > 0 && "^_".contains(text[number.at.lowerBound - 1])
                // \lim_{x\to\infty}\frac{1}{x^{2}} has the right value with any exponent.
                let isDropped = value == "1" && number.isExponent && before != "-"
                if isDropped, latex.contains("\\lim") { continue }
                let new = isDropped ? Self.withoutExponent(text, number.at) : String(text[..<number.at.lowerBound]) + (isBare ? "{\(value)}" : value) + String(text[number.at.upperBound...])
                all.append((rank, NearMiss(latex: new, mistake: Mistake(number.isExponent ? .powerOfProduct : .arithmetic, "Check the \(name) $\(old)$: it does not fit \(place).", weight: 4), isAtEnd: number.at.lowerBound >= end, number: old, value: value, place: number.at.lowerBound, isSide: isSide)))
            }
        }
        // N_{3} for N_{0}
        for index in indices {
            let old = String(text[index.at])
            var seen: Set<String> = [old]
            for (rank, value) in Self.indices(of: index.name, in: above ?? "").enumerated() where seen.insert(value).inserted {
                // C_{2} next to C_{1}: another constant of integration
                if ["C", "c", "K", "k", "A", "B"].contains(index.name), let new = Int(old), Int(value) == new - 1 { continue }
                let new = String(text[..<index.at.lowerBound]) + value + String(text[index.at.upperBound...])
                all.append((rank, NearMiss(latex: new, mistake: Mistake(.substitution, "Check the index of $\(index.name)_{\(old)}$: it does not fit \(place).", weight: 4), isAtEnd: index.at.lowerBound >= end, place: index.at.lowerBound, letter: "\(index.name)_{\(old)}", isIndex: true)))
            }
        }
        let found = signs + all.enumerated().sorted { ($0.element.0, $0.offset) < ($1.element.0, $1.offset) }.map(\.element.1)
        // The left side is mostly copied.
        return found.filter(\.isAtEnd) + found.filter { !$0.isAtEnd }
    }

    /// `ab(a+b)` for `ab(a+b^{2})`
    private static func withoutExponent(_ text: [Character], _ at: Range<Int>) -> String {
        guard let sign = text[..<at.lowerBound].lastIndex(of: "^") else { return String(text) }
        let end = text[sign..<at.lowerBound].contains("{") ? text[at.upperBound...].firstIndex(of: "}").map { $0 + 1 } ?? at.upperBound : at.upperBound
        return String(text[..<sign]) + String(text[end...])
    }

    /// `(-1)^{n-k}`: a sign in the exponent of -1
    private static func isInExponentOfSign(_ text: [Character], _ i: Int) -> Bool {
        guard let open = text[..<i].lastIndex(of: "{"), !text[open..<i].contains("}") else { return false }
        return String(text[..<open]).hasSuffix("(-1)^")
    }

    /// `[1,1,1,1]` is a list and no number, `[2]` a class of numbers, and `,(2)` at the end is the name of the equation.
    private static func isListed(_ text: [Character], _ at: Range<Int>) -> Bool {
        if at.lowerBound > 0, text[at.lowerBound - 1] == "[", text[at].contains(",") || at.upperBound < text.count && text[at.upperBound] == "]" { return true }
        if text[at].filter({ $0 == "," }).count > 1 { return true }
        // \sigma = (123)
        if at.count > 2, at.lowerBound > 0, at.upperBound < text.count, text[at.lowerBound - 1] == "(", text[at.upperBound] == ")", text[..<(at.lowerBound - 1)].last(where: { $0 != " " }) == "=" { return true }
        // C(n,0) is where a recursion starts.
        if text[at] == ["0"], at.lowerBound > 0, at.upperBound < text.count, text[at.upperBound] == ")", text[..<at.lowerBound].last(where: { $0 != " " }) == "," { return true }
        guard at.lowerBound > 1, text[at.lowerBound - 1] == "(", text[at.upperBound...].filter({ $0 != " " }) == [")"] else { return false }
        return text[..<(at.lowerBound - 1)].last { $0 != " " } == ","
    }

    /// Those that make the last side of a derivative right: with 3 for 6, `12(3x+1)^{6}` is `4(3x+1)^{3}\cdot 3`. Trying numbers is much faster than judging whole lines.
    static func fitting(_ all: [NearMiss], _ side: Strand<Expr>?) -> [NearMiss] {
        guard let side, let right = side.truth else { return [] }
        var known: [[String]: Bool] = [:]
        return all.filter { miss in
            guard miss.isAtEnd, let old = miss.number.flatMap(Int.init), let new = miss.value.flatMap(Int.init) else { return miss.isAtEnd && miss.number == nil }
            let key = [String(old), String(new)]
            if known[key] == nil {
                let others = side.written.changed { node -> [(Expr, Int)] in node.int == old && node.children.isEmpty ? [(Expr(new), new)] : [] }
                known[key] = others.contains { Compare.values($0.0, right).isEqual }
            }
            return known[key]!
        }
    }

    /// The same line with quite another number in this place.
    func other(in latex: String) -> String? {
        guard let number else { return nil }
        let text = Array(latex), value = Int(small: number).map { String(3 * $0 + 7) } ?? "7.3"
        return String(text[..<place]) + (place > 0 && "^_".contains(text[place - 1]) ? "{\(value)}" : value) + String(text[(place + number.count)...])
    }

    /// The line with `\frac{1}{2}` where the change of `\frac{1}{4}` gives `\frac{2}{4}`. Then the whole fraction is what does not fit.
    var reduced: NearMiss {
        guard number != nil, let at = latex.index(latex.startIndex, offsetBy: place, limitedBy: latex.endIndex), let start = latex[..<at].range(of: "frac", options: .backwards)?.upperBound,
              let match = latex.range(of: #"^ *(\{ *[0-9]+ *\}|[0-9]) *(\{ *[0-9]+ *\}|[0-9])"#, options: .regularExpression, range: start..<latex.endIndex), match.contains(at) else { return self }
        let numbers = latex[match].split { !$0.isNumber }.map(String.init), parts = numbers.count == 1 ? numbers[0].map(String.init) : numbers
        guard parts.count == 2, let p = Int(parts[0]), let q = Int(parts[1]), case let common = Residues.gcd(p, q), common > 1, common < q, let number else { return self }
        let isAbove = latex[match].firstIndex(where: \.isNumber) == at
        var result = self
        result.latex = latex.replacingCharacters(in: match, with: "{\(p / common)}{\(q / common)}")
        result.mistake = Mistake(mistake.kind, mistake.hint.replacingOccurrences(of: "the number $\(number)$", with: "$\\frac{\(isAbove ? number : parts[0])}{\(isAbove ? parts[1] : number)}$"), weight: mistake.weight)
        return result
    }

    /// Whether the number was changed by less than one in a hundred, and not into one of the line above.
    func isRounding(of number: String, near above: String) -> Bool {
        let new = String(Array(latex).dropFirst(place).prefix { $0.isNumber || ".,".contains($0) }).trimmingCharacters(in: [".", ","])
        guard !Self.numbers(in: above).contains(new), let old = Double(number.replacingOccurrences(of: ",", with: ".")), let other = Double(new.replacingOccurrences(of: ",", with: ".")) else { return false }
        return abs(other - old) < 0.01 * abs(old)
    }

    private static let relations: Set<String> = ["le", "leq", "ge", "geq", "approx", "equiv", "in", "neq", "ne", "lt", "gt", "text", "quad", "Rightarrow", "pmod", "mid"]

    private static func relation(_ text: [Character], _ i: Int) -> Bool { text[i] == "\\" && relations.contains(String(text[(i + 1)...].prefix { $0.isLetter })) }

    private static func isBehindRelation(_ text: [Character], _ i: Int) -> Bool {
        guard text[i].isLetter, let start = text[...i].lastIndex(where: { !$0.isLetter }), text[start] == "\\" else { return false }
        return relations.contains(String(text[(start + 1)...i]))
    }

    /// The numbers below a letter: `0` and `1` for `N` in `N_{0}-N_{1}`
    private static func indices(of name: String, in latex: String) -> [String] {
        latex.components(separatedBy: name + "_").dropFirst().compactMap { rest in
            let number = rest.drop { $0 == "{" }.prefix { $0.isNumber }
            return number.isEmpty ? nil : String(rest.hasPrefix("{") ? number : number.prefix(1))
        }
    }

    static func withoutIndices(_ latex: String) -> String { latex.replacingOccurrences(of: "_\\{?[0-9]+\\}?| ", with: "", options: .regularExpression) }

    /// Where the last side starts
    private static func lastSide(_ text: [Character]) -> Int {
        var depth = 0, start = 0
        for (i, c) in text.enumerated() {
            if "{(".contains(c) { depth += 1 } else if "})".contains(c) { depth -= 1 }
            guard depth <= 0 else { continue }
            if "=<>".contains(c) { start = i + 1 }
            if c == "\\" {
                let name = String(text[(i + 1)...].prefix { $0.isLetter })
                if ["le", "leq", "ge", "geq", "approx", "equiv", "in", "neq", "ne"].contains(name) { start = i + 1 + name.count }
            }
        }
        return start
    }

    static func numbers(in latex: String) -> [String] {
        var all: [String] = []
        for part in latex.split(whereSeparator: { !$0.isNumber && $0 != "." && $0 != "," }) {
            let number = part.trimmingCharacters(in: ["." as Unicode.Scalar, ","])
            if !number.isEmpty, !all.contains(number) { all.append(number) }
        }
        return all
    }

    /// Behind the group that starts at `i`
    private static func end(_ text: [Character], _ i: Int) -> Int {
        var depth = 0, i = i
        while i < text.count {
            if text[i] == "{" { depth += 1 } else if text[i] == "}" { depth -= 1 }
            i += 1
            if depth == 0 { break }
        }
        return i
    }

    /// Behind the term that starts at `i`
    private static func term(_ text: [Character], _ i: Int) -> Int {
        var depth = 0, j = i
        while j < text.count {
            let c = text[j]
            if "{([".contains(c) { depth += 1 } else if "})]".contains(c) { depth -= 1 }
            if depth < 0 || depth == 0 && j > i && "+-=<>,;&|".contains(c) { break }
            if depth == 0, c == "\\", j > i || text[j...].starts(with: "\\text") {
                let rest = text[(j + 1)...].prefix { $0.isLetter }
                if ["le", "leq", "ge", "geq", "ne", "neq", "text", "Rightarrow", "Leftrightarrow", "iff", "approx", "equiv", "quad", "qquad", "to", "pm", "mp", "in", "pmod", "bmod", "right"].contains(String(rest)) || rest.isEmpty { break }
            }
            j += 1
        }
        return j
    }
}

extension StepChecker {
    /// `f'(x) = \lim_{h\to 0}(2x+h) = 4x`: the rule was used, and the slip came after it.
    func isLastLink(_ result: Outcome) -> Bool {
        guard result.finding.isVagueSlope, let chain = result.parsed?.steps.last?.claim.chain, chain.sides.count > 2, let old = chain.sides[chain.sides.count - 2]?.expr else { return false }
        switch old {
        case .apply(_, 1..., _), .derivative, .variable: return false
        default: return true
        }
    }

    /// Where nothing explains why a line does not follow, but one number or one sign written differently makes it follow, that is the slip.
    func nearMiss(_ latex: String, _ result: Outcome, at index: Int, after node: Node) -> Outcome? {
        // f'(x) = 2x+h-h = 4x: one link holds, and there was no time left for the other one.
        func unsaid() -> Outcome? {
            guard result.finding.rank == 1, result.state.hasOpenEnd else { return nil }
            var open = result
            (open.finding, open.amendments) = (.silent, [:])
            return open
        }
        // Without all of the page a line may be right that does not seem so.
        if result.state.isRushed { return unsaid() }
        guard latex.count < 200, latex.contains(where: { "=<>".contains($0) }) || ["\\le", "\\ge", "\\equiv", "\\in", "\\approx", "|", "\\mid"].contains(where: latex.contains) else { return nil }
        // 5+6 = is an exercise without its result.
        if latex.drop(while: { $0 == " " }).reversed().drop(while: { $0 == " " }).first == "=" { return nil }
        // \hat{L}_{+}\hat{L}_{-} is not \hat{L}_{-}\hat{L}_{+}.
        if Notations.isSpecial(latex) || latex.components(separatedBy: "\\Rightarrow").first.map({ $0.contains { !$0.isWhitespace } && $0.count < latex.count }) == true { return nil }
        let hasContext = node.state.claim != nil || node.state.expression != nil || !node.state.known.isEmpty || !node.state.scope.values.isEmpty || !node.state.scope.functions.isEmpty
        let budget = Budget(milliseconds: limit / 2), quick = Budget(milliseconds: 0)
        let judge = Judge(node.state, line: index, budget: quick)
        // h(0) = 0 for h(p) = p\ln p is about a limit.
        func isOpenValue(_ e: Expr) -> Bool { e.hasUnknownFunction && { $0.variables.isEmpty && !$0.usesCalculus && !$0.hasMatrix && !$0.hasUnknownFunction && !$0.number().isFinite }(node.state.scope.resolve(e)) }
        if result.parsed?.steps.last?.claim.exprs.contains(where: isOpenValue) == true { return nil }
        // E[W_{t}^{1}] = 0: the 1 is only a number behind the name.
        if result.parsed?.steps.flatMap(\.claim.exprs).contains(where: \.hasExpectation) == true { return nil }
        // x = x is no slip for x = -x.
        if let claim = result.parsed?.steps.last?.claim, judge.saysNothing(claim) { return nil }
        // Another number would make any "undefined" and any "converges" right.
        if result.parsed?.steps.contains(where: { $0.verdict != nil || $0.claim.exprs.last == .noValue }) == true { return nil }
        // \frac{\partial^{4}f}{\partial x\partial y} cannot even be read.
        if result.parsed?.steps.last?.claim.chains.contains(where: \.seemsTrue) == true { return nil }
        guard result.parsed.map({ judge.mayBeSlip($0, isAlone: !hasContext, above: node.parsed) }) ?? (!result.isRead && hasContext) else { return nil }
        // 25\% = 30 may be the first row of the next rule of three.
        if node.state.page.whole != nil, result.parsed?.steps.last?.claim.chain?.isShareRow == true { return nil }
        // x = 1 below x = 2, x = 3 and y = 0
        if result.state.ownLine == index { return nil }
        if let claim = result.parsed?.steps.last?.claim, judge.nextPoint(judge.plainValues(claim)) != nil || result.finding == .silent && judge.isPoint(claim) { return nil }
        let isAnyPlace = hasContext || result.state.hasOpenLink || result.parsed.map(judge.isMeantAsRule) == true, isName = result.parsed?.steps.last?.claim.chain?.left?.expr.name != nil
        // \text{y-intercept: }y = 1
        let hasLabel = ["intercept", "chse", "vertex", "Scheitel"].contains(where: latex.contains)
        // The same as a line above is no slip of this one, and going on with a wrong number is none either.
        var above: [Line] = [], written: [String] = [], wrong: [String] = [], hasSlip = false, at: Node? = node
        while above.count < 8, let one = at {
            if let line = one.parsed { above.append(line) }
            if let latex = one.line?.latex { written.append(latex) }
            if case .wrong = one.finding, let latex = one.line?.latex { (wrong, hasSlip) = (wrong + NearMiss.numbers(in: latex), true) }
            at = one.parent
        }
        // \text{surjections} = k!S(n,k), and then the formula for S(n,k) again
        if let parsed = result.parsed, parsed.hasOrderedProducts(with: above) || above.contains(where: parsed.repeats) || parsed.steps.flatMap(\.claim.exprs).contains(where: \.countsWithInfinity) { return nil }
        let before = above.flatMap(\.steps).flatMap(\.claim.chains), empty = result.parsed?.emptyParts ?? 0, names = Set(node.state.scope.functions.keys), turned = result.parsed?.negativeArguments(besides: names) ?? 0
        // |z| > 1 \Rightarrow |w| > 1: what a line starts from may be anything.
        let start = ["\\Rightarrow", "\\implies", "\\Longrightarrow"].compactMap { latex.range(of: $0, options: .backwards)?.lowerBound }.max().map { latex.distance(from: latex.startIndex, to: $0) } ?? 0
        let old = node.state.claim?.written, isNumber = result.parsed?.steps.last?.claim.chain?.right?.expr.variables.isEmpty == true
        let hasRoots = isNumber && (node.line?.latex).map { $0.contains("\\sqrt") || $0.contains("\\pm") } == true, isRounded = ([node.line?.latex, latex].compactMap { $0 }.contains { $0.range(of: "[0-9]\\.[0-9]", options: .regularExpression) != nil || $0.contains("\\approx") || $0.contains("\\ln") || $0.contains("\\log") }) || old?.contains(where: \.hasDecimals) == true
        // What was written before is no new slip.
        let facts = above.flatMap { $0.steps.flatMap(\.claim.chains) }
        func isKnown(_ line: Line) -> Bool { line.steps.flatMap(\.claim.chains).contains { chain in facts.contains(where: chain.isSame) } }
        if result.parsed.map(isKnown) == true { return nil }
        var lenient: Set<Int> = []
        var misses = NearMiss.all(in: latex, above: node.line?.latex, place: hasContext ? "the lines above" : "the rest of the line")
        if result.finding.rank == 3 { misses = NearMiss.fitting(misses, result.state.expression) }
        for miss in misses where budget.check() && !Deadline.isOver {
            if !isAnyPlace, !miss.isAtEnd { continue }
            if miss.number == nil, hasRoots || miss.isSide && latex.contains("\\sqrt") { continue }
            if let number = miss.number, wrong.contains(number) || lenient.contains(miss.place) || isRounded && isName && miss.isSide { continue }
            if hasLabel || miss.place < start { continue }
            // C = 4\pi\epsilon\frac{ab}{b-a} goes on with the wrong sign from above.
            if miss.number == nil, hasSlip { continue }
            // x_{2} is not x_{1} where both of them are around, and a letter that is new gets its value here.
            if let letter = miss.letter, written.contains(where: { $0.contains(letter) || $0.contains(letter.replacingOccurrences(of: "{", with: "").replacingOccurrences(of: "}", with: "")) }) || latex.replacingOccurrences(of: "[{} ]", with: "", options: .regularExpression).hasPrefix(letter.replacingOccurrences(of: "[{} ]", with: "", options: .regularExpression)) { continue }
            // C_{2} is the constant of the next integral.
            if let letter = miss.letter, ["C_", "c_", "K_", "D_"].contains(where: letter.hasPrefix) { continue }
            // 3560 for 3562 is rounded.
            if let number = miss.number, number.count > 2, isRounded, miss.isRounding(of: number, near: node.line?.latex ?? "") { continue }
            guard let other = outcome(miss.latex, at: index, from: node.state, [], quick), case .correct(let note, nil) = other.finding, !["This can never", "This solves the equation with"].contains(where: { note?.hasPrefix($0) == true }), !other.state.hasOpenLink || other.state.openLinks < result.state.openLinks, let parsed = other.parsed, !above.contains(where: parsed.repeats), !judge.isHollow(parsed, than: result.parsed), !isKnown(parsed) else { continue }
            // \frac{m_{1}-m_{1}}{m_{1}+m_{2}}g, or an integral from \infty to \infty
            if parsed.emptyParts > empty || miss.isSign && parsed.firstPowers > result.parsed?.firstPowers ?? 0 || miss.isSign && parsed.negativeArguments(besides: names) < turned { continue }
            // \int_{0}^{L}\cos\frac{(n-m)\pi x}{L}dx = 0 for n \neq m stands there already.
            if let new = parsed.steps.last?.claim.chain, before.contains(new) { continue }
            // x_{1}(t) for x_{2}(t) is another function, and |\lambda_{2}| > 1 says something new.
            if miss.isIndex { guard let new = parsed.steps.last?.claim.chain, let own = result.parsed?.steps.last?.claim.chain, own.isEquation, own.exprs.first == new.exprs.first else { continue } }
            // 2x+3 = 15 below 2(x+3) = 14: with 3x it has the same solution, but some number always does that.
            if miss.number != nil, let a = old?.chain, let b = parsed.steps.last?.claim.chain, a.isEquation, b.isEquation, !judge.hasSameSides(a, b), let x = b.variables.first, a.variables == [x], b.exprs.contains(where: { $0.terms.count > 1 }), judge.solver.polynomial(b, x)?.count == 2 { continue }
            // x^{2} = 1 below x^{2} = y^{2} may come from a condition that is said elsewhere. That zero would fit as well says little.
            if miss.isSide, let chain = parsed.steps.last?.claim.chain, !chain.variables.isEmpty, chain.right?.expr.isZero == true, result.parsed?.steps.last?.claim.chain?.right?.expr.isZero == false, !judge.isMoved(chain, old?.chain) { continue }
            let zeros = [parsed, result.parsed].map { line in line?.steps.last?.claim.chains.filter { !$0.variables.isEmpty && $0.right?.expr.isZero == true }.count ?? 0 }
            if miss.number != nil, parsed.steps.last?.claim.chain == nil, zeros[0] > zeros[1], result.parsed != nil { continue }
            // |\lambda_{2}| = 0.5 below |\lambda_{1}| = 0.5 would only be the same line again.
            if NearMiss.withoutIndices(miss.latex) == NearMiss.withoutIndices(node.line?.latex ?? "") { continue }
            // MC-MR = 0 for MC-MR = 1, but \\dot x = 2 was given.
            if miss.isSide, parsed.zeros > result.parsed?.zeros ?? 0 { guard let chain = parsed.steps.last?.claim.chain, chain.exprs.count == 2, chain.exprs[0].terms.count > 1, !chain.exprs[0].usesCalculus else { continue } }
            // = 3.4 below 3.4
            if miss.isSide, latex.hasPrefix("="), other.parsed?.steps.last?.claim.chain?.exprs.last == node.state.expression?.written { continue }
            // Any other number would do as well.
            if let number = miss.other(in: latex), let another = outcome(number, at: index, from: node.state, [], quick), another.finding.rank == 1, another.state.openLinks <= other.state.openLinks {
                lenient.insert(miss.place)
                continue
            }
            // \ddot{q} = \frac{m_{1}-m_{1}}{m_{1}+m_{2}}g and \int_{a}^{a} are nothing that anybody meant.
            if parsed.isEmptyAfterAll, result.parsed?.isEmptyAfterAll == false { continue }
            var new = result
            new.finding = result.parsed.flatMap { Judge(node.state, line: index, budget: budget).named($0.steps.last?.claim, below: node.state.claim?.written) ?? judge.plainNumbers($0) ?? judge.valueOfCall($0, instead: parsed) } ?? { .wrong($0.mistake, correction: $0.latex.hasPrefix("=") ? String($0.latex.dropFirst()) : $0.latex) }(miss.reduced)
            if let claim = new.state.claim, claim.line == index, let truth = other.state.claim, truth.line == index { new.state.claim = Strand(written: claim.written, truth: truth.written, fault: index, line: index) }
            if let expression = new.state.expression, expression.line == index, let truth = other.state.expression, truth.line == index { new.state.expression = Strand(written: expression.written, truth: truth.written, fault: index, line: index) }
            return new
        }
        return budget.isSpent || Deadline.isOver ? unsaid() : nil
    }
}

private extension Judge {
    /// `\sqrt{11+16} = 5`: the value says more than the number that would have to be another one.
    func plainNumbers(_ line: Line) -> Finding? {
        guard line.steps.count == 1, let chain = line.steps[0].claim.chain, chain.isEquation, chain.exprs.count == 2, chain.variables.isEmpty, !chain.exprs.contains(where: { $0.usesCalculus || $0.hasUnknownFunction || $0.isComplex || $0.hasMatrix }), chain.exprs[0].steps > 0, let new = chain.exprs[1].rational else { return nil }
        let value = number(chain.exprs[0])
        guard value.isFinite, abs(value) < 1e9, abs(value) > 1e-4, abs(value - new.double) > 5e-4 * abs(value) else { return nil }
        let isWhole = value == value.rounded(), text = isWhole ? String(Int(value)) : String(format: "%.4g", value)
        return .wrong(Mistake(.arithmetic, "Check \(chain.exprs[0].inline): it is \(isWhole ? "" : "about ")$\(text)$, not \(chain.exprs[1].inline).", weight: 4), correction: isWhole ? text : "\\approx \(text)")
    }

    /// `f(2.1) = 4` for `f(x) = 2x`: the value is wrong, not the place.
    func valueOfCall(_ line: Line, instead other: Line) -> Finding? {
        guard line.steps.count == 1, let chain = line.steps[0].claim.chain, chain.isEquation, chain.exprs.count == 2, case .apply(let name, 0, let place) = chain.exprs[0], chain.variables.isEmpty, state.scope.functions[name] != nil,
              let new = chain.exprs[1].rational, let changed = other.steps.last?.claim.chain?.exprs.first, changed != chain.exprs[0] else { return nil }
        let value = number(state.scope.resolve(chain.exprs[0]))
        guard value.isFinite, abs(value) < 1e6, abs(value - new.double) > 5e-4 * max(1, abs(value)), place.count == 1 else { return nil }
        let text = Difference.text(value), isExact = Double(text) == value || abs((Double(text) ?? .infinity) - value) < 1e-12
        return .wrong(Mistake(.arithmetic, "Check \(chain.exprs[0].inline): it is \(isExact ? "" : "about ")$\(text)$, not \(chain.exprs[1].inline).", weight: 4), correction: Printer.join(chain.exprs[0].latex + (isExact ? "=" : "\\approx "), text))
    }

    /// `(AB)^{2} = ABAB`: nobody solves this for `A`.
    func isMeantAsRule(_ line: Line) -> Bool {
        guard let chain = line.steps.last?.claim.chain, chain.exprs.count > 1 else { return false }
        if chain.exprs.contains(where: \.hasLimit) { return chain.exprs.last?.hasUnknownFunction == true || chain.exprs.last?.variables.isEmpty == false }
        return chain.variables.count > 1 && chain.exprs.last?.variables.isEmpty == false || chain.exprs.contains(where: \.hasMatrixLetters) || chain.variables.isEmpty
    }

    /// `2x+1 = 7-x` below `f(x) = g(x)`
    func hasSameSides(_ a: Chain, _ b: Chain) -> Bool {
        zip(a.exprs.map(state.scope.resolve), b.exprs).allSatisfy { p, q in algebra.form(p).map { $0 == algebra.form(q) } ?? false }
    }

    /// `MC-MR = 0` below `MC = MR`
    func isMoved(_ new: Chain, _ old: Chain?) -> Bool {
        guard let old, old.isEquation, old.exprs.count == 2, !old.exprs[0].isZero, !old.exprs[1].isZero, new.exprs.count == 2, let a = algebra.form(old.exprs[0] - old.exprs[1]), let b = algebra.form(new.exprs[0]) else { return false }
        return a == b || a == -b
    }

    /// Whether a line that follows from nothing may be a slip at all, and not the start of something else.
    func mayBeSlip(_ line: Line, isAlone: Bool, above: Line?) -> Bool {
        // Below a wrong x = u+1 nothing fits, and that is no other slip.
        guard !state.integration.hasSlip, !state.areas.hasSlip else { return false }
        guard line.steps.allSatisfy({ !$0.isCase && !$0.isNamedCase && !$0.isGiven && !$0.isRefusal && !$0.isPositive && $0.refused.isEmpty && $0.conditions.isEmpty }), let claim = line.steps.last?.claim else { return false }
        let chains = claim.chains, exprs = claim.exprs, letters = claim.variables
        // (a-b)^{2} \leq 2a^{2}+2b^{2} is always true, and \left(1+\frac{1}{\infty}\right)^{\infty} is no calculation.
        if isTrivial(claim) || exprs.contains(where: { e in e.countsWithInfinity || e.contains { if case .integral(let a, _, _?, _) = $0 { return a.hasUnknownFunction } else { return false } } }) || Notations.hasPartials(letters) { return false }
        // 4 < 2 is a test that failed.
        if letters.isEmpty, chains.contains(where: { $0.relations.contains(where: \.isInequality) }) { return false }
        // x \geq -3 below \sqrt{x+3}+\sqrt{4-x} is a condition and x < 2 a case. Other numbers would only make them follow from the line above.
        if letters.count == 1, claim.isBound || claim.isExclusion || state.bounds.question != nil || state.claim?.written.isBound == true { return false }
        let isCongruence = chains.contains { $0.modulus != nil }
        if isAlone {
            guard !exprs.contains(where: \.hasUnknownFunction) || exprs.contains(where: \.hasLimit) else { return false }
            if letters.isEmpty { return !exprs.contains(where: \.hasDecimals) && !chains.contains { $0.relations.contains(.approximately) } }
            guard !isCongruence, chains.count == 1, chains[0].relations.allSatisfy({ $0 == .equal }) else { return false }
            // y = 6x+c starts something.
            return letters.count > 1 && chains[0].solvedName == nil || exprs.contains { e in e.contains { node in
                switch node {
                case .function, .log, .limit, .series, .derivative, .integral: return true
                default: return false
                }
            } }
        }
        guard let old = state.claim?.written ?? above?.steps.last?.claim else { return true }
        // v = 5t below s = 5t^{2} may be the mean speed, and y(0) = 3 is given.
        let known = (old.chains + state.known).flatMap(\.exprs).variables.union(state.scope.values.keys).union(state.scope.functions.keys).union(state.expression?.written.variables ?? [])
        // \lambda_{0} = 0, X_{0} = 1
        if chains.count > 1, chains.contains(where: { $0.exprs.count == 2 && $0.exprs[1].variables.isEmpty && $0.exprs[0].name.map { !known.contains($0) } == true }) { return false }
        if let chain = claim.chain, let left = chain.left?.expr {
            if let name = left.name, !known.contains(name), chain.exprs.count == 2 { return false }
            if case .apply(let name, 0, let at) = left, at.allSatisfy({ $0.variables.isEmpty }), state.scope.functions[name] == nil, state.scope.values[name] == nil { return false }
            // F(1) = 4 with F(x) = x^{2}+C may ask for another C.
            if case .apply(let name, 0, let at) = left, at.count == 1, at[0].variables.isEmpty, chain.exprs.count == 2, chain.exprs[1].steps == 0 {
                let f = state.scope.functions[name], family = state.flow.flatMap { $0.y == name ? $0.families.last : nil }
                if state.flow?.y == name, state.flow!.starts.contains(where: { $0.order == 0 && $0.x == at[0] }) { return false }
                let curve = family.map { ($0.chain.exprs[1], state.flow!.x) } ?? f.map { ($0.body, $0.parameters[0]) }
                if let (body, x) = curve, case let value = body.replacing(x, with: at[0]), !value.variables.isEmpty {
                    // 9 is x^{2} at 3 without the constant.
                    guard isSame(value.replacing(Dictionary(uniqueKeysWithValues: value.variables.map { ($0, Expr.zero) })), chain.exprs[1]) == true else { return false }
                }
            }
        }
        // y = 9 and then y' = 4x: a differential equation comes next.
        if isSolved(old), case .derivative? = claim.chain?.left?.expr { return false }
        if isSolved(old), case .apply(_, 1..., _)? = claim.chain?.left?.expr { return false }
        // The next exercise
        if isSolved(old), !isSolved(claim), !exprs.contains(where: { $0.hasUnknownFunction || $0.usesCalculus }), !letters.isEmpty, letters.isSubset(of: old.variables) || single(claim) != nil || letters.isSubset(of: state.found.keys) && claim.chain.map(isPlainRow) == true { return false }
        if isCongruence, !letters.isEmpty, isSolved(claim) == isSolved(old), letters.count == 1 {
            // x \equiv 23 \pmod{30} at the end of a system
            guard isSolved(claim), let new = chains.first?.modulus?.rational, old.chains.count + state.known.count > 1 else { return false }
            return (old.chains + state.known).allSatisfy { $0.modulus?.rational.map { $0 < new } ?? true }
        }
        guard let new = claim.chain, new.isEquation, new.exprs.count == 2, !isCongruence else { return true }
        if hasOwnName(line.steps.last, claim) || claim.chain.flatMap(meeting) != nil { return false }
        // P(A) = \frac{3}{6} and P(A) = \frac{2}{6}: another value
        if let name = new.chainName, new.exprs[1].variables.isEmpty, (old.chains + state.known).contains(where: { $0.chainName == name && $0.exprs.last?.variables.isEmpty == true }) { return false }
        // x = 5 below a(x-2) = 0: then a is zero.
        if let name = new.solvedName, new.exprs[1].variables.isEmpty, old.chains.contains(where: { $0.exprs.count == 2 && algebra.form(($0.exprs[0] - $0.exprs[1]).replacing(name, with: new.exprs[1])).map { $0.top.terms.count == 1 && $0.constant == nil } == true }) { return false }
        // I = Y+C-G below Y-C = I+G: the same line, solved for one of many letters.
        if new.solvedName != nil, new.variables.count > 2, old.chains.contains(where: { $0.variables == new.variables }) { return true }
        return !isNextEquation(claim, old) && !((isThirdCoordinate(claim) || isSparseRow(claim)) && line.steps.last?.isDerived == false) && !isNextDerivative(claim, old) && !isSlackness(claim, old) && !isAnotherLine(new, old.chains)
    }
}

private extension Line {
    /// Whether something takes itself away, or stands on both sides: `m_{1}-m_{1}`, `\int_{a}^{a}`, `f(a) = f(a) = 0`.
    var isEmptyAfterAll: Bool {
        steps.contains { step in
            step.claim.chains.contains { chain in chain.exprs.count > 1 && zip(chain.exprs, chain.exprs.dropFirst()).contains { $0 == $1 && !$0.variables.isEmpty } } || step.claim.contains { (e: Expr) in
                switch e {
                case .sum(let all): return all.contains { term in all.contains(.negative(term)) }
                case .integral(_, _, let from?, let to?): return from == to
                default: return false
                }
            }
        }
    }
}

private extension Chain {
    /// What the line gives a value to: `x`, `P(A)`.
    var chainName: Expr? {
        guard let left = left?.expr else { return nil }
        if case .apply = left { return left }
        return left.name == nil ? nil : left
    }
}
