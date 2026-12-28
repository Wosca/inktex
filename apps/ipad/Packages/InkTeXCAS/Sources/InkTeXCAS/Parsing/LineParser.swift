import Foundation

/// Reads one written line: claims in order, joined by arrows.
struct LineParser {
    let context: NameContext
    let reading: Reading
    private var seen: Reading = []
    private var number: Int?
    /// Whether `(2, 4)` is an interval because the line is about sets.
    private var areSets = false

    static func parse(_ latex: String, context: NameContext = .init(), reading: Reading = []) throws -> Line {
        guard let raw = Lexer.raw(latex) else { throw ParseFailure.incomplete }
        var notation = Notation(context: context, reading: reading)
        let tokens = Verdicts.plain(notation.plain(Verdicts.withSides(raw)))
        var line: Line
        do { line = try parse(tokens, context: context, reading: reading) } catch ParseFailure.remark(let isLabel) { throw ParseFailure.remark(isLabel: isLabel || notation.isLabelled) }
        if notation.isLabelled, !line.steps.isEmpty { line.steps[0].isLabelled = true }
        line.ambiguities.formUnion(notation.seen)
        line.hasDecimalComma = notation.hasDecimalComma
        line.hasStar = latex.contains("*") || latex.contains("\\ast") || latex.contains("\\star")
        return line
    }

    static func parse(_ tokens: [String], context: NameContext, reading: Reading) throws -> Line {
        if Tables.isPossible(tokens), let tables = Tables.parse(tokens, context: context, reading: reading) {
            // `A = ...` is a definition as well.
            let isPlain = !tables.contains { $0.join == .arrow }
            var line = isPlain ? try? steps(tokens, context: context, reading: reading) : nil
            if !isPlain, let name = tables[0].name { line = Line(steps: [Step(claim: .chain(Chain(.variable(name), .equal, tables[0].matrix)))]) }
            var result = line ?? Line(steps: [])
            result.tables = tables
            return result
        }
        return try steps(tokens, context: context, reading: reading)
    }

    /// `t` in `y' = 2y+t` and `s'' = 6t-4`, or `u` in `y' = 3u^{2}-4u`: the one letter that can be what the function depends on.
    private static func openVariable(_ tokens: [String], _ context: NameContext) -> String? {
        guard context.independent.isEmpty, !context.dependent.isEmpty, !tokens.contains("x"), !tokens.contains("d"), tokens.contains("\\prime") else { return nil }
        let names = Set(tokens).intersection(Expr.variables).subtracting(context.dependent)
        guard names.count == 1, let name = names.first, context.functions[name] == nil else { return nil }
        if name == "t", context.dependent.contains("y") { return name }
        let primed = Set(tokens.indices.dropFirst().filter { tokens[$0] == "\\prime" }.compactMap { at in tokens[..<at].last { $0 != "\\prime" && $0 != "^" && $0 != "{" } })
        guard primed.allSatisfy({ context.functions[$0] == nil && ExpressionParser.isName($0) }) else { return nil }
        if Expr.times.contains(name) { return name }
        // y' = z may be the first half of a system, y' = 3z^{2} and y' = \frac{y}{z} are not.
        return tokens.indices.dropFirst(3).contains { i in
            guard tokens[i] == name else { return false }
            return i + 1 < tokens.count && (tokens[i + 1] == "^" || tokens[i + 1] == "}" && tokens[i - 1] == "{" && tokens[i - 2] == "}") || ExpressionParser.isNumber(tokens[i - 1]) || ["\\sin", "\\cos", "\\ln"].contains(tokens[i - 1])
        } ? name : nil
    }

    private static func steps(_ tokens: [String], context: NameContext, reading: Reading) throws -> Line {
        var context = context
        let named = Remarks.paired(Words.withoutCounted(OtherNotations.plain(tokens, context))), name = LetteredEquations.name(named, context.equations) ?? Labels.equation(named)
        let plain = withoutFormNames(Points.normal(Labels.trimmed(LetteredEquations.plain(named, context.equations))))
        if let parts = SeriesVerdict.apart(plain) { return try line(parts, context, reading) }
        if Labels.isNote(plain, hasEquation: context.hasEquation) || Labels.isRowOperation(plain) || Labels.isAside(plain, hasEquation: context.hasEquation) { return Line(steps: []) }
        var reader = UnitReader(intervals(primed(try spaced(plain), context)), context, reading)
        var seenRates: Reading = []
        let rates = RatesOfFormulas(reader.read(), context, reading, &seenRates), tokens = rates.tokens
        // `y[n] = ...` is a function of whole numbers, and so is every other letter with square brackets behind it.
        if tokens.count > 4, tokens[1] == "[", ExpressionParser.isName(tokens[0]), let end = tokens.firstIndex(of: "]"), end + 1 < tokens.count, Relation(rawValue: tokens[end + 1]) != nil { context.hasIndexBrackets = true }
        // H(0) = H(1) = 0: values of one function
        if tokens.count > 5, tokens[1] == "(", tokens[3] == ")", Relation(rawValue: tokens[4]) != nil, ExpressionParser.isName(tokens[0]), context.functions[tokens[0]] == nil, tokens[5...].indices.dropLast().contains(where: { tokens[$0] == tokens[0] && tokens[$0 + 1] == "(" }),
           ExpressionParser.isNumber(tokens[2]) || ExpressionParser.isName(tokens[2]) { context.functions[tokens[0]] = "x" }
        // y' = 2x, y(0) = 3
        for i in tokens.indices.dropLast() where ExpressionParser.isName(tokens[i]) {
            if tokens[i + 1] == "\\prime" || tokens[i + 1] == "^" && tokens[(i + 2)...].prefix(2).contains("\\prime") || i > 2 && tokens[i - 1] == "d" && tokens[i - 2] == "{" && tokens[i - 3] == "\\frac" { context.dependent.insert(tokens[i]) }
        }
        // f'(g(x)): so f(g(x)) on the same line is no product.
        for i in tokens.indices.dropLast(2) where ExpressionParser.defaultFunctions.contains(tokens[i]) && context.dependent.contains(tokens[i]) && context.functions[tokens[i]] == nil {
            let rest = tokens[(i + 1)...].drop { ["\\prime", "^", "{", "}"].contains($0) }
            if rest.startIndex > i + 1, rest.first == "(", tokens[i + 1] == "\\prime" || tokens[(i + 1)..<rest.startIndex].contains("\\prime") { context.functions[tokens[i]] = context.independent.first ?? "x" }
        }
        // F(b)-F(a): two values of one function
        for name in ExpressionParser.defaultFunctions where context.functions[name] == nil && !context.variables.contains(name) {
            let places = tokens.indices.dropLast(3).filter { tokens[$0] == name && tokens[$0 + 1] == "(" && tokens[$0 + 3] == ")" && (ExpressionParser.isLetter(tokens[$0 + 2]) || ExpressionParser.isNumber(tokens[$0 + 2])) }
            // \int f(x)\,dx
            let isIntegrated = tokens.contains("\\int") && places.contains { at in zip(tokens, tokens.dropFirst()).contains { $0 == ("d", tokens[at + 2]) } }
            if isIntegrated || Set(places.map { tokens[$0 + 2] }).count > 1, tokens.filter({ $0 == name }).count == places.count { context.functions[name] = "x" }
        }
        // \frac{d}{dt}(e^{-At}x(t))
        for i in tokens.indices.dropLast(3) where tokens[i] == "{" && tokens[i + 1] == "d" && tokens[i + 3] == "}" && ExpressionParser.isName(tokens[i + 2]) { context.independent.insert(tokens[i + 2]) }
        if tokens.contains("\\dot") || tokens.contains("\\ddot") { context.independent.insert("t") } else if let name = openVariable(tokens, context) { context.independent.insert(name) }
        let changing = Set(tokens.indices.dropLast().filter { tokens[$0] == "d" }.map { tokens[$0 + 1] })
        context.hasDifferentials = changing.count > 1 && changing.allSatisfy(ExpressionParser.isName) && tokens.last != "d"
        context.isGradient = tokens.first == "\\nabla"
        context.hasImaginary = context.hasImaginary || ExpressionParser.hasPairWithImaginary(tokens)
        context.hasEngineersUnit = !tokens.contains("i") && zip(tokens, tokens.dropFirst()).contains { $0 == ("j", "\\omega") }
        context.hasVectors = tokens.contains { $0 == "\\nabla" || $0.hasPrefix("\\vec{") }
        if OrdinaryLetters.isLength(tokens, context) { context.variables.insert("e") } else if ["\\lim", "\\ln", "\\exp"].contains(where: tokens.contains) || !context.variables.contains("e") && zip(tokens, tokens.dropFirst()).contains(where: { $0 == ("e", "^") }) { context.hasEuler = true }
        // `i = 5` and `L\frac{di}{dt}` make it a letter like any other.
        if tokens.count > 2, tokens[0] == "i" && tokens[1] == "=" || changing.isSuperset(of: ["i", "t"]) || !context.hasImaginary && ExpressionParser.isSolvedForI(tokens) { context.variables.insert("i") }
        if OrdinaryLetters.isRate(tokens, context) { context.variables.insert("i") }
        // So does `e = 1.6`, but not `e = 2.718`.
        if tokens.count > 2, tokens[0] == "e", tokens[1] == "=", !context.hasEuler, ExpressionParser.isNumber(tokens[2]) || ["-", "\\frac", "\\sqrt"].contains(tokens[2]), !tokens[2].hasPrefix("2.7") { context.variables.insert("e") }
        // V = IR, P = UI: next to these letters it is a current, not the unit matrix.
        if tokens.contains("I"), !tokens.contains("T"), ["VR", "UR", "PV", "PU", "VZ", "UZ", "ER"].contains(where: { $0.allSatisfy { tokens.contains(String($0)) } }) { context.variables.insert("I") }
        if !context.hasColumns, Notation.hasColumns(tokens) { context.hasColumns = true }
        context.hasOnlyColumns = context.hasColumns && Notation.hasOnlyColumns(tokens)
        if !context.hasLetters, tokens.contains(where: ExpressionParser.isName) { context.hasLetters = true }
        var parser = LineParser(context: context, reading: reading)
        var steps = try parser.rows(Words.found(in: tokens))
        guard !steps.isEmpty else { throw ParseFailure.incomplete }
        if let modulus = steps.flatMap(\.claim.moduli).first, steps.flatMap(\.claim.moduli).allSatisfy({ $0 == modulus }) { steps.indices.forEach { steps[$0].claim = steps[$0].claim.filled(with: modulus) } }
        // Between du and dx there is no doubt about the d.
        if parser.seen.contains(.dIsVariable), steps.contains(where: { step in step.claim.variables.filter(Expr.isDifferential).count > 1 || step.claim.exprs.contains { $0.name.map(Expr.isDifferential) == true } }) { parser.seen.remove(.dIsVariable) }
        steps[0].name = name
        var line = Line(steps: steps, number: parser.number), seen = parser.seen
        if !reader.found.units.isEmpty { line.resolveUnits(reader.found, context.units, reading, seen: &seen) }
        if reader.found.hasPlain { seen.insert(.unitIsProduct) }
        if reader.found.hasDoubtful { seen.insert(.letterIsUnit) }
        line.ambiguities = seen.union(seenRates)
        line.rateNote = rates.note
        return line
    }

    /// `\lim_{x\to 0}\frac{\sin x}{x} = \frac{0}{0}\text{ undefined}`: the word is about this form, not about the limit.
    private static func withoutFormNames(_ tokens: [String]) -> [String] {
        guard let last = tokens.last, verdict([last]) == .undefined, !last.contains("xist"), tokens.first == "=" || tokens.contains("\\lim"), case let rest = Array(tokens.dropLast(tokens.dropLast().last == "," ? 2 : 1)), rest.suffix(7) == ["\\frac", "{", "0", "}", "{", "0", "}"] else { return tokens }
        return rest
    }

    /// `\sum\frac{1}{n}\text{ diverges, }p = 1`: the words are a step of their own between the other two.
    private static func line(_ parts: (before: [String], verdict: SeriesVerdict, after: [String]), _ context: NameContext, _ reading: Reading) throws -> Line {
        var line = Line(steps: [])
        if !parts.before.isEmpty { do { line = try steps(parts.before, context: context, reading: reading) } catch ParseFailure.remark {} }
        var step = Step(claim: .undefined)
        step.verdict = parts.verdict
        guard !parts.after.isEmpty, let rest = try? steps(parts.after, context: context, reading: reading) else {
            line.steps.append(step)
            return line
        }
        if parts.verdict.hasValue, rest.steps.count == 1, let chain = rest.steps[0].claim.chain, chain.sides.count == 1 {
            step.claim = .chain(Chain([nil] + chain.sides, [.equal]))
            line.steps.append(step)
        } else { line.steps += [step] + rest.steps }
        line.ambiguities.formUnion(rest.ambiguities)
        return line
    }

    init(context: NameContext, reading: Reading) { (self.context, self.reading) = (context, reading) }

    /// Notes a choice and tells which way it goes.
    mutating func choose(_ choice: Reading) -> Bool {
        seen.insert(choice)
        return reading.contains(choice)
    }

    /// `\int f(x')\,dx'`: the prime makes another letter, not a derivative.
    private static func primed(_ tokens: [String], _ context: NameContext) -> [String] {
        func length(_ at: Int) -> Int? {
            if at < tokens.count, tokens[at] == "\\prime" { return 1 }
            if at + 3 < tokens.count, tokens[at] == "^", tokens[at + 1] == "{", tokens[at + 2] == "\\prime", tokens[at + 3] == "}" { return 4 }
            return at + 1 < tokens.count && tokens[at] == "^" && tokens[at + 1] == "\\prime" ? 2 : nil
        }
        /// A letter with a prime and without brackets behind it
        func isMarked(_ i: Int) -> Bool { length(i + 1).map { i + 1 + $0 >= tokens.count || tokens[i + 1 + $0] != "(" } == true }
        // \alpha' = 180^{\circ}-30^{\circ} is another angle.
        let isAngle = (tokens.contains("\\circ") || tokens.contains("\\degree")) && tokens.indices.contains { ["\\alpha", "\\beta", "\\gamma", "\\delta", "\\epsilon", "\\theta", "\\phi"].contains(tokens[$0]) && isMarked($0) }
        // x' = \gamma(x-vt), t' = ...: no derivative, for nothing is differentiated by itself. After t = \frac{y}{x} it is one.
        if isAngle || (!context.dependent.contains("t") || context.dependent.contains { $0.hasPrefix("\\primed") }) && tokens.indices.first(where: { tokens[$0] == "t" && ($0 == 0 || tokens[$0 - 1] != "d") && length($0 + 1) != nil }).map(isMarked) == true {
            var result: [String] = [], i = 0
            while i < tokens.count {
                if ExpressionParser.isName(tokens[i]), let n = length(i + 1) { result.append("\\primed{\(tokens[i])}"); i += 1 + n } else { result.append(tokens[i]); i += 1 }
            }
            return result
        }
        guard tokens.contains("\\int"), let d = tokens.indices.dropLast(2).first(where: { i in tokens[i] == "d" && ExpressionParser.isName(tokens[i + 1]) && length(i + 2).map { n in i + 2 + n >= tokens.count || tokens[i + 2 + n] != "(" } == true }) else { return tokens }
        let name = tokens[d + 1]
        var result: [String] = [], i = 0
        while i < tokens.count {
            if tokens[i] == name, let n = length(i + 1) {
                result.append("\\primed{\(name)}")
                i += 1 + n
            } else {
                result.append(tokens[i])
                i += 1
            }
        }
        return result
    }

    /// A wide space between two statements parts them like a comma: `X(z) = \frac{1}{1-z} \quad |z| < 1`.
    /// Before an operation it stays: `2x+3 = 11 \quad -3`.
    /// Between two values it parts them as well: `x = 60^{\circ} \quad 240^{\circ}`, `x = 5 \quad -1`.
    private static func spaced(_ tokens: [String]) throws -> [String] {
        guard tokens.contains("\\quad") else { return tokens }
        func isStatement(_ part: ArraySlice<String>) -> Bool { part.contains { Relation(rawValue: $0) != nil || $0 == "\\in" || arrows.contains($0) } }
        let parts = split(tokens, at: ["\\quad"]).map(\.tokens), areValues = parts.count > 1 && isValue(Array(parts[0].drop { arrows.contains($0) })) && parts.dropFirst().allSatisfy(isPlainValue)
        var result: [String] = [], depth = 0, start = 0
        for (i, token) in tokens.enumerated() {
            if ExpressionParser.opening.contains(token) || token.hasPrefix("\\begin{") { depth += 1 }
            if ExpressionParser.closing.contains(token) || token.hasPrefix("\\end{") { depth -= 1 }
            guard token == "\\quad" else { result.append(token); continue }
            // [b \quad Ab] puts columns side by side.
            if depth > 0, result.contains("[") { throw ParseFailure.unsupported }
            let rest = tokens[(i + 1)...], end = rest.firstIndex { $0 == "\\quad" || arrows.contains($0) } ?? tokens.count
            if areValues { result.append(","); continue }
            if depth == 0, isStatement(tokens[start..<i]), !isStatement(tokens[(i + 1)..<end]), let next = rest.first, case let sign = ["(", "["].contains(next) ? rest.dropFirst().first ?? "" : next, ["+", "-", "\\cdot", "\\times", "\\div", ":", "/"].contains(sign), let last = result.last, last != "|", last != "\\|" {
                result.append(token)
                continue
            }
            if depth == 0, isStatement(tokens[start..<i]), isStatement(tokens[(i + 1)..<end]), let last = result.last, last != ",", last != ";", !arrows.contains(last), let next = rest.first, next != ",", !arrows.contains(next), next.first != "\"" {
                result.append(",")
                start = i + 1
            }
        }
        return result
    }

    /// `-1`, `240^{\circ}` or `\frac{\pi}{3}`: a value, not a label and not what is done next. A lone `5` could be anything.
    private static func isPlainValue(_ tokens: [String]) -> Bool {
        let signs: Set<String> = ["{", "}", "^", "\\circ", "\\frac", "\\sqrt", "\\pi", "-", "+", "i"]
        return tokens.first != "+" && tokens.allSatisfy { signs.contains($0) || ExpressionParser.isNumber($0) } && tokens.contains(where: ExpressionParser.isNumber) && tokens.contains(where: signs.contains)
    }

    /// `\text{when }x = 3: y = 2\cdot 3+5 = 11` for the same with a comma
    private static func withColon(_ tokens: [String]) -> [String] {
        guard tokens.count > 6, ["\"when", "\"for", "\"if", "\"at", "\"where"].contains(tokens[0]), ExpressionParser.isName(tokens[1]), tokens[2] == "=", let end = tokens.firstIndex(of: ","), end > 3, tokens[3..<end].allSatisfy({ ExpressionParser.isNumber($0) || ["-", "\\frac", "{", "}"].contains($0) }), tokens[(end + 1)...].contains("="), !tokens[(end + 1)...].contains(","), !tokens.contains(":") else { return tokens }
        return tokens[1..<end] + [":"] + tokens[(end + 1)...]
    }

    // MARK: Rows and arrows

    private static let layouts: Set<String> = ["aligned", "align", "alignedat", "gathered", "gather", "split", "eqnarray", "array", "equation"]
    private static let arrows: Set<String> = ["\\Rightarrow", "\\Leftrightarrow", "\\therefore", "\\rightarrow", "\\because", "\\leftrightarrow", "\\vdash", "\\models", listed]

    private mutating func rows(_ tokens: [String]) throws -> [Step] {
        guard !tokens.isEmpty else { throw ParseFailure.incomplete }
        let tokens = Self.withColon(Self.braced(Remarks.overReals(tokens)))
        // A layout around the whole line, or plain line breaks: rows are steps.
        if let name = Self.environment(tokens[0], "\\begin{"), Self.layouts.contains(name), tokens.last == "\\end{\(name)}", tokens.count > 2,
           name != "array" || tokens.contains(where: { Relation(rawValue: $0) != nil }) {
            return try steps(ofRows: Array(tokens[1..<(tokens.count - 1)]))
        }
        if Self.split(tokens, at: ["\\\\"]).count > 1 { return try steps(ofRows: tokens) }
        if let system = try systems(tokens) { return [Step(claim: system, latex: Lexer.latex(tokens))] }

        var result: [Step] = [], isDerived = false
        let sets = tokens.contains(where: Self.arrows.contains) ? nil : SetNames.apart(tokens)
        areSets = sets != nil
        defer { areSets = false }
        let pieces = Self.split(sets ?? solved(spread(concluded(tokens))), at: Self.arrows, words: Words.conclusions)
        for piece in pieces {
            let isThin = piece.separator == "\\rightarrow" || piece.separator == "\\leftrightarrow"
            // `x \rightarrow 2` is where something goes, not a conclusion.
            if isThin {
                let isStep = piece.tokens.contains { Relation(rawValue: $0) != nil || $0 == "\\in" } || piece.tokens.first == "\\{" || piece.tokens.count == 1 && piece.tokens[0].first == "\"" || result.last?.claim.contains(where: \.isMatrixLike) == true
                    || result.last?.claim.chain?.sides.count == 1 && result.last?.claim.exprs.first?.name == nil
                // |x-x_{n}| \rightarrow 0
                let isGoal = piece.tokens.count <= 2 && (ExpressionParser.isNumber(piece.tokens.last ?? "") || piece.tokens.last == "\\infty")
                guard isStep, !isGoal else { throw ParseFailure.unsupported }
            }
            // \rightarrow 3x = 15 in front of a line is hardly more than a bullet.
            if piece.separator != nil, !isThin || !result.isEmpty { isDerived = true }
            // (1)+(2) \Rightarrow 2x = 6
            if piece.tokens.isEmpty || Labels.isNote(piece.tokens, hasEquation: context.hasEquation) { continue }
            if result.isEmpty, pieces.count > 1, context.hasEquation, Labels.isName(piece.tokens) { continue }
            var step = try systems(piece.tokens).map { Step(claim: $0, latex: Lexer.latex(piece.tokens)) } ?? self.step(piece.tokens)
            step.isDerived = step.isDerived || isDerived
            step.isListed = piece.separator == Self.listed
            step.isLoose = isThin && !result.isEmpty
            step.isEquivalent = piece.separator == "\\Leftrightarrow"
            // f(x) = \sqrt{x-3}, D_{f} = [3, \infty)
            if case .all(let all) = step.claim, let last = all.last, DomainNames.isDomain(last), all.dropLast().allSatisfy({ $0.chain?.isEquation == true }) {
                var first = step
                first.claim = all.count == 2 ? all[0] : .all(Array(all.dropLast()))
                result.append(first)
                step.claim = last
            }
            result.append(step)
        }
        if sets != nil, !result.isEmpty { result[result.count - 1].joined = SetNames.joined(tokens) }
        return result
    }

    /// `x^{2} = -4 \text{ no solution}`: the verdict is a step of its own.
    private func concluded(_ whole: [String]) -> [String] {
        // \therefore x = -2 \text{ no solution}
        if let first = whole.first, Self.arrows.contains(first) { return [first] + concluded(Array(whole.dropFirst())) }
        let tokens = whole
        guard tokens.count > 3, let last = tokens.last, last.first == "\"", let verdict = Words.verdict(String(last.dropFirst())), verdict == .allReals || !Self.isValue(tokens), case let before = tokens[tokens.count - 2], Relation(rawValue: before) == nil, before.first != "\"", !Self.arrows.contains(before),
              tokens.contains(where: { Relation(rawValue: $0) != nil }), !tokens.contains("\\vee"), !tokens.contains(where: { $0.first == "\"" && Words.or.contains(String($0.dropFirst())) }) else { return tokens }
        return tokens.dropLast() + ["\\Rightarrow", last]
    }

    /// `x = 2` and `x < 3` in front of `\text{undefined}`: the word is about what stands above. `x_{2} = -2 \text{ is no solution}` throws out a value.
    private static func isValue(_ tokens: [String]) -> Bool {
        guard let part = split(tokens, at: [",", ";", "\\vee"], words: Words.or.union(Words.and)).map(\.tokens).last(where: { $0.contains { $0.first != "\"" } }), let relation = part.firstIndex(where: { Relation(rawValue: $0) != nil }) else { return false }
        return ExpressionParser.isName(part[0]) && (relation == 1 || relation < 7 && part[1] == "_") && !part[(relation + 1)...].contains { ExpressionParser.isName($0) || Relation(rawValue: $0) != nil }
    }

    /// `x = \frac{5\pm3}{2} = 4, 1`: the two values are a step of their own.
    private func spread(_ tokens: [String]) -> [String] {
        guard tokens.contains("\\pm"), !tokens.contains(where: { Self.arrows.contains($0) }) else { return tokens }
        let sides = Self.split(tokens, at: ["=", "\\approx"]), name = sides[0].tokens
        guard sides.count > 2, let last = sides.last, let separator = last.separator, sides[sides.count - 2].tokens.contains("\\pm"), let first = name.first, ExpressionParser.isName(first), name.count == 1 || name[1] == "_" else { return tokens }
        let isSet = last.tokens.first == "\\{" && last.tokens.last == "\\}", list = isSet ? Array(last.tokens.dropFirst().dropLast()) : last.tokens
        let values = Self.split(list, at: [",", ";", "\\vee"], words: Words.or.union(Words.and))
        guard values.count == 2, values.allSatisfy({ !$0.tokens.isEmpty && !$0.tokens.contains { $0 == "\\pm" || $0 == "\\in" || Relation(rawValue: $0) != nil } }) else { return tokens }
        return tokens.dropLast(last.tokens.count + 1) + ["\\Rightarrow"] + name + [separator] + list
    }

    /// `2x = 6, x = 3`: an equation and its solution, one after the other.
    private func solved(_ tokens: [String]) -> [String] {
        if let first = tokens.first, Self.arrows.contains(first) { return [first] + solved(Array(tokens.dropFirst())) }
        guard tokens.contains(","), !tokens.contains(where: { Self.arrows.contains($0) || $0 == "\\in" || $0.first == "\"" }) else { return tokens }
        let parts = Self.split(tokens, at: [",", ";"])
        func letters(_ part: ArraySlice<String>) -> Set<String> { Set(part.filter { ExpressionParser.isName($0) && !["e", "i", "\\pi"].contains($0) }) }
        guard parts.count > 1, let name = parts[1].tokens.first, ExpressionParser.isName(name), parts.allSatisfy({ part in part.tokens.filter { Relation(rawValue: $0) != nil } == ["="] && !part.tokens.contains("\\ldots") }) else { return tokens }
        let first = parts[0].tokens
        // x = 1, x = 2 are two solutions, and f(x) = 0 has two letters.
        guard letters(first[...]) == [name], Array(first.prefix(2)) != [name, "="], Array(first.suffix(2)) != ["=", name], parts.dropFirst().allSatisfy({ $0.tokens.count > 2 && $0.tokens[0] == name && $0.tokens[1] == "=" && letters($0.tokens[2...]).isEmpty }) else { return tokens }
        return first + [Self.listed] + tokens[(first.count + 1)...]
    }

    /// Stands for the comma between an equation and its solution.
    private static let listed = "\\listed"

    private mutating func steps(ofRows tokens: [String]) throws -> [Step] {
        var result: [Step] = []
        for row in Self.split(tokens, at: ["\\\\"]) {
            var tokens = row.tokens.filter { $0 != "&" }
            if tokens.isEmpty { continue }
            // x-2 = 0 & x-3 = 0: the cases stand next to each other.
            let cells = Self.split(row.tokens, at: ["&"]).map(\.tokens).filter { !$0.isEmpty }
            if cells.count > 1, cells.allSatisfy({ cell in cell.dropFirst().dropLast().contains { Relation(rawValue: $0) != nil } }) { tokens = Array(cells.joined(separator: [";"])) }
            result += try rows(tokens)
        }
        return result
    }

    private static func environment(_ token: String, _ prefix: String) -> String? {
        token.hasPrefix(prefix) ? String(token.dropFirst(prefix.count).dropLast()) : nil
    }

    /// `\left\{\begin{array}{l}...\end{array}\right.` between arrows, written as `\begin{cases}...\end{cases}`: no closing brace follows, so that the next arrow is no longer inside.
    private static func braced(_ tokens: [String]) -> [String] {
        func parts(_ token: String) -> Bool { arrows.contains(token) || token == "\\vee" || token.first == "\"" && Words.or.contains(String(token.dropFirst())) }
        guard tokens.contains(where: parts), !tokens.contains("\\}") else { return tokens }
        var result: [String] = [], isOpen = false
        for (i, token) in tokens.enumerated() {
            if token == "\\{", i + 1 < tokens.count, tokens[i + 1] == "\\begin{array}", i == 0 || parts(tokens[i - 1]) { isOpen = true; continue }
            guard isOpen else { result.append(token); continue }
            result.append(token.replacingOccurrences(of: "{array}", with: "{cases}"))
            if token == "\\end{array}" { isOpen = false }
        }
        return result
    }

    /// One system, or several with "or" between them: `\begin{cases}x = 2\\y = 3\end{cases}\text{ or }\begin{cases}x = 3\\y = 2\end{cases}`
    private mutating func systems(_ tokens: [String]) throws -> Claim? {
        let parts = Self.split(tokens, at: ["\\vee"], words: Words.or).map(\.tokens)
        guard parts.count > 1 else { return try system(tokens).map { .all($0) } }
        guard parts.allSatisfy({ $0.first == "\\begin{cases}" }) else { return nil }
        let all = try parts.compactMap { try system($0) }
        return all.count == parts.count ? .any(all.map { .all($0) }) : nil
    }

    /// `\begin{cases}...\end{cases}` with a relation in every row, or an open brace before an array.
    private mutating func system(_ tokens: [String]) throws -> [Claim]? {
        var inner = tokens[...]
        if inner.first == "\\{", let second = inner.dropFirst().first, Self.environment(second, "\\begin{") != nil, !inner.contains("\\}") { inner.removeFirst() }
        // Two systems with an arrow between them end twice.
        guard let first = inner.first, let name = Self.environment(first, "\\begin{"), inner.firstIndex(of: "\\end{\(name)}") == inner.indices.last, name == "cases" || inner.startIndex > 0 else { return nil }
        let rows = Self.split(Array(inner.dropFirst().dropLast()), at: ["\\\\"]).map(\.tokens).filter { !$0.isEmpty }
        guard !rows.isEmpty, rows.allSatisfy({ $0.contains { Relation(rawValue: $0) != nil } }) else { return nil }
        return try rows.map { try step($0.filter { $0 != "&" }).claim }
    }

    // MARK: Steps

    /// `F(1)` at the end of `F(3)-F(1)` is a value and no `F` with the number of the equation.
    private static func endsInValue(_ tokens: [String]) -> Bool {
        let before = tokens.dropLast(3)
        guard let at = before.lastIndex(where: { !["'", "^", "{", "}", "\\prime"].contains($0) }), ExpressionParser.isName(before[at]) else { return false }
        let name = before[at...]
        return (0..<at).contains { i in tokens[i + name.count] == "(" && tokens[i..<(i + name.count)] == name }
    }

    private mutating func step(_ tokens: [String]) throws -> Step {
        var tokens = RegionIntegrals.opened(RangeNames.normal(DomainNames.normal(Remarks.described(Remarks.opened(tokens)), context), context)), step = Step(claim: .noSolution)
        let words = tokens.filter { $0.first == "\"" }.map { String($0.dropFirst()) }
        step.isPositive = Remarks.wantsPositive(words, beside: tokens)
        step.isPicked = words.contains(where: Remarks.picks)
        // `\text{rejected}` on its own
        if tokens.count == words.count, words.contains(where: { Remarks.namesSign($0) || Remarks.refuses($0) }), Words.verdict(words.joined()) == nil, Words.verdict(words.joined(separator: " ")) == nil {
            step.isRefusal = true
            return step
        }
        step.count = words.lazyCompactMap(RootCount.init).first
        if step.count != nil, tokens.count == words.count {
            step.isCountOnly = true
            return step
        }
        let isNamedCase = try takeFront(&tokens, &step)
        try takeBack(&tokens, &step)
        if tokens.count == 5, tokens[1] == "=", tokens[3] == "/", ExpressionParser.isLetter(tokens[0]), Int(tokens[2]) != nil, Int(tokens[4]) != nil, choose(.slashIsOr) { tokens[3] = "," }
        if let start = Labels.suffix(tokens, hasNumbers: context.number > 0) {
            seen.insert(.labelAtEnd)
            if reading.contains(.labelAtEnd) { tokens.removeSubrange(start...) }
        } else if let label = Labels.number(atEnd: tokens), !Self.endsInValue(tokens) {
            let isDotted = tokens[label.start - 1] == "\\ldots", isNext = label.isPlain && Set(tokens[..<label.start].filter(ExpressionParser.isName)).count > 1 && isNextNumber(label.number)
            // F = 2(3) is a product unless equations have numbers here.
            let isProduct = !isDotted && !isNext && context.number == 0 && ExpressionParser.isNumber(tokens[label.start - 1]) && ExpressionParser.isNumber(tokens[label.start + 1]) && label.number != 1
            if !isNext, !isProduct { seen.insert(.labelAtEnd) }
            if isDotted || isNext || !isProduct && reading.contains(.labelAtEnd) { tokens.removeSubrange((isDotted ? label.start - 1 : label.start)...) }
        }
        if tokens.count > 4, tokens[0] == "(", tokens[2] == ")", ExpressionParser.isLetter(tokens[1]) || ExpressionParser.isNumber(tokens[1]) {
            let isNext = isNextNumber(Int(small: tokens[1])) && (ExpressionParser.isName(tokens[3]) || ExpressionParser.isNumber(tokens[3]) || tokens[3] == "-")
            if !isNext { seen.insert(.labelAtStart) }
            if isNext || reading.contains(.labelAtStart) {
                tokens.removeFirst(3)
                step.isLabelled = step.isLabelled || !isNext
            }
        }
        // 3.14 (2 d.p.)
        if tokens.count > 5, case let end = Array(tokens.suffix(5)), end[0] == "(", ExpressionParser.isNumber(end[1]), end[4] == ")", ["dp", "sf", "DP", "SF"].contains(end[2] + end[3]) { tokens.removeLast(5) }
        guard !tokens.isEmpty else { throw ParseFailure.remark(isLabel: step.isLabelled) }
        if !Self.isWithoutValue(tokens), let (kept, refused) = Remarks.sorted(tokens) {
            step.refused = try refused.map { try claim($0).0 }
            if kept.isEmpty, let only = step.refused.first {
                (step.claim, step.isRefusal) = (step.refused.count == 1 ? only : .any(step.refused), true)
                step.latex = Lexer.latex(tokens)
                return step
            }
            if !refused.isEmpty || kept.count < tokens.count { tokens = kept }
        }
        // `\text{subtract 3}`
        if tokens[0].first == "\"", !tokens.contains(where: { Relation(rawValue: $0) != nil || $0 == "\\in" }), Self.verdict(tokens) == nil, DomainNames.exceptions(tokens) == nil { throw ParseFailure.remark(isLabel: step.isLabelled) }
        // `0 \leq t < 1: y(t) = ...` holds for these values only. In `x = 15:3 = 5` the colon divides.
        var before: [Claim] = []
        if tokens.contains(":"), let kept = withoutHeading(tokens) { tokens = kept }
        let parts = Self.split(tokens, at: [":"])
        if parts.count == 2, parts.allSatisfy({ $0.tokens.contains { Relation(rawValue: $0) != nil } }), !divides(parts[0].tokens, parts[1].tokens) {
            before = [try claim(parts[0].tokens).0]
            tokens = parts[1].tokens
        } else if parts.count == 2, Self.isValue(parts[0].tokens, for: parts[1].tokens) {
            before = [try claim(parts[0].tokens).0]
            tokens = parts[1].tokens
        } else if parts.count == 2, let point = point(parts[0].tokens) {
            before = [point]
            tokens = parts[1].tokens
        }
        step.latex = Lexer.latex(tokens)
        (step.claim, step.conditions) = try claim(tokens)
        if let asked = step.asked, case .chain(let chain) = step.claim, chain.sides.count == 1, let e = chain.sides[0]?.expr, !e.usesCalculus, let x = e.variables.contains("x") ? "x" : e.variables.count == 1 ? e.variables.first : nil {
            // `\text{Differentiate }x^{3}` is \frac{d}{dx}x^{3}.
            step.claim = .chain(Chain([Side(asked == .derivative ? .derivative(e, by: x, order: 1) : .integral(e, by: x, from: nil, to: nil))], []))
        }
        step.conditions += before
        // \text{for }x = 3, y = 7
        if step.isCase, case .all(let all) = step.claim, all.allSatisfy({ $0.chain?.solvedName != nil }) { (step.claim, step.conditions) = (all[all.count - 1], all.dropLast() + step.conditions) }
        // \text{for }x = 2, 3x+1 = 7
        if step.isCase, case .all(let all) = step.claim, let last = all.last, !last.variables.isEmpty, all.dropLast().allSatisfy({ $0.chain?.solvedName != nil && $0.chain?.right?.expr.variables.isEmpty == true }),
           last.variables.isSubset(of: all.dropLast().compactMap { $0.chain?.solvedName }) { (step.claim, step.conditions) = (last, all.dropLast() + step.conditions) }
        step.isNamedCase = isNamedCase
        if step.isCase, step.claim.isBound { step.isDerived = false } else { step.isCase = isNamedCase }
        return step
    }

    /// Whether equations are numbered here and this is the next number: `(2)` after a line with `(1)`.
    private mutating func isNextNumber(_ n: Int?) -> Bool {
        guard let n, n == 1 || n == context.number + 1 else { return false }
        number = n
        return true
    }

    /// What names a case: `1:`, `II)`, `a)`, or only a number.
    static func caseLength(_ tokens: [String]) -> Int {
        let length = tokens.prefix(4).prefix { ExpressionParser.isNumber($0) || ["I", "V", "i", "v", "a", "b", "c", "A", "B", "C"].contains($0) }.count
        if length < tokens.count, [":", ")"].contains(tokens[length]) { return length + 1 }
        return tokens.first.map(ExpressionParser.isNumber) == true ? 1 : 0
    }

    /// `D: x \neq 2` and `L: x > 3`
    static func setLabel(_ tokens: [String]) -> (length: Int, isDomain: Bool)? {
        guard let end = tokens.prefix(6).firstIndex(of: ":"), end > 0, end == 1 || tokens[1] == "_", let first = tokens.first else { return nil }
        if ["D", "\\mathbb{D}", "\\mathcal{D}"].contains(first) { return (end + 1, true) }
        return ["L", "S", "\\mathbb{L}"].contains(first) && end == 1 ? (2, false) : nil
    }

    /// `(3, 4):` or `P(3|4):` in front of `y' = -\frac{3}{4}`
    private mutating func point(_ part: [String]) -> Claim? {
        let tokens = part.filter { $0.first != "\"" }, start = tokens.first?.count == 1 && tokens.first?.first?.isUppercase == true ? 1 : 0
        guard tokens.count > start + 4, tokens.count < 24, tokens[start] == "(", tokens.last == ")", !tokens[start...].contains(where: ExpressionParser.isName) else { return nil }
        return (try? claim(tokens).0).flatMap { $0.point == nil ? nil : $0 }
    }

    /// `x < 0:` in front of `|x|`, `x = 3:` in front of `2x+1`
    private static func isValue(_ part: [String], for rest: [String]) -> Bool {
        guard part.count > 2, ExpressionParser.isName(part[0]), Relation(rawValue: part[1]) != nil, !part[2...].contains(part[0]) else { return false }
        return rest.contains(part[0]) && !rest.contains { Relation(rawValue: $0) != nil }
    }

    /// Whether a colon between two parts with an equals sign means "divided by".
    private mutating func divides(_ a: [String], _ b: [String]) -> Bool {
        // 3\cdot 5 = 15, 8:4 = 2: the colon belongs to the second calculation.
        if case let end = a[((a.lastIndex { $0 == "," || $0 == ";" } ?? -1) + 1)...], end.count < a.count, !end.isEmpty, !end.contains(where: { Relation(rawValue: $0) != nil }), !(a + b).contains(where: ExpressionParser.isName) { return true }
        // v = 10\text{ m}:2\text{ s} = 5\text{ m/s}
        if a.contains("="), a.last.map(UnitReader.isUnit) == true, b.count > 1, ExpressionParser.isNumber(b[0]), UnitReader.isUnit(b[1]) || b[1] == "=" { return true }
        // m = (7+3):(4-2) = 2
        if b.first == "(", a.last == ")", a.contains("="), b.contains("="), let at = a.firstIndex(of: "="), a.dropFirst(at + 1).first == "(", !(a[at...] + b).contains(where: ExpressionParser.isName) { return true }
        guard let first = b.first, let last = a.last, a.contains("="), !(a + b).contains(where: { Relation(rawValue: $0)?.isInequality == true }), !ExpressionParser.isName(first), ExpressionParser.isNumber(last) || ["}", ")"].contains(last) else { return false }
        // `x = 1: 6 = 3A`, `x = 0: 0 = 0` and `x = \frac{1}{2}: 3y = 12`, but `I = 12:4 = 3\text{ A}`
        let isUnknown = ["x", "y", "z", "n", "k", "t"].contains(a[0])
        func isLetter(_ token: String) -> Bool { ExpressionParser.isName(token) || isUnknown && UnitReader.isUnit(token) }
        if a.count > 2, ExpressionParser.isName(a[0]), a[1] == "=", a[2...].allSatisfy({ ExpressionParser.isNumber($0) || ["-", "\\frac", "{", "}"].contains($0) }), first == "0" || b.contains(where: isLetter) { return false }
        // `n = 2: 3 = \frac{2\cdot 3}{2}` starts an induction. `x = 15:3 = 5` divides, `n = 0: 1 = 1` and `x = -3: 2 = -2` compare two sides.
        let isCounted = a.count == 3 && ["n", "k", "m", "N"].contains(a[0])
        func value(_ tokens: ArraySlice<String>) -> Double? { tokens.first == "-" ? value(tokens.dropFirst()).map { -$0 } : tokens.count == 1 ? Double(tokens.first!) : nil }
        if ExpressionParser.isName(a[0]), a[1] == "=", Relation(rawValue: b[1]) != nil, let p = value(a[2...]), let q = value(b[..<1]), let r = value(b[2...]), q != 0 {
            if p != q * r, abs(q) == abs(r) { return false }
            return abs((p / q).rounded() - p / q) < 1e-9 || !choose(.colonIsPunctuation)
        }
        // `x = 2: 3\cdot 2+1 = 7` puts in a value.
        return isCounted ? choose(.colonIsPunctuation) : !choose(.colonIsPunctuation)
    }

    mutating func claim(_ tokens: [String]) throws -> (Claim, [Claim]) {
        if let left = DomainNames.exceptions(tokens) { return (.solutionSet(.without(.reals, .finite(try numbers(left)))), []) }
        let alternatives = Self.split(tokens, at: ["\\vee"], words: Words.or)
        if alternatives.count > 1 {
            var claims: [Claim] = [], conditions: [[Claim]] = []
            for piece in alternatives where !piece.tokens.isEmpty {
                let (raw, bounds) = try list(piece.tokens), claim = completed(raw, after: claims.last)
                if case .any(let more) = claim { claims += more } else { claims.append(claim) }
                conditions.append(bounds)
            }
            // `\sin x = 0 \text{ or } \sin x = 1, 0 \leq x < 2\pi`: a bound at the end is for all of them.
            return (.any(claims), conditions.dropLast().allSatisfy(\.isEmpty) ? conditions.last ?? [] : [])
        }
        return try list(tokens)
    }

    /// `2` behind `x = 1` is `x = 2`.
    private func completed(_ claim: Claim, after previous: Claim?) -> Claim {
        guard case .chain(let chain) = claim, chain.sides.count == 1, let side = chain.sides[0], case .chain(let first)? = previous, first.sides.count == 2, let left = first.left, left.expr.name.map(side.expr.depends) != true,
              first.relations[0].claimsEquality || first.relations[0] == .unequal else { return claim }
        return .chain(Chain([left, side], first.relations, modulus: chain.modulus ?? first.modulus))
    }

    /// Parts between commas and "and".
    private mutating func list(_ tokens: [String]) throws -> (Claim, [Claim]) {
        var pieces = Self.split(tokens, at: [",", ";", "\\wedge", "\\forall"], words: Words.and).filter { !$0.tokens.isEmpty }
        guard !pieces.isEmpty else { throw ParseFailure.incomplete }
        // `3x = 12, x = ?`
        if pieces.count > 1, pieces[pieces.count - 1].tokens.count == 2, pieces[pieces.count - 1].tokens[1] == "=" { pieces.removeLast() }
        if pieces.count == 1 { return (try single(pieces[0].tokens), []) }
        var claims: [Claim] = [], conditions: [Claim] = []
        for piece in pieces {
            var tokens = piece.tokens
            while let first = tokens.first, first.first == "\"", Words.fillers.contains(String(first.dropFirst())) { tokens.removeFirst() }
            // a) 3+4 = 7, b) 5-9 = -4
            if !claims.isEmpty, let length = Self.labelLength(tokens) { tokens.removeFirst(length) }
            if tokens.isEmpty { continue }
            let claim = completed(try single(tokens), after: claims.last)
            let isBehindWord = piece.separator?.first == "\"" && Words.cases.contains(String(piece.separator!.dropFirst()))
            if let first = claims.first, Self.isCondition(claim), isBehindWord || !Self.isCondition(first) { conditions.append(claim) } else { claims.append(claim) }
        }
        guard let first = claims.first else { throw ParseFailure.incomplete }
        if claims.count == 1 { return (first, conditions) }
        // 2x+1 \text{ for } x = 3, \text{If } x = 3, 2x+1
        for (e, values) in [(first, claims.dropFirst()), (claims[claims.count - 1], claims.dropLast())] {
            guard let chain = e.chain, chain.sides.count == 1, chain.exprs.first?.name == nil else { continue }
            let areValues = values.allSatisfy { claim in claim.chain.map { $0.isEquation && $0.exprs[1].variables.isEmpty && $0.solvedName.map(e.variables.contains) == true } == true }
            if areValues { return (e, values + conditions) }
        }
        // `x = 1, x = 2` are alternatives, `x = 1, y = 2` belong together.
        let names = Set(claims.map { $0.chain?.left?.expr })
        let isAnd = pieces.contains { $0.separator == "\\wedge" || $0.separator.map { $0.first == "\"" } == true }
        if names.count == 1, !claims.contains(where: { $0.chain == nil || $0.chain!.sides.count == 1 || $0.contains(where: \.isMatrixNode) }), claims.allSatisfy({ $0.chain!.relations.allSatisfy(\.claimsEquality) }) { return (.any(claims), conditions) }
        if !isAnd, Self.areApart(claims) { return (.any(claims), conditions) }
        return (.all(claims), conditions)
    }

    private static func isCondition(_ claim: Claim) -> Bool {
        switch claim {
        case .chain(let chain): return !chain.relations.isEmpty && chain.relations.allSatisfy { $0 == .unequal || $0.isInequality }
        case .member(_, .integers, _), .member(_, .naturals, _), .member(_, .reals, _), .member(_, .rationals, _), .allReals: return true
        default: return false
        }
    }

    /// Whether these are inequalities or intervals of which two cannot hold together, as in `x < -3, x > 3`.
    private static func areApart(_ claims: [Claim]) -> Bool {
        func value(_ e: Expr) -> Double? {
            var env = Env()
            let value = e.variables.isEmpty ? e.lanes(&env).v[0] : .nan
            return value.isNaN ? nil : value
        }
        /// What is between two numbers, and between which.
        func range(_ claim: Claim) -> (Expr?, Double, Double)? {
            if case .solutionSet(.interval(let a, let b, _, _)) = claim, let low = value(a), let high = value(b) { return (nil, low, high) }
            if case .member(let side, .interval(let a, let b, _, _), false) = claim, let low = value(a), let high = value(b) { return (side.expr, low, high) }
            guard let chain = claim.chain, !chain.relations.isEmpty, chain.sides.count == chain.exprs.count, chain.relations.allSatisfy(\.isInequality) else { return nil }
            let isRising = chain.relations[0] == .less || chain.relations[0] == .lessOrEqual, all = isRising ? chain.exprs : chain.exprs.reversed()
            if all.count == 3, let low = value(all[0]), let high = value(all[2]) { return (all[1], low, high) }
            guard all.count == 2 else { return nil }
            if let high = value(all[1]) { return (all[0], -.infinity, high) }
            return value(all[0]).map { (all[1], $0, .infinity) }
        }
        let ranges = claims.compactMap(range)
        guard ranges.count == claims.count else { return false }
        return ranges.indices.contains { i in ranges[..<i].contains { other in (other.0 == nil || ranges[i].0 == nil || other.0 == ranges[i].0) && (other.1 >= ranges[i].2 || ranges[i].1 >= other.2) } }
    }

    // MARK: Single claims

    private mutating func single(_ tokens: [String]) throws -> Claim {
        let words = tokens.filter { $0.first == "\"" }
        if tokens.count == words.count, let verdict = Words.verdict(words.map { $0.dropFirst() }.joined()) {
            return verdict == .noSolution ? .noSolution : verdict == .allReals ? .allReals : .undefined
        }
        if Self.isWithoutValue(tokens) { return .chain(try chain(tokens.dropLast() + ["=", words[0]])) }
        if tokens == ["\\emptyset"] || tokens == ["\\{", "\\}"] { return .noSolution }
        let parts = Self.split(tokens, at: ["\\in", "\\notin", "\\ni"])
        if parts.count == 2 {
            let expr = try side(parts[0].tokens), set = try self.set(parts[1].tokens)
            return .member(expr, set, isNot: parts[1].separator == "\\notin")
        }
        let equals = Self.split(tokens, at: ["="])
        if equals.count == 2, let name = equals[0].tokens.first, ExpressionParser.isName(name), equals[0].tokens.count == 1 || equals[0].tokens[1] == "_", looksLikeSet(equals[1].tokens) || isInterval(equals[1].tokens, of: equals[0].tokens) {
            if let part = SetNames.part(equals[0].tokens) { return .member(Side(.variable(part)), try set(equals[1].tokens), isNot: false) }
            // `x = \{1, 2\}`, `S = \{1, 2\}` and `D_{f} = \mathbb{R}\setminus\{2\}`
            return .member(try side(equals[0].tokens), try set(equals[1].tokens), isNot: false)
        }
        // \mathbb{L} = \{1, 2\}, \mathbb{D}_{f} = \mathbb{R}
        if equals.count == 2, let name = equals[0].tokens.first, ["\\mathbb{L}", "\\mathbb{S}", "\\mathbb{D}", "\\mathcal{D}"].contains(name), equals[0].tokens.count == 1 || equals[0].tokens[1] == "_" {
            let set = try self.set(equals[1].tokens)
            if let part = SetNames.part(equals[0].tokens) { return .member(Side(.variable(part)), set, isNot: false) }
            return !name.contains("D") ? .solutionSet(set) : .member(Side(.variable(name)), set, isNot: false)
        }
        if looksLikeSet(tokens) { return .solutionSet(try set(tokens)) }
        if equals.count == 2, equals[0].tokens == ["\\mathbb{L}"] || equals[0].tokens == ["\\mathbb{S}"], looksLikeSet(equals[1].tokens) { return .solutionSet(try set(equals[1].tokens)) }
        if let at = tokens.firstIndex(of: "\\neq"), tokens[at...].contains("\\pm") {
            // x \neq \pm 2 rules out both.
            let whole = try chain(tokens)
            return .all([1, -1].map { sign in .chain(Chain(whole.sides.map { $0.map { Side($0.expr.withSign(sign)) } }, whole.relations)) })
        }
        if let point = Points.named(tokens, context) { return .chain(Chain([try side(point.name), try side(point.point)], [.equal])) }
        let whole = try chain(tokens).turned
        if whole.isEquation, !whole.variables.isEmpty, case .list(.ratio, let a)? = whole.left?.expr, case .list(.ratio, let b)? = whole.right?.expr, a.count == b.count {
            // a:b:c = 1:2:3 are two equations.
            let pairs = a.indices.dropLast().map { Chain(.quotient(a[$0], a[$0 + 1]), .equal, .quotient(b[$0], b[$0 + 1])) }.filter { !$0.variables.isEmpty }
            return pairs.count == 1 ? .chain(pairs[0]) : .all(pairs.map(Claim.chain))
        }
        return context.hasVectors ? .chain(whole) : Points.equations(whole) ?? .chain(whole)
    }

    private mutating func side(_ tokens: [String], isLeft: Bool = false) throws -> Side {
        Side(try ExpressionParser.parse(tokens, context: context, reading: reading, isLeft: isLeft, seen: &seen), latex: Lexer.latex(tokens))
    }

    private mutating func chain(_ tokens: [String]) throws -> Chain {
        let (tokens, divisor) = try Moduli.taken(from: tokens)
        let modulus = try divisor.map { try side($0).expr }
        var pieces = Self.split(tokens, at: Set(["=", "<", ">", "\\leq", "\\geq", "\\neq", "\\approx", "\\equiv", "\\sim"]))
        // (\frac{3}{7}) = -(\frac{7}{3}) and (\frac{2}{p}) = (-1)^{...} are Legendre symbols, not fractions.
        // (123)(12) = (13) are permutations.
        func isCycle(_ tokens: [String]) -> Bool { tokens.count == 3 && tokens[0] == "(" && ExpressionParser.isNumber(tokens[1]) && tokens[2] == ")" }
        if pieces.count > 1, pieces.contains(where: { isCycle($0.tokens) }), pieces.contains(where: { $0.tokens.count > 5 && isCycle(Array($0.tokens.prefix(3))) && $0.tokens[3] != "^" }) { throw ParseFailure.unsupported }
        // \sigma^{-1} = (132) and (12)^{-1} = (12) as well: no digit twice
        func isRound(_ tokens: [String]) -> Bool { isCycle(tokens) && tokens[1].count > 1 && !tokens[1].contains { !"123456789".contains($0) } && Set(tokens[1]).count == tokens[1].count }
        if pieces.count > 1, let last = pieces.last, isRound(last.tokens), let first = pieces.first?.tokens, let start = first.first, ["\\sigma", "\\tau", "\\pi", "\\rho", "\\varphi", "\\phi"].contains(start) || first.count > 3 && isRound(Array(first.prefix(3))) && first[3] == "^" { throw ParseFailure.unsupported }
        if pieces.count > 1, pieces[0].tokens.prefix(2) == ["(", "\\frac"], pieces[0].tokens.last == ")", pieces.dropFirst().contains(where: { $0.tokens.starts(with: ["(", "-", "1", ")", "^"]) }) { throw ParseFailure.unsupported }
        if pieces.count > 1, pieces.dropFirst().contains(where: { $0.tokens.contains("(") || $0.tokens == ["1"] || $0.tokens == ["-", "1"] }), Self.isBracketedFraction(pieces[0].tokens) { throw ParseFailure.unsupported }
        if let at = pieces.indices.dropFirst().first(where: { pieces[$0].separator.map { !["=", "\\approx", "\\equiv", "\\sim"].contains($0) } == true }), at > 1, let cut = Self.condition(in: pieces[at - 1].tokens) {
            // `y = \sqrt{x} x \geq 0`: what is behind the formula may be its condition.
            seen.insert(.conditionBehind)
            if reading.contains(.conditionBehind) {
                pieces[at - 1].tokens = Array(pieces[at - 1].tokens[..<cut])
                pieces.removeSubrange(at...)
            }
        }
        var sides: [Side?] = [], relations: [Relation] = []
        for (at, piece) in pieces.enumerated() {
            if let separator = piece.separator { relations.append(Relation(rawValue: separator)!) }
            if piece.tokens.isEmpty {
                guard at == 0, pieces.count > 1 else { throw ParseFailure.incomplete }
                sides.append(nil)
            } else if pieces.count > 1, let verdict = Self.verdict(piece.tokens) {
                // `= \text{undefined}`
                guard verdict == .undefined, at == pieces.count - 1 else { throw ParseFailure.unsupported }
                sides.append(Side(.noValue, latex: Lexer.latex(piece.tokens)))
            } else if at > 0, let mixed = try Self.withRemainder(piece.tokens, dividing: pieces[0].tokens.isEmpty ? context.divisor.map { ["1", ":", $0] } ?? [] : pieces[0].tokens) {
                sides.append(Side(try side(mixed).expr, latex: Lexer.latex(piece.tokens)))
            } else {
                sides.append(try side(piece.tokens, isLeft: at == 0 && pieces.count > 1))
            }
        }
        return Chain(sides, relations, modulus: modulus)
    }

    /// `(\frac{3}{7})`
    private static func isBracketedFraction(_ tokens: [String]) -> Bool {
        tokens.count == 9 && tokens[0] == "(" && tokens[1] == "\\frac" && ExpressionParser.isNumber(tokens[3]) && ExpressionParser.isNumber(tokens[6]) && tokens[8] == ")"
            || tokens.count == 5 && tokens[0] == "(" && tokens[1] == "\\frac" && tokens[4] == ")"
    }

    /// Where a condition such as `|z|` or `0` may start at the end of a formula.
    private static func condition(in tokens: [String]) -> Int? {
        guard let last = tokens.last, tokens.count > 1 else { return nil }
        var start = tokens.count - 1
        if last == "|" {
            guard let open = tokens[..<start].lastIndex(of: "|"), open > 0 else { return nil }
            start = open
        } else if !ExpressionParser.isName(last), !ExpressionParser.isNumber(last) { return nil }
        guard start > 0, !["+", "-", "\\cdot", "\\times", "/", "\\div", "^", "_", "\\sqrt", "\\frac", "d"].contains(tokens[start - 1]), !ExpressionParser.opening.contains(tokens[start - 1]) else { return nil }
        return start
    }

    /// `\lim_{x\to 0}\frac{1}{x} \text{ does not exist}`, `A^{-1}\text{ is undefined}`
    private static func isWithoutValue(_ tokens: [String]) -> Bool {
        guard tokens.count > 2, let last = tokens.last, verdict([last]) == .undefined else { return false }
        return !tokens.dropLast().contains { $0.first == "\"" || $0 == "," || Relation(rawValue: $0) != nil }
    }

    private static func verdict(_ tokens: [String]) -> Words.Verdict? {
        guard tokens.count == 1, tokens[0].first == "\"" else { return nil }
        return Words.verdict(String(tokens[0].dropFirst()))
    }

    // MARK: Sets

    private static let named: [String: SetExpr] = [
        "\\mathbb{R}": .reals, "\\mathbb{Z}": .integers, "\\mathbb{N}": .naturals, "\\mathbb{Q}": .rationals, "\\mathbb{C}": .complexes, "\\emptyset": .empty, "R": .reals, "\\Re": .reals, "Z": .integers, "N": .naturals,
    ]

    /// `x` in `\{x \neq 2\}`, which is short for `\{x \mid x \neq 2\}`.
    private static func bare(_ tokens: [String]) -> String? {
        guard tokens.count > 4, tokens[0] == "\\{", tokens[tokens.count - 1] == "\\}", ExpressionParser.isName(tokens[1]), let relation = Relation(rawValue: tokens[2]), relation.isInequality || relation == .unequal, !tokens[3...].contains(where: { Relation(rawValue: $0) != nil || $0 == "|" || $0 == ":" }) else { return nil }
        return tokens[1]
    }

    /// Where the condition starts in `\{x \mid x > 2\}`, `\{x \in \mathbb{R} : x > 2\}`.
    private static func builder(_ tokens: [String]) -> Int? {
        guard tokens.count > 5, tokens[0] == "\\{", tokens[tokens.count - 1] == "\\}", ExpressionParser.isName(tokens[1]), let bar = tokens.firstIndex(where: { $0 == "|" || $0 == ":" || $0 == ";" }) else { return nil }
        return (bar == 2 || tokens[2] == "\\in") && tokens[bar...].contains { Relation(rawValue: $0) != nil || $0 == "\\in" } ? bar + 1 : nil
    }

    /// Intervals with brackets that face outwards, `]a, b[`, get tokens of their own: `\rbrack` opens and `\lbrack` closes.
    private static func intervals(_ tokens: [String]) -> [String] {
        guard tokens.contains("]") || tokens.contains("[") else { return tokens }
        var result = tokens, i = 0, open = 0
        // \left.\frac{x^{3}}{3}\right]_{0}^{2}
        for i in result.indices {
            if result[i] == "[" { open += 1 } else if result[i] == "]" {
                if open == 0, i > 0, i + 1 < result.count, result[i + 1] == "_" || result[i + 1] == "^" { result[i] = "|" }
                open = max(0, open - 1)
            }
        }
        while i < result.count {
            defer { i += 1 }
            guard ["(", "[", "]"].contains(result[i]) else { continue }
            var depth = 0, parts = 1, end = i + 1
            while end < result.count, depth > 0 || !["]", "[", ")", "\\}"].contains(result[end]) {
                if result[end] == "(" || result[end] == "{" { depth += 1 } else if result[end] == ")" || result[end] == "}" { depth -= 1 }
                if depth == 0, result[end] == "," || result[end] == ";" { parts += 1 }
                end += 1
            }
            guard end < result.count, result[end] != "\\}", parts > 1, end > i + 3, result[i] == "]" || result[end] == "[" else { continue }
            let after = end + 1 < result.count ? result[end + 1] : ""
            guard after.isEmpty || after.first == "\"" || ["\\cup", "\\cap", "\\setminus", "\\vee", "\\wedge", ",", ";", "\\}", ")", "="].contains(after) || arrows.contains(after) else { continue }
            if result[i] == "]" { result[i] = "\\rbrack" }
            if result[end] == "[" { result[end] = "\\lbrack" }
            i = end
        }
        return result
    }

    /// `D = [-4, 4]` and `W = [0, 2]` next to a function. `D = (2, 3)` may be a point, `D_{f} = (2, 3)` is none.
    private func isInterval(_ tokens: [String], of name: [String]) -> Bool {
        guard name[0] == "D" || RangeNames.function(of: name[0]) != nil, !context.functions.isEmpty, name.count > 1 || tokens.first == "[", let first = tokens.first, let last = tokens.last, ["(", "["].contains(first), [")", "]"].contains(last) else { return false }
        let inner = Array(tokens.dropFirst().dropLast())
        return Self.split(inner, at: inner.contains(";") ? [";"] : [","]).filter { !$0.tokens.isEmpty }.count == 2
    }

    private func looksLikeSet(_ tokens: [String]) -> Bool {
        guard let first = tokens.first, let last = tokens.last else { return false }
        if tokens.contains("\\cup") || tokens.contains("\\cap") || tokens.contains("\\setminus") { return true }
        if first == "\\mathbb{R}", tokens.count > 1 { return ["-", "/"].contains(tokens[1]) ? last == "\\}" : Self.half(tokens[1...]) != nil }
        if tokens.count == 1 { return first.hasPrefix("\\mathbb{") && Self.named[first] != nil || first == "\\emptyset" }
        if first == "\\{", last == "\\}" { return Self.builder(tokens) != nil || Self.bare(tokens) != nil || Self.split(Array(tokens.dropFirst().dropLast()), at: ["=", "<", ">", "\\leq", "\\geq"]).count == 1 }
        if first == "\\rbrack" || last == "\\lbrack" { return true }
        // `(-\infty, 2]` and `(3, \infty)` are intervals; `(1, 2)` is a point unless an inequality stands above.
        guard first == "(" || first == "[", last == ")" || last == "]" else { return false }
        let inner = Array(tokens.dropFirst().dropLast()), parts = Self.split(inner, at: inner.contains(";") ? [";"] : [","])
        return parts.count == 2 && parts.allSatisfy { !$0.tokens.isEmpty } && (first == "[" && last == ")" || first == "(" && last == "]" || tokens.contains("\\infty") || context.expectsInterval || areSets)
    }

    private mutating func set(_ tokens: [String]) throws -> SetExpr {
        for (symbol, make) in [("\\cup", SetExpr.union), ("\\cap", SetExpr.intersection)] {
            let parts = Self.split(tokens, at: [symbol])
            if parts.count > 1 { return make(try parts.map { try set($0.tokens) }) }
        }
        let parts = Self.split(tokens, at: ["\\setminus"])
        if parts.count == 2 { return .without(try set(parts[0].tokens), try set(parts[1].tokens)) }
        guard let first = tokens.first, let last = tokens.last else { throw ParseFailure.incomplete }
        if tokens.count == 1, let known = Self.named[first] { return known }
        if first == "\\mathbb{R}" { return try reals(Array(tokens.dropFirst())) }
        if let start = Self.builder(tokens), ExpressionParser.isName(tokens[1]) {
            let (claim, conditions) = try self.claim(Array(tokens[start..<(tokens.count - 1)]))
            var all = [claim] + conditions
            if tokens[2] == "\\in", case let base = try set(Array(tokens[3..<(start - 1)])), base != .reals { all.append(.member(try side([tokens[1]]), base, isNot: false)) }
            return .builder(tokens[1], all.count == 1 ? claim : .all(all))
        }
        if let name = Self.bare(tokens) { return .builder(name, try claim(Array(tokens.dropFirst().dropLast())).0) }
        if first == "\\{", last == "\\}" {
            let inner = Array(tokens.dropFirst().dropLast())
            if inner.isEmpty { return .empty }
            if inner.contains("\\ldots") { return try counting(inner) }
            return .finite(try numbers(inner))
        }
        if ["(", "[", "\\rbrack"].contains(first), [")", "]", "\\lbrack"].contains(last) {
            let ends = try numbers(Array(tokens.dropFirst().dropLast()))
            guard ends.count == 2 else { throw ParseFailure.unsupported }
            return .interval(ends[0], ends[1], isLeftClosed: first == "[", isRightClosed: last == "]")
        }
        throw ParseFailure.unsupported
    }

    /// Whole numbers one after the other: `\{1, 2, 3, \ldots\}`, `\{\ldots, -1, 0, 1, \ldots\}`, `\{1, 2, \ldots, 10\}`
    private mutating func counting(_ tokens: [String]) throws -> SetExpr {
        let dots = ["\\ldots"], parts = Self.split(tokens, at: [",", ";"]).map(\.tokens).filter { !$0.isEmpty }
        let values = try parts.filter { $0 != dots }.compactMap { try side($0).expr.int }, places = parts.indices.filter { parts[$0] == dots }
        guard values.count > 1, values.count + places.count == parts.count, let first = values.first, let last = values.last else { throw ParseFailure.unsupported }
        if places.count == 1, places[0] > 0, places[0] < parts.count - 1 {
            guard first < last, last - first < 500, zip(values, first...).prefix(places[0]).allSatisfy(==), zip(values.reversed(), (first...last).reversed()).prefix(parts.count - 1 - places[0]).allSatisfy(==) else { throw ParseFailure.unsupported }
            return .finite((first...last).map { Expr($0) })
        }
        let isUp = last > first
        guard places.allSatisfy({ $0 == 0 || $0 == parts.count - 1 }), zip(values, values.dropFirst()).allSatisfy({ $1 - $0 == (isUp ? 1 : -1) }) else { throw ParseFailure.unsupported }
        if places.count == 2 { return .integers }
        let end = places[0] == 0 ? last : first, isLeast = isUp != (places[0] == 0)
        return .builder("x", .all([.chain(Chain(.variable("x"), isLeast ? .greaterOrEqual : .lessOrEqual, Expr(end))), .member(Side(.variable("x")), .integers, isNot: false)]))
    }

    /// The parts of a list. With semicolons between them, `0,5` is a number.
    private mutating func numbers(_ tokens: [String]) throws -> [Expr] {
        guard Self.split(tokens, at: [";"]).count > 1 else { return try Self.split(tokens, at: [","]).map { try side($0.tokens).expr } }
        // In \{(3,7);(7,3)\} the commas are inside of points.
        var joined: [String] = [], depth = 0
        for token in tokens {
            if token == "(" { depth += 1 } else if token == ")" { depth -= 1 }
            if depth == 0, joined.count > 1, joined[joined.count - 1] == ",", ExpressionParser.isNumber(token), ExpressionParser.isNumber(joined[joined.count - 2]) {
                joined.removeLast()
                joined.append(joined.removeLast() + "." + token)
            } else { joined.append(token) }
        }
        return try Self.split(joined, at: [";"]).map { try side($0.tokens).expr }
    }

    /// What stands behind `\mathbb{R}`: `^{+}`, `_{\geq 0}`, `^{*}`, or `-\{2\}` for a set without some values.
    private mutating func reals(_ tokens: [String]) throws -> SetExpr {
        if tokens[0] == "-" || tokens[0] == "/" { return .without(.reals, try set(Array(tokens.dropFirst()))) }
        guard let half = Self.half(tokens[...]) else { throw ParseFailure.unsupported }
        return half
    }

    /// `^{+}`, `_{>0}` and the like behind `\mathbb{R}`
    private static func half(_ tokens: ArraySlice<String>) -> SetExpr? {
        let marks = tokens.filter { !["^", "_", "{", "}"].contains($0) }, hasZero = marks.contains("0") && !marks.contains(">") && !marks.contains("<") && !marks.contains("\\neq")
        switch marks.filter({ $0 != "0" }) {
        case ["+"], [">"], ["\\geq"]: return .interval(.zero, .infinity, isLeftClosed: hasZero, isRightClosed: false)
        case ["-"], ["<"], ["\\leq"]: return .interval(.negative(.infinity), .zero, isLeftClosed: false, isRightClosed: hasZero)
        case ["\\cdot"], ["\\neq"], ["\\times"]: return .without(.reals, .finite([.zero]))
        default: return nil
        }
    }

    // MARK: Splitting

    /// Splits at separators that are not inside brackets. `separator` is the one before the piece.
    static func split(_ tokens: [String], at separators: Set<String>, words: Set<String> = []) -> [(separator: String?, tokens: [String])] {
        var pieces: [(separator: String?, tokens: [String])] = [(nil, [])], depth = 0
        for token in tokens {
            // Half-open intervals such as `(0, 1]` close with the other bracket, so all kinds count together.
            if ExpressionParser.opening.contains(token) || token.hasPrefix("\\begin{") { depth += 1 }
            if ExpressionParser.closing.contains(token) || token.hasPrefix("\\end{") { depth -= 1 }
            if depth <= 0, separators.contains(token) || token.first == "\"" && words.contains(String(token.dropFirst())) {
                pieces.append((token, []))
            } else {
                pieces[pieces.count - 1].tokens.append(token)
            }
        }
        return pieces
    }
}

extension Words {
    /// The recogniser writes words as single letters: `x=1orx=2`. This finds the ones that matter and marks them.
    static func found(in tokens: [String]) -> [String] {
        guard tokens.contains(where: { $0.utf8.count == 1 && "oOaAlLnNsSdDuUtThHfFgGwWiIrReEpPcCmM".contains($0) }) else { return tokens }
        var result: [String] = [], i = 0
        while i < tokens.count {
            guard ExpressionParser.isLetter(tokens[i]) else {
                result.append(tokens[i])
                i += 1
                continue
            }
            var end = i
            while end < tokens.count, ExpressionParser.isLetter(tokens[end]) { end += 1 }
            var run = Array(tokens[i..<end]), function: String?
            // max(a, b), det[...]
            if end < tokens.count, ["(", "[", "\\{", "|"].contains(tokens[end]) || tokens[end].hasPrefix("\\begin{"), run.count >= 3, case let name = run.suffix(3).joined(), let command = ["max", "min", "det"].contains(name) ? "\\" + name : Words.divisors[name.lowercased()] {
                run.removeLast(3)
                function = command
            } else if end < tokens.count, tokens[end] == "(", run == ["R", "e"] || run == ["I", "m"], tokens.contains("i") || tokens.contains("z") {
                function = "\\" + run.joined()
                run = []
            }
            result += split(run, isAtStart: i == 0, before: tokens[..<i], after: tokens[end...])
            if let function { result.append(function) }
            i = end
        }
        return result
    }

    private static func split(_ run: [String], isAtStart: Bool, before: ArraySlice<String>, after: ArraySlice<String>) -> [String] {
        guard run.count >= 2 else { return run }
        let text = run.joined().lowercased()
        // Case 1: ..., Case II) ...
        if isAtStart, text.hasPrefix("case"), run.count <= 7, let next = after.first, next == ":" || next == ")" || run.count == 4 && ExpressionParser.isNumber(next) { return ["\"case"] + Array(run[4...]) }
        func hasRelation(_ tokens: ArraySlice<String>) -> Bool { tokens.contains { Relation(rawValue: $0) != nil || $0 == "\\in" } }
        if verdict(text) != nil, run.count > 2 { return ["\"" + text] }
        if !before.isEmpty, Remarks.refusal(inLetters: text) { return ["\"rejected"] }
        if isAtStart, text == "case", let next = after.first, next == ":" || ExpressionParser.isNumber(next) { return ["\"case"] }
        if text.contains("const") { return ["\"const"] }
        if let range = text.range(of: "mol") {
            let at = text.distance(from: text.startIndex, to: range.lowerBound)
            return Array(run[..<at]) + ["\\mathrm{mol}"] + Array(run[(at + 3)...])
        }
        if text == "lhs" || text == "rhs" { return ["\\mathbf{\(text.uppercased())}"] }
        if isAtStart, run == ["I", "F"], after.first == "=" { return [Words.integratingFactor] }
        // `\frac{3}{4}of20`
        if text == "of", let last = before.last, let next = after.first, ["}", "\\%"].contains(last) || ExpressionParser.isNumber(last), ExpressionParser.isNumber(next) || ["(", "\\frac", "\\pounds"].contains(next) { return ["\"of"] }
        // `2x+3=11forx`
        if text.hasPrefix("for"), run.count == 4, after.isEmpty, hasRelation(before) { return ["\"for", run[3]] }
        let isBehindRelation = hasRelation(before)
        for word in ["therefore", "because", "hence", "since", "where", "thus", "then", "with", "when", "for", "and", "so", "or", "if"] where isBehindRelation {
            // Between two statements, as in `x=1orx=2`, or at least `x=1or2`.
            guard let range = text.range(of: word) else { continue }
            let at = text.distance(from: text.startIndex, to: range.lowerBound), length = word.count
            let hasNumberNext = at + length == run.count && after.first.map { ExpressionParser.isNumber($0) || $0 == "-" || $0 == "\\frac" || $0 == "\\sqrt" } == true
            let startsStatement = at + length < run.count && hasRelation(after)
            guard at <= 1, hasNumberNext && word == "or" || startsStatement || at + length == run.count && hasRelation(after) else { continue }
            return Array(run[..<at]) + ["\"" + word] + Array(run[(at + length)...])
        }
        if isAtStart {
            for word in ["therefore", "differentiate", "integrate", "calculate", "determine", "evaluate", "compute", "simplify", "expand", "factorise", "factorize", "factor", "suppose", "solution", "answer", "given", "solve", "hence", "since", "check", "prove", "proof", "show",
                         "find", "then", "thus", "domain", "when", "let", "ans", "for", "so", "if"] where text.hasPrefix(word) && (run.count > word.count || !after.isEmpty) {
                if word.count == 2 || Words.cases.contains(word), !hasRelation(after) { continue }
                // `Solveforx:3x=12`
                if word == "solve", text.hasPrefix("solvefor"), run.count > 8 { return ["\"solve for"] + Array(run[8...]) }
                return ["\"" + word] + Array(run[word.count...])
            }
        }
        return run
    }
}
