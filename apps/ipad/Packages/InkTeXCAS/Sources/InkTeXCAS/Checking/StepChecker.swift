import Foundation

/// Checks written working line by line: whether each line follows from the ones above, and if not, which slip explains it.
///
/// A line is only called wrong when it cannot be right: letters that nothing is known about, notation with two meanings and anything
/// out of reach leave it unmarked.
public final class StepChecker: @unchecked Sendable {
    /// Lines that were checked before are remembered, so that only what changed is looked at again.
    final class Node {
        let line: MathLine?
        let state: Derivation
        let finding: Finding
        /// Changes to marks further up.
        let amendments: [Int: Amendment]
        /// Another reading of the ink that was used instead.
        let suggestion: String?
        /// Readings that came up in this line.
        let ambiguities: Reading
        /// This line together with those that it carries on.
        let whole: Whole?
        let isRead: Bool
        /// What was read, if the state above is that of the parent.
        let parsed: Line?
        unowned let parent: Node?
        var next: [MathLine?: Node] = [:]
        /// How the page up to here looks with another reading from some line on.
        var replays: [Reading: (start: ObjectIdentifier, result: Replay)] = [:]
        lazy var simplified: String? = state.simplified()

        init(_ outcome: Outcome, line: MathLine?, parent: Node?) {
            (self.line, self.parent) = (line, parent)
            (state, finding, amendments, suggestion, ambiguities) = (outcome.state, outcome.finding, outcome.amendments, outcome.suggestion, outcome.ambiguities)
            (whole, isRead, parsed) = (outcome.whole, outcome.isRead, outcome.parsed)
        }
    }

    enum Replay {
        /// Nothing changes with it.
        case same
        case changed(Derivation)
        /// One of the lines only makes sense as it was read.
        case impossible
    }

    struct Whole {
        var latex: String
        var lines: Int
    }

    enum Amendment: Equatable {
        /// What was missing came later.
        case completed
        /// It was right all along, as a later line shows.
        case accepted
        /// It only fits with another reading.
        case misread(String)
        /// It is not finished: the next line carries on.
        case goesOn
    }

    struct Outcome {
        var state: Derivation
        var finding = Finding.silent
        var amendments: [Int: Amendment] = [:]
        var suggestion: String?
        var ambiguities: Reading = []
        var whole: Whole?
        /// The line could be read at all.
        var isRead = true
        /// It is right if something in it is read differently, such as columns for binomials in `2\binom{3}{1} = \binom{6}{2}`.
        var isRightOtherwise = false
        var parsed: Line?

        /// For an outcome that rests on another state than the one above the line.
        var elsewhere: Outcome {
            var result = self
            result.parsed = nil
            return result
        }
    }

    private let lock = NSLock()
    private var root = Node(Outcome(state: Derivation()), line: nil, parent: nil)
    private var count = 0
    private let milliseconds: Double
    var limit: Double { milliseconds }
    /// Lines that were given up because they took too long.
    public private(set) var skipped = 0

    /// - Parameter milliseconds: How long the search for an explanation of one line may take.
    public init(milliseconds: Double? = nil) {
        #if DEBUG
        self.milliseconds = milliseconds ?? 400
        #else
        self.milliseconds = milliseconds ?? 10
        #endif
    }

    /// Marks for every line; `nil` where there is nothing to say. A `nil` line is something that could not be read.
    public func check(_ lines: [MathLine?]) -> [CheckMark?] { Worker.shared.run { checked(lines) } }

    private func checked(_ lines: [MathLine?]) -> [CheckMark?] {
        lock.lock()
        defer { lock.unlock() }
        if count > 4000 { forget() }
        var node = root, path: [Node] = []
        for (i, line) in lines.enumerated() {
            if let known = node.next[line] { node = known } else {
                // Four times the time for explanations is the end for everything.
                var (outcome, isOver) = Deadline.limited(milliseconds: 4 * milliseconds) { judge(line, at: i, after: node) }
                if isOver {
                    outcome = Outcome(state: node.state.broken())
                    outcome.state.isRushed = true
                    skipped += 1
                }
                let new = Node(outcome, line: line, parent: node)
                node.next[line] = new
                count += 1
                node = new
            }
            path.append(node)
        }
        return marks(path)
    }

    /// Drops everything that was remembered.
    public func reset() {
        lock.lock()
        defer { lock.unlock() }
        forget()
    }

    private func forget() { (root, count) = (Node(Outcome(state: Derivation()), line: nil, parent: nil), 0) }

    private func marks(_ path: [Node]) -> [CheckMark?] {
        var marks = path.map { node -> CheckMark? in
            guard let suggestion = node.suggestion else { return node.finding.mark }
            return CheckMark(level: .misread, hint: "Possible misreading: with $\(suggestion)$ this step is right.", kind: .handwriting, suggestion: suggestion)
        }
        for node in path {
            for (line, amendment) in node.amendments {
                switch amendment {
                case .completed: if marks[line]?.canBeCompleted != false { marks[line] = CheckMark(level: .correct) }
                case .accepted: if marks[line]?.level != .misread { marks[line] = CheckMark(level: .correct) }
                case .goesOn: marks[line] = nil
                case .misread(let latex): marks[line] = CheckMark(level: .misread, hint: "Possible misreading: with $\(latex)$ the next step is right.", kind: .handwriting, suggestion: latex)
                }
            }
        }
        // The last line of a piece of working may still be simplified.
        for i in path.indices where marks[i]?.level == .correct && marks[i]?.note == nil {
            guard i + 1 == path.count || path[i + 1].finding == .silent, path[i].line.map({ !ChanceRules.isAbout($0.latex) }) != false, let simpler = path[i].simplified else { continue }
            marks[i]?.note = "This can be simplified to $\(simpler)$."
        }
        for (i, node) in path.enumerated() where marks[i] != nil { marks[i]?.adapt(to: node.state.page, line: node.line?.latex ?? "") }
        return marks
    }

    // MARK: One line

    private static let otherArithmetic = ["\\mathbb{Z}_", "\\mathbb{Z}/", "\\mathbb{F}", "\\oplus", "\\otimes", "\\cong", "\\triangleleft", "\\langle a\\rangle", "\\langle g\\rangle", "\\times C_", "{char}", "charF", "charK"]

    private func judge(_ line: MathLine?, at index: Int, after node: Node) -> Outcome {
        guard let line else { return Outcome(state: node.state.interrupted(), isRead: false) }
        // a \mid b, but not \{x \mid x > 2\} or P(A \mid B)
        let isOther = node.state.hasOtherArithmetic || Self.otherArithmetic.contains { line.latex.contains($0) } || LineParser.hasDivides(line.latex)
        var result = marked(line, at: index, after: node)
        if SetAlgebra.isAbout(line.latex, node.state.sets) {
            var algebra = SetAlgebra(node.state.sets)
            let finding = algebra.judge(line.latex)
            result.state.sets = algebra.page
            if let finding {
                (result.finding, result.suggestion, result.amendments) = (finding, nil, [:])
                if finding.rank > 1 { result.suggestion = line.alternatives.prefix(5).first { latex in SetAlgebra(node.state.sets).settles(latex) } }
                return result
            }
        }
        if isOther {
            result.state.hasOtherArithmetic = true
        }
        // \Rightarrow\text{HP}(1|5)
        if !isOther, result.finding == .silent || result.finding.rank == 1, result.suggestion == nil, line.latex.utf8.last == 41, !node.state.scope.functions.isEmpty {
            let last = ["\\Rightarrow", "\\Longrightarrow", "\\implies", "\\to", "\\rightarrow"].reduce(line.latex) { text, arrow in text.range(of: arrow, options: .backwards).map { String(text[$0.upperBound...]) } ?? text }
            // HP(1|4),\ TP(3|0)
            let parts = last.replacingOccurrences(of: "\\right)", with: ")").replacingOccurrences(of: #"\)\s*\\text\{ ?(and|und|et|or|oder) ?\}"#, with: "),", options: .regularExpression).components(separatedBy: "),"), judge = Judge(result.state, line: index, budget: Budget(milliseconds: 1))
            let found = parts.enumerated().map { i, part in judge.graphPoint(i + 1 < parts.count ? part + ")" : part, result.state) }
            if parts.count < 6, let first = found.compactMap({ $0 }).max(by: { $0.rank < $1.rank }), first.rank == 3 || result.finding == .silent && !found.contains(nil) { (result.finding, result.amendments) = (first, [:]) }
        }
        var isConditional = false
        if !isOther, result.suggestion == nil, !node.state.chances.wanted.isEmpty || ChanceRules.isAbout(line.latex) {
            let values = result.state.given.merging(result.state.scope.values) { $1 }
            var rules = ChanceRules(node.state.chances, values: values, context: node.state.context, line: index)
            rules.isPhiFree = result.state.scope.functions["\\Phi"] == nil && node.state.scope.unknownFunctions["\\Phi"] == nil && !line.latex.contains("\\nabla")
            let start = rules, finding = rules.judge(line.latex, result.finding, hasOpenLink: result.state.hasOpenLink)
            (result.state.chances, isConditional) = (rules.page, rules.isConditional)
            if var finding {
                if finding.rank == 1, let parsed = result.parsed {
                    var judge = Judge(result.state, line: index, budget: Budget(milliseconds: 1))
                    finding = judge.checkedToTheEnd(parsed, finding, below: node.state.claim)
                }
                (result.finding, result.amendments) = (finding, [:])
                if finding.rank > 1 {
                    result.suggestion = line.alternatives.prefix(5).first { start.settles($0) }
                    return result
                }
                result.state.openLinks = 0
            }
        }
        if !isOther, !isConditional, result.isRead, !result.isRightOtherwise, result.suggestion == nil, result.finding == .silent || result.finding.rank == 1 && result.state.hasOpenLink || isLastLink(result), let slip = nearMiss(line.latex, result, at: index, after: node) { return slip }
        // Where the time for a line above was over, something about the page may be missing.
        if node.state.isRushed, !result.finding.isSafe(6) { (result.finding, result.suggestion, result.amendments) = (.silent, nil, [:]) }
        if isOther || result.finding.rank > 1 && Moduli.hasClasses(line.latex), result.finding.rank > 1 || result.suggestion != nil { (result.finding, result.suggestion, result.amendments) = (.silent, nil, [:]) }
        return result
    }

    private func marked(_ line: MathLine, at index: Int, after node: Node) -> Outcome {
        let budget = Budget(milliseconds: milliseconds)
        var result = marked(line, at: index, after: node, budget)
        if budget.isSpent {
            result.state.isRushed = true
            if !result.finding.isSafe(3) { (result.finding, result.suggestion, result.amendments) = (.silent, nil, [:]) }
        }
        return result
    }

    private func marked(_ line: MathLine, at index: Int, after node: Node, _ budget: Budget) -> Outcome {
        if let other = skipping(line, at: index, after: node, budget) ?? atOnce(line, at: index, after: node, budget) { return other }
        let first = outcome(line.latex, at: index, from: node.state, [], budget)
        let hasContext = node.state.claim != nil || node.state.expression != nil, isSilent = first?.finding == .silent
        // 6xy/2y = 3x is an equation as it stands, and always true if 2y divides.
        if !hasContext, isSilent, first?.ambiguities.contains(.slashTakesProduct) == true, let other = outcome(line.latex, at: index, from: node.state, .slashTakesProduct, budget), other.finding.rank == 1 { return other }
        if let first, first.finding.isSettled || !hasContext && isSilent && line.alternatives.isEmpty { return first }
        if let joined = joined(line, first, at: index, after: node, budget) { return joined }

        // Notation with two meanings: it is only wrong if it is wrong either way.
        if hasContext || !isSilent, let other = reread(line.latex, first, at: index, after: node, budget), other.finding != .silent || !isSilent { return other }

        // X = 4 below 2x+3 = 11: written by hand, the two look the same.
        if hasContext, isSilent, let latex = sameCase(line.latex, node.state), let other = outcome(latex, at: index, from: node.state, [], budget), other.finding.rank == 1 { return other }

        // The ink may have been misread, here or in the line above.
        let letters = isSilent ? names(in: line.latex) : []
        var isSlip = false
        if case .wrong(let mistake, _, _)? = first?.finding { isSlip = mistake.weight >= 5 && ![.arithmetic, .coefficient, .notEqual, .differentSolution, .factoring].contains(mistake.kind) }
        for latex in line.alternatives.prefix(5) where first == nil && latex != line.latex || Misreading.isLikely(line.latex, latex, isSlip: isSlip) {
            // Without a slip, a letter that should be a digit has to be the reason: 7\cdot 8 = 5b
            if isSilent, !hasContext, !names(in: latex).isStrictSubset(of: letters) || first?.state.isSensible == true { continue }
            guard var other = outcome(latex, at: index, from: node.state, [], budget), other.finding.rank == 1 || other.finding.rank == 2 && !isSilent else { continue }
            other.suggestion = latex
            return other
        }
        if node.finding == .silent, node.suggestion == nil, let above = node.line, let parent = node.parent, first?.finding.isAccepted == false || isSilent && !above.alternatives.isEmpty {
            let letters = isSilent ? names(in: above.latex) : []
            for latex in above.alternatives.prefix(5) where Misreading.isLikely(above.latex, latex) {
                if isSilent, !names(in: latex).isStrictSubset(of: letters) { continue }
                guard let before = outcome(latex, at: index - 1, from: parent.state, [], budget), before.finding.isAccepted,
                      var other = outcome(line.latex, at: index, from: before.state, [], budget)?.elsewhere, other.finding.rank == 1 else { continue }
                other.amendments[index - 1] = .misread(latex)
                return other
            }
        }
        if let first { return first }
        let hasMatrices = MatrixLetters.areAnnounced(line.latex)
        var state = node.state.interrupted(hasGap: node.state.hasGap || hasMatrices != true)
        state.scope.note(unread: line.latex)
        if hasMatrices != nil { state.letters.areMatrices = true }
        return Outcome(state: state, isRead: false)
    }

    /// `x = 6, x = -3` for `x^{2}-3x-18 > 0`, although the equation in between is not the right one.
    private func skipping(_ line: MathLine, at index: Int, after node: Node, _ budget: Budget) -> Outcome? {
        guard node.finding == .silent, let chain = node.parsed?.steps.last?.claim.chain, chain.isEquation, chain.solvedName == nil, let above = node.parent?.state, let old = above.claim?.written, old.isBound, !old.isAnswer, old.variables == chain.variables, old.variables.count == 1,
              let other = outcome(line.latex, at: index, from: above, [], budget), case .correct(_, nil) = other.finding, other.parsed?.steps.last?.claim.isAnswerOfEquation == true else { return nil }
        return other.elsewhere
    }

    /// "No solution" below `x < -2, x > 5`: the two conditions of a case, not two parts of a solution
    private func atOnce(_ line: MathLine, at index: Int, after node: Node, _ budget: Budget) -> Outcome? {
        let nothing = ["not possible", "möglich"].contains(where: line.latex.contains) ? "\\emptyset" : line.latex
        guard case .any(let all)? = node.parsed?.steps.last?.claim, all.count == 2, all.allSatisfy({ $0.isBound && $0.isAnswer }), let above = node.line?.latex, above.contains(","), !Words.or.contains(where: above.contains), let parent = node.parent,
              let before = outcome(above.replacingOccurrences(of: ",", with: "\\wedge "), at: index - 1, from: parent.state, [], budget), before.finding.rank == 1 || before.finding == .silent,
              var other = outcome(nothing, at: index, from: before.state, [], budget), other.finding.rank == 1, let claim = other.parsed?.steps.last?.claim, claim == .noSolution || claim.isEmptySet else { return nil }
        other.amendments[index - 1] = .accepted
        return other
    }

    /// The line with `x` for `X` if the page is about `x` and has no `X`, or the other way round.
    private func sameCase(_ latex: String, _ state: Derivation) -> String? {
        let page = (state.claim?.written.variables ?? []).union(state.expression?.written.variables ?? []), names = names(in: latex)
        guard !state.hasMatrixLetters, !state.letters.areMatrices else { return nil }
        let other = names.subtracting(page).filter { $0.count == 1 && "ckpsuvwxyzCKPSUVWXYZ".contains($0) }.compactMap { name in
            let twin = name.first!.isUppercase ? name.lowercased() : name.uppercased()
            return page.contains(twin) && !names.contains(twin) && !state.known.contains { $0.variables.contains(name) } ? (Character(name), Character(twin)) : nil
        }
        guard other.count == 1, let (name, twin) = other.first else { return nil }
        var isCommand = false
        return String(latex.map { character -> Character in
            isCommand = character == "\\" || isCommand && character.isLetter
            return character == name && !isCommand ? twin : character
        })
    }

    private func names(in latex: String) -> Set<String> { Set((Lexer.tokens(latex) ?? []).filter(ExpressionParser.isName)) }

    private static func hasBound(_ latex: String) -> Bool { latex.range(of: "[<>]|\\\\[lg](e|eq|t|eqslant|eqq)(?![a-z])", options: .regularExpression) != nil }

    /// A long line that goes on below: `=a^{3}+3a^{2}b` and `+3ab^{2}+b^{3}`.
    private func joined(_ line: MathLine, _ first: Outcome?, at index: Int, after node: Node, _ budget: Budget) -> Outcome? {
        guard first?.finding.rank != 1, let above = node.whole ?? node.line.map({ .init(latex: $0.latex, lines: 1) }), above.lines < 6 else { return nil }
        let start = line.latex.drop { $0 == " " }, end = above.latex.reversed().drop { $0 == " " }
        let isOpen = ["+", "-", "=", "\\cdot", "\\times", "\\pm", "("].contains { end.starts(with: $0.reversed()) }
        let isPlus = start.hasPrefix("+"), goesOn = isPlus || start.hasPrefix("-") || start.hasPrefix("\\cdot") || start.hasPrefix("\\times") || start.hasPrefix("\\pm")
        guard isOpen != goesOn || goesOn && isPlus else { return nil }
        // x < 4: - is a row of a sign table.
        if isOpen, above.latex.range(of: "(:|\\\\to|\\\\[rR]ightarrow|\\||&|\\\\quad|[+-]) *(\\\\text\\{ *\\})? *[+-] *$", options: .regularExpression) != nil { return nil }
        if Labels.isDoubled(Lexer.tokens(line.latex) ?? []) { return nil }
        // -x+6 = 0 below -x = -6 is an equation of its own.
        if !isPlus, !isOpen, line.latex.contains("="), above.latex.contains("=") { return nil }
        // -3 < x < 3 below x^{2} < 9 or x = 3, x = -3, and -2x+4 = 6 below x < 2
        if !isPlus, !isOpen, let first {
            let (isBound, isBelowBound) = (Self.hasBound(line.latex), Self.hasBound(above.latex))
            if isBound, isBelowBound || first.state.claim?.written.isAnswer == true { return nil }
            if isBelowBound, line.latex.contains("=") { return nil }
        }
        var base = node
        for _ in 0..<above.lines { if let parent = base.parent { base = parent } }
        // 2x= and 2x = 7 below it
        if isOpen, above.latex.hasSuffix("="), start.drop(while: { $0 == " " }).hasPrefix(above.latex.dropLast().trimmingCharacters(in: .whitespaces)) { return nil }
        let latex = above.latex + " " + line.latex
        guard var whole = outcome(latex, at: index, from: base.state, [], budget)?.elsewhere else { return nil }
        // `2x=` was left as it is, and `x = 4` is a line of its own.
        if isOpen, whole.finding.rank != 1, above.latex.hasSuffix("=") || above.latex.hasSuffix("= "), line.latex.contains("=") { return nil }
        // 13+6 below `12+5 =` is the next one of a list.
        if isOpen, !goesOn, let first, first.finding == .silent, first.state.isNewCalculation(at: index), case .wrong(let mistake, _, _) = whole.finding, !mistake.isAboutRule || line.latex.last { $0 != " " } == "=" { return nil }
        // `-3` may as well be a note next to an equation, or the next number.
        if !isPlus, !isOpen, whole.finding.rank != 1 {
            guard first?.finding == .silent, var other = first, let expression = whole.state.expression, whole.finding == .silent, other.state.claim == nil else { return nil }
            other.state.earlier.append(expression.written)
            return other
        }
        whole.whole = .init(latex: latex, lines: above.lines + 1)
        // `3\cdot 9 =` below `3(4+5) =` was right, whatever comes next.
        for i in 1...above.lines where node.finding != .silent && !(isOpen && node.finding.rank == 1 && above.latex.last { $0 != " " } == "=") { whole.amendments[index - i] = .goesOn }
        return whole
    }

    /// Most points and commas in numbers are what they look like, most numbers at the end belong to the equation, and a letter that the page uses is hardly a unit, so another meaning has to come out right.
    private static let unlikely: Reading = [.noteAtEnd, .inverseIsReciprocal, .pointIsTimes, .pointIsThousands, .commaIsThousands, .commaIsList, .letterIsUnit, .factorialIsMark, .zeroIsDegree, .decimalIsLabel, .slashIsOr, .logOfNumber]

    /// 12 metres per second are off in centimetres per minute, too, although it does not show in rounded numbers.
    private static let unitSystems: Reading = [.unitsInSI, .unitsOfDay, .unitsSmall]

    private func reread(_ latex: String, _ first: Outcome?, at index: Int, after node: Node, _ budget: Budget) -> Outcome? {
        // y(0) = 0 was read as the value at the start. It does not have to follow from anything.
        if let first, first.finding == .silent, (first.state.flow?.starts.count ?? 0) > (node.state.flow?.starts.count ?? 0) { return nil }
        // The lines that this one builds on, as far as they can be read in two ways.
        var chain: [Node] = [], seen = first?.ambiguities ?? [.labelAtStart, .labelAtEnd]
        var at = node
        while chain.count < 8, let parent = at.parent, at.line != nil, at.suggestion == nil {
            chain.insert(at, at: 0)
            seen.formUnion(at.ambiguities)
            at = parent
        }
        // 5m is only a product if m stands for something on the page.
        let mayBeProducts = (first?.state ?? node.state).units.mayBeProducts(in: latex)
        let isWrong = first?.finding.isAccepted != true
        // Values that solve the lines as they were read say that they were read right, even if one is missing or the domain is.
        var isConfirmed = false
        if case .incomplete(let mistake, _)? = first?.finding { isConfirmed = [.lostSolution, .missingPlusMinus, .domain, .squaringAddsSolutions].contains(mistake.kind) }
        // \{-3,3\} are the places where both sides of x^{2} < 9 are equal, not -3.3.
        if case .wrong(let mistake, _, _)? = first?.finding, mistake.kind == .inequalityRegion, mistake.weight >= 7, latex.contains("\\{") { isConfirmed = true }
        // (a+bi)(c+di) = ac+bd+...: an i that only counts as a letter does not make it right either.
        var isImaginary = false
        if case .wrong(let mistake, _, _)? = first?.finding { isImaginary = [.imaginarySquare, .complexNumber].contains(mistake.kind) && mistake.weight >= 7 }
        // A clear slip with the logarithm to base 10 is not taken back because it cannot be named for another base.
        var isClear = false
        if case .wrong(let mistake, _, _)? = first?.finding { isClear = mistake.weight >= 7 }
        // \vec{v} = (3,4) has two entries.
        let hasVectors = latex.contains("(") && (first?.state ?? node.state).scope.values.keys.contains { $0.hasPrefix("\\vec{") || $0.hasPrefix("\\hat{") }
        // In h = \frac{A(a+b)}{2} below A = \frac{a+b}{2}h, A is no function.
        let isFactor = isWrong && latex.contains("(") && node.state.claim?.written.chain?.solvedName.map { latex.contains("\($0)(") || latex.contains("\($0)\\left(") } == true
        func isBetter(_ finding: Finding, _ choice: Reading = []) -> Bool {
            if isFactor, choice == .nameIsFunction, finding == .silent { return false }
            // 5m = 50cm: with centimetres next to it, m is no letter. And 12m/s for \frac{100m}{8s} is off whatever m and s are.
            if choice == .letterIsUnit || choice == .unitIsProduct, first?.finding == .silent, case .wrong(let mistake, _, _) = finding, mistake.kind == .units || choice == .unitIsProduct && mistake.weight >= 5 && [.coefficient, .arithmetic].contains(mistake.kind) { return true }
            // 4.9t^{2} = 60 is not number 4 with 9t^{2} = 60 because of a value that is only close to that.
            if choice == .decimalIsLabel, case .correct(.some, _) = finding { return false }
            if isClear, finding == .silent, !choice.isEmpty, choice.isSubset(of: [.naturalLog, .binaryLog]) { return false }
            // 2.5\cdot 62\text{ min} = 150\text{ min} is not 155 cut off to some hours, and x = 1.927 is no angle of 1927 degrees.
            if case .correct(let note?, _) = finding, Self.unitSystems.contains(choice) && note.contains(Rounding.cutText) || choice == .pointIsThousands && note.hasPrefix("Write the degree sign") { return false }
            // v = 10:4 = 5 divides. Only x = 10: 4 = 5 below an equation for x puts in a value.
            if choice == .colonIsPunctuation, finding == .silent, isWrong, node.state.claim == nil, latex.range(of: "[0-9}] *: *[0-9.]+ *=", options: .regularExpression) != nil { return false }
            // Far-fetched readings only count if they make the line right.
            let isUnlikely = !choice.isDisjoint(with: Self.unlikely) || choice == .unitIsProduct && !mayBeProducts || isImaginary && choice == .iIsVariable || hasVectors && choice == .commaInNumber || Self.unitSystems.contains(choice)
            return isUnlikely ? finding.rank == 1 && !isConfirmed : finding == .silent ? !isConfirmed : finding.rank == 1 || isWrong && finding.isAccepted
        }
        /// Adding \binom{4}{2} and \binom{4}{3} like columns is also a slip that happens with numbers.
        func isTrusted(_ choice: Reading, _ other: Outcome) -> Bool {
            choice == .binomialIsVector ? !other.state.page.hasColumns : ![.naturalLog, .binaryLog, .iIsIdentity].contains(choice)
        }
        // Most choices change nothing here. What was judged already need not be judged again.
        var silent = first?.finding == .silent && seen.choices.contains(where: { isBetter(.silent, $0) }) ? first : nil, judged = [first?.parsed].compactMap { $0 }
        func attempt(_ choice: Reading) -> Outcome? {
            if first?.parsed?.ambiguities.isDisjoint(with: choice) == true { return nil }
            guard case .line(let line) = read(latex, from: node.state, choice) else { return outcome(latex, at: index, from: node.state, choice, budget) }
            if judged.contains(where: line.saysTheSame) { return nil }
            judged.append(line)
            return judge(line, latex, at: index, from: node.state, budget)
        }
        // A in A(X-B) is certainly no function then.
        let hasMatrices = isWrong && first?.state.letters.areMatrices == true
        // y = f(2x) above y' = f'(2x) is no product, and neither is f(2) once there is an integral of f(x).
        let isCalled = node.state.hasUnknownAreas || ["f", "g", "h", "F", "G"].contains { name in ["'(", "^{\\prime}(", "'\\left(", "^{\\prime}\\left("].contains { latex.contains(name + $0) } }
        // The A in 3x+5 = A(x+1)+B is a number.
        let isNumber = node.state.ansatz?.isDone == false
        // y = 10^{x} below \log y = x says which logarithm it is.
        let hasPowersOfTen = latex.contains("10^"), isCommon = latex.contains("\\lg") || node.state.page.functions["\\log"] == "\\lg"
        for choice in seen.choices where !(hasPowersOfTen && [.naturalLog, .binaryLog].contains(choice)) && !(isCommon && choice == .naturalLog) && !(hasMatrices && [.nameIsFunction, .inverseIsReciprocal].contains(choice)) && !(isCalled && choice == .nameIsFactor) && !(isNumber && choice == .nameIsFunction) {
            // What a letter or \log means and how units are read holds for the whole page.
            let isShared = ([.eIsVariable, .naturalLog, .binaryLog].contains(choice) || !choice.isDisjoint(with: .aboutUnits)) && chain.contains { $0.ambiguities.contains(choice) }
            if !isShared, let other = attempt(choice), isBetter(other.finding, choice) {
                if other.finding != .silent, isTrusted(choice, other) { return other }
                silent = silent ?? other
            }
            // \ln 2x = 3 above x = \frac{3}{\ln 2} was read well.
            if choice == .logOfNumber { continue }
            // The same choice from the first line on that has it.
            guard let start = chain.first(where: { $0.ambiguities.contains(choice) }), let (state, isSame) = replay(chain, from: start, choice, index, budget), isShared || !isSame else { continue }
            var from = state
            from.reading.formUnion(choice)
            if let other = outcome(latex, at: index, from: from, choice, budget)?.elsewhere, isBetter(other.finding, choice) {
                // Nobody goes from \lambda = h/mv to v = m\lambda/h because of (h/m)v.
                if other.finding != .silent, isTrusted(choice, other), choice != .divisorIsLetter { return other }
                silent = silent ?? other
            }
        }
        // A choice that an earlier line called for need not hold for every line since.
        for choice in node.state.reading.choices where silent == nil {
            guard let start = chain.lastIndex(where: { $0.ambiguities.contains(choice) }), var from = chain[start].parent?.state else { continue }
            from.reading.subtract(choice)
            for (i, node) in chain[start...].enumerated() {
                guard let line = node.line, let other = outcome(line.latex, at: index - chain.count + start + i, from: from, [], budget), other.finding.isAccepted else { from = from.broken(); continue }
                from = other.state
            }
            if let other = outcome(latex, at: index, from: from, [], budget)?.elsewhere, isBetter(other.finding) {
                if other.finding != .silent { return other }
                silent = other
            }
        }
        // Two of them at once, such as \log x/2y
        if silent == nil, seen.choices.count > 1 {
            let usual = seen.intersection([.slashTakesProduct, .divisorIsLetter, .naturalLog, .functionTakesAll, .functionTakesFirst, .jIsImaginary, .nameIsFunction, .slashInsideFunction]).choices
            for (i, a) in usual.enumerated() {
                for b in usual[(i + 1)...] where silent == nil && budget.check() {
                    let choice = a.union(b)
                    if let start = chain.first(where: { !$0.ambiguities.isDisjoint(with: choice) }), let (state, isSame) = replay(chain, from: start, choice, index, budget), !isSame, let other = outcome(latex, at: index, from: state, choice, budget)?.elsewhere, isBetter(other.finding) { silent = other }
                    else if let other = attempt(choice), isBetter(other.finding) { silent = other }
                }
            }
            // Not every pair was tried in time, so a line that is only "not equal" may still be right.
            if silent == nil, budget.isSpent, usual.count > 1, case .wrong(let mistake, _, _)? = first?.finding, mistake.weight < 5 { silent = Outcome(state: node.state.broken()) }
        }
        guard var result = silent, first != nil || result.state.claim != nil || result.state.expression != nil else { return nil }
        result.isRightOtherwise = result.finding.rank == 1
        result.finding = .silent
        result.parsed = result.parsed ?? first?.parsed
        return result
    }

    /// Reads the lines above again with another choice, or `nil` if one of them only makes sense as it was read. `isSame` if nothing changes with it.
    private func replay(_ chain: [Node], from first: Node, _ choice: Reading, _ index: Int, _ budget: Budget) -> (state: Derivation, isSame: Bool)? {
        guard let start = chain.firstIndex(where: { $0 === first }), let origin = chain[start].parent?.state, let last = chain.last else { return nil }
        // For the line above, most of it was done before.
        var result = Replay.same, at = start
        for i in (start..<chain.count).reversed() {
            guard let known = chain[i].replays[choice], known.start == ObjectIdentifier(first) else { continue }
            (result, at) = (known.result, i + 1)
            break
        }
        while at < chain.count {
            if case .impossible = result { return nil }
            result = replay(chain[at], result, at == start ? origin : chain[max(at - 1, 0)].state, choice, at: index - chain.count + at, budget)
            if !budget.isSpent, !Deadline.isOver { chain[at].replays[choice] = (ObjectIdentifier(first), result) }
            at += 1
        }
        switch result {
        case .same: return (last.state, true)
        case .changed(let state): return (state, false)
        case .impossible: return nil
        }
    }

    /// One line of it. `usual` is the state above the line as it was read before.
    private func replay(_ node: Node, _ above: Replay, _ usual: Derivation, _ choice: Reading, at index: Int, _ budget: Budget) -> Replay {
        var state = usual
        if case .changed(let other) = above { state = other } else if let line = node.line, let parsed = node.parsed {
            // The parser never came to this choice.
            if parsed.ambiguities.isDisjoint(with: choice) { return .same }
            if case .line(let again) = read(line.latex, from: usual, choice), again.saysTheSame(as: parsed) { return .same }
        }
        guard let line = node.line, let other = outcome(line.latex, at: index, from: state, choice, budget) else {
            // A choice that makes nonsense of a line is no choice.
            return node.isRead ? .impossible : .changed(state.broken())
        }
        // x(x+3) = 10 follows from \log x+\log(x+3) = 1 with the base 10 only, which settles the base.
        if [.naturalLog, .binaryLog].contains(choice), [1, 2].contains(node.finding.rank), other.finding == .silent { return .impossible }
        return other.finding.rank <= node.finding.rank || other.finding.isAccepted ? .changed(other.state) : .impossible
    }

    private enum Reader {
        case line(Line)
        /// Words, or the label of an exercise.
        case remark(isLabel: Bool)
        /// Beyond the parser.
        case unknown
        /// This choice makes no sense here.
        case refused
    }

    private func read(_ latex: String, from state: Derivation, _ choice: Reading) -> Reader {
        let reading = state.reading.union(choice)
        var context = state.context
        (context.readsUnits, context.units) = (true, state.units)
        context.isCalculation = state.expression.map { !$0.written.children.isEmpty && $0.written.variables.isEmpty } ?? false
        var line: Line
        do { line = try LineParser.parse(latex, context: context, reading: reading) } catch ParseFailure.remark(let isLabel) { return .remark(isLabel: isLabel) } catch { return .unknown }
        // Two entries in round brackets that are equal to a number
        if line.ambiguities.contains(.vectorIsBinomial), !choice.contains(.vectorIsBinomial), line.mixesShapes(after: state.expression?.written) {
            line = (try? LineParser.parse(latex, context: context, reading: reading.union(.vectorIsBinomial))) ?? line
        }
        // A number is no column, so \binom is the other one of the two here.
        if !reading.isDisjoint(with: [.binomialIsVector, .vectorIsBinomial]), line.mixesShapes(after: state.expression?.written) { return .refused }
        // Nobody copies 2x = 8 only to note the next operation behind it, so 2x = 8:2 is meant as it stands.
        if choice.contains(.noteAtEnd), line.ambiguities.contains(.noteAtEnd), line.steps.count == 1, line.steps[0].claim == state.claim?.written { return .refused }
        return .line(line)
    }

    /// `nil` if it cannot be read.
    func outcome(_ latex: String, at index: Int, from state: Derivation, _ choice: Reading, _ budget: Budget) -> Outcome? {
        var state = state
        if latex.contains("\\text") {
            state.sizes.formUnion(Words.sizes(in: Lexer.tokens(latex) ?? []))
            if let form = WantedForm.asked(latex) { state.page.wanted = form }
        }
        if let isPlain = MatrixLetters.areAnnounced(latex) { (state.letters.areMatrices, state.hasGap) = (true, state.hasGap || !isPlain) }
        switch read(latex, from: state, choice) {
        case .line(let line): return judge(line, latex, at: index, from: state, budget)
        // Words between two steps change nothing, but a label starts the next exercise.
        case .remark(let isLabel): return Outcome(state: isLabel ? state.broken(hasGap: state.hasGap) : state.interrupted(hasGap: state.hasGap))
        case .unknown: return expansion(latex, at: index, from: state, choice, budget)
        case .refused: return nil
        }
    }

    private func judge(_ line: Line, _ latex: String, at index: Int, from start: Derivation, _ budget: Budget) -> Outcome {
        var state = start
        state.page.note(line, latex)
        // x = 3\text{ cm}
        if let use = line.units, use.units.count == 1, use.units[0].isSize, let x = line.steps.last?.claim.chain?.solvedName { state.sizes.insert(x) }
        let above = (state.claim?.written.exprs ?? []) + (state.expression.map { [$0.written] } ?? [])
        let text = line.steps.map(\.latex).joined(separator: " "), style = Style(line.steps.flatMap(\.claim.exprs), above: above, texts: [text, state.latex], units: state.unitVectors ?? UnitVectors(line.steps.flatMap(\.claim.exprs).variables))
        var judge = Judge(state, line: index, budget: budget, style: style)
        if latex.replacingOccurrences(of: "\\;", with: "").contains(";") { judge.notation.separator = ";" }
        var finding = judge.judge(line)
        if let check = UnitCheck(line, before: state) { finding = check.settled(finding) } else if case .wrong = finding, UnitCheck.isInOtherUnit(line, before: state) { finding = .silent }
        finding = finding.written(in: style).knowing(dotsIn: latex).knowing(placesIn: latex)
        judge.state.units = UnitCheck.page(after: line, before: state)
        judge.state.latex = text
        judge.state.sides = line.steps.last?.claim.chain?.exprs.dropLast() ?? []
        judge.state.lastExpr = line.steps.last?.claim.chain?.exprs.last
        judge.state.scope.note(line, latex)
        return Outcome(state: judge.state, finding: finding, amendments: judge.cleared.amendments, ambiguities: line.ambiguities, parsed: line)
    }

    /// A line with a sum that goes on for ever. `nil` if nothing can be said about it.
    private func expansion(_ latex: String, at index: Int, from state: Derivation, _ reading: Reading, _ budget: Budget) -> Outcome? {
        guard let line = Expansion(latex, context: state.context, reading: state.reading.union(reading)) else { return nil }
        var judge = Judge(state, line: index, budget: budget)
        guard let finding = judge.judge(line) else { return nil }
        return Outcome(state: judge.state, finding: finding)
    }
}

extension Derivation {
    /// `z+3 = 5` has a whole number as its solution, so it is probably meant as it stands.
    var isSensible: Bool {
        guard let chain = claim?.written.chain, chain.isEquation else { return true }
        return Judge(self, line: 0, budget: Budget(milliseconds: 5)).hasWholeRoot(chain.exprs[0], chain.exprs[1])
    }

    /// After a line that could not be read: the next one may still follow from what stands above it.
    func interrupted(hasGap: Bool = true) -> Derivation {
        var state = self
        (state.hasGap, state.isInterrupted) = (hasGap, true)
        return state
    }

    /// Only definitions still count.
    func broken(hasGap: Bool = true) -> Derivation {
        var state = Derivation()
        state.scope = scope
        state.sets = sets
        state.reading = reading
        (state.matrices, state.unitVectors, state.letters) = (matrices, unitVectors, letters)
        (state.limits, state.hasMatrixLetters, state.hasBounds, state.page) = (limits, hasMatrixLetters, hasBounds, page)
        (state.hasOtherArithmetic, state.units) = (hasOtherArithmetic, units)
        state.hasGap = hasGap
        return state
    }
}
