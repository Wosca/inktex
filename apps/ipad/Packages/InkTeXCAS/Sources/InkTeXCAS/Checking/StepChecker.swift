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
        /// The same line below nothing but its own exercise, and what keeps the nodes above that alive.
        var own: Node?, kept: Node?
        var next: [MathLine?: Node] = [:]
        /// How the page up to here looks with another reading from some line on.
        var replays: [Reading: (start: ObjectIdentifier, result: Replay)] = [:]
        lazy var simplified: String? = state.simplified()
        /// The page up to here with the student's own results, once it is known whether there is one.
        var ownPage: OwnPage??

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
        /// It was the equation that the lines below solve.
        case posed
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

    /// - Parameter milliseconds: How long the search for an explanation of one line may take.
    public init(milliseconds: Double? = nil) {
        #if DEBUG
        self.milliseconds = milliseconds ?? 400
        #else
        self.milliseconds = milliseconds ?? 10
        #endif
    }

    /// Builds the tables that the first page would otherwise wait for, so that all of its time goes into the maths.
    /// Takes a moment: call it in the background when the app starts. Later calls do nothing.
    public static func prepare() { _ = prepared }

    private static let prepared: Void = {
        let checker = StepChecker(milliseconds: 400)
        for page in [
            ["x^{2}-5x+6=0", "(x-2)(x-3)=0", "x=2\\text{ or }x=4"], ["2(x+3)=10", "2x+3=10"], ["\\frac{x}{2}+\\frac{1}{3}", "\\frac{3x+1}{6}"],
            ["f(x)=x^{2}\\sin(x)", "f'(x)=2x\\cos(x)"], ["\\int_{0}^{1}xe^{x}\\,dx", "=[xe^{x}]_{0}^{1}-\\int_{0}^{1}e^{x}\\,dx", "=e-e-1"],
            ["\\ln(x)+\\ln(x-1)=\\ln(6)", "\\ln(2x-1)=\\ln(6)"], ["\\sin^{2}(x)=\\frac{1}{4}", "\\sin(x)=\\frac{1}{2}"], ["-2x<6", "x<-3"],
            ["P(A)=0.3", "P(\\overline{A})=0.6"], ["\\lim_{x\\to 0}\\frac{\\sin(3x)}{x}=1"], ["z^{2}=-4", "z=2i"],
            ["\\begin{pmatrix}1&2\\\\3&4\\end{pmatrix}\\begin{pmatrix}1\\\\1\\end{pmatrix}=\\begin{pmatrix}3\\\\8\\end{pmatrix}"],
        ] { _ = checker.check(page.map { MathLine(latex: $0) }) }
    }()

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
                var (outcome, isOver) = Deadline.limited(milliseconds: 4 * milliseconds) {
                    let usual = judge(line, at: i, after: node)
                    return line.map { tried($0, tested($0, usual, at: i, after: node), at: i, after: node) } ?? usual
                }
                if isOver {
                    outcome = Outcome(state: node.state.broken())
                    outcome.state.rushedLine = i
                } else if let line, node.state.isRushed, outcome.suggestion != nil || !outcome.finding.isSafe(6) || outcome.finding.rank == 3 && !isWrongAlone(line, at: i) {
                    (outcome.finding, outcome.suggestion, outcome.amendments) = (.silent, nil, [:])
                }
                outcome.state.exercises = node.state.exercises
                var own: Node?
                if let line {
                    outcome.state.exercises.enter(Exercises.labels(line.latex, outcome.parsed), at: i)
                    let usual = outcome
                    (outcome, own) = Deadline.limited(milliseconds: 4 * milliseconds) { settled(line, usual, at: i, after: node) }.value
                }
                let new = Node(outcome, line: line, parent: node)
                new.own = own
                node.next[line] = new
                count += 1
                node = new
            }
            path.append(node)
        }
        return marks(path)
    }

    /// `2+3 = 6` is wrong whatever stands above it.
    private func isWrongAlone(_ line: MathLine, at index: Int) -> Bool {
        outcome(line.latex, at: index, from: Derivation(), [], Budget(milliseconds: milliseconds / 2))?.finding.rank == 3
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
                case .goesOn, .posed: marks[line] = nil
                case .misread(let latex): marks[line] = CheckMark(level: .misread, hint: "Possible misreading: with $\(latex)$ the next step is right.", kind: .handwriting, suggestion: latex)
                }
            }
        }
        // A line that was cut short may be what a line above it is waiting for.
        for (i, node) in path.enumerated() where node.state.rushedLine == i {
            for k in 0..<i where marks[k]?.level == .incomplete && !path[k].finding.isSafe(.max) || k == i - 1 && marks[k]?.level == .wrong { marks[k] = nil }
        }
        withhold(&marks, path)
        // The last line of a piece of working may still be simplified.
        for i in path.indices where marks[i]?.level == .correct && marks[i]?.note == nil {
            guard i + 1 == path.count || path[i + 1].finding == .silent, path[i].line.map({ !ChanceRules.isAbout($0.latex) && !Derivation.hasRemainder($0.latex) }) != false, let simpler = path[i].simplified else { continue }
            marks[i]?.note = "This can be simplified to $\(simpler)$."
        }
        for (i, node) in path.enumerated() where marks[i] != nil { marks[i]?.adapt(to: node.state.page, line: node.line?.latex ?? "") }
        return marks
    }

    // MARK: One line

    private static let otherArithmetic = ["\\mathbb{Z}_", "\\mathbb{Z}/", "\\mathbb{F}", "\\oplus", "\\otimes", "\\cong", "\\triangleleft", "\\langle a\\rangle", "\\langle g\\rangle", "\\times C_", "{char}", "charF", "charK"]

    func judge(_ line: MathLine?, at index: Int, after node: Node) -> Outcome {
        // Nobody writes a line of 3000 characters, and the lexer does not read half of that.
        guard let line, line.latex.utf8.count <= 3000 else { return Outcome(state: node.state.interrupted(), isRead: false) }
        // a \mid b, but not \{x \mid x > 2\} or P(A \mid B)
        let isOther = node.state.hasOtherArithmetic || Self.otherArithmetic.contains { line.latex.contains($0) } || LineParser.hasDivides(line.latex)
        var result = marked(line, at: index, after: node)
        result.state.times = ClockTimes.Page()
        (result.state.baseValue, result.state.angle) = (nil, nil)
        if SetAlgebra.isAbout(line.latex, node.state.sets) {
            var algebra = SetAlgebra(node.state.sets)
            let finding = algebra.judge(line.latex)
            result.state.sets = algebra.page
            if let finding {
                (result.finding, result.suggestion, result.amendments) = (finding, nil, [:])
                if finding.rank > 1 { result.suggestion = line.alternatives.prefix(5).first { latex in SetAlgebra(node.state.sets).settles(latex) } }
                return result
            }
        } else { result.state.sets.close() }
        if isOther { result.state.hasOtherArithmetic = true } else if let other = timed(line, result, at: index, after: node) ?? scaled(line, result, at: index, after: node) ?? grown(line, result, at: index, after: node) ?? converted(line, result, at: index, after: node) { return other }
        // \Rightarrow\text{HP}(1|5)
        var isMisfit = false
        // S(0|-4) next to the zeros of y = x^{2}-4
        if case .wrong(let mistake, _, _) = result.finding, [.differentSolution, .coordinates].contains(mistake.kind), node.state.scope.functions.isEmpty { isMisfit = true }
        if !isOther, result.finding == .silent || result.finding.rank == 1 || isMisfit, result.suggestion == nil, line.latex.utf8.last == 41, !node.state.scope.functions.isEmpty || !node.state.graphs.isEmpty {
            let last = ["\\Rightarrow", "\\Longrightarrow", "\\implies", "\\to", "\\rightarrow"].reduce(line.latex) { text, arrow in text.range(of: arrow, options: .backwards).map { String(text[$0.upperBound...]) } ?? text }
            // HP(1|4),\ TP(3|0)
            let parts = last.replacingOccurrences(of: "\\right)", with: ")").replacingOccurrences(of: #"\)\s*\\text\{ ?(and|und|et|or|oder) ?\}"#, with: "),", options: .regularExpression).components(separatedBy: "),"), judge = Judge(result.state, line: index, budget: Budget(milliseconds: 1))
            let found = PointWords.named(parts.indices.map { $0 + 1 < parts.count ? parts[$0] + ")" : parts[$0] }).map { judge.graphPoint($0, result.state) }
            if parts.count < 6, let first = found.compactMap({ $0 }).max(by: { $0.rank < $1.rank }), first.rank == 3 || (result.finding == .silent || isMisfit) && !found.contains(nil) { (result.finding, result.amendments) = (first, [:]) }
        }
        if !isOther, line.latex.contains("\\text{"), result.finding == .silent || result.finding.rank == 1, result.suggestion == nil, let finding = Judge(result.state, line: index, budget: Budget(milliseconds: 1)).featureOfParabola(line.latex, result.state) { (result.finding, result.amendments) = (finding, [:]) }
        // f'(x) > 0 \text{ for } x > 1
        if !isOther, let run = RiseAndFall(line.latex, node.state), case let finding = run.judge(node.state), finding != .silent, !run.hasFormula || finding.rank > 1 && result.finding.rank < 2 {
            return Outcome(state: run.hasFormula ? result.state : node.state, finding: finding)
        }
        // \text{vertical asymptote: }x = 3
        if !isOther, let lines = Asymptotes(line.latex, node.state), case let finding = lines.judge(node.state), finding != .silent, !lines.hasFormula || finding.rank > 1 && result.finding.rank < 2 {
            return Outcome(state: lines.hasFormula ? result.state : node.state, finding: finding)
        }
        // R = 2 below \sum_{n=0}^{\infty}\frac{x^{n}}{2^{n}}
        if !isOther, node.state.scope.values["R"] == nil, let series = ConvergenceRange.series(in: line.latex) ?? node.state.endless.all.last?.expr, let range = ConvergenceRange(series), let finding = range.judge(line.latex, Algebra()), finding != .silent {
            (result.finding, result.suggestion, result.amendments) = (finding, nil, [:])
            return result
        }
        // f''(2) = 6 > 0 \Rightarrow\text{minimum}
        if !isOther, result.finding.rank < 2 || result.finding == .silent, result.suggestion == nil, let point = KindOfPoint(line.latex) {
            let plain = marked(MathLine(latex: point.rest), at: index, after: node)
            if plain.finding.rank > 1 { return plain.elsewhere }
            if let mistake = point.mistake(node.state.scope) { (result.finding, result.amendments) = (.wrong(mistake), [:]) } else if plain.finding.rank == 1, result.finding == .silent { result = plain.elsewhere }
            return result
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
        if !isOther, result.isRead, result.suggestion == nil, let finding = asWritten(line, result.finding, at: index, after: node) {
            (result.finding, result.amendments) = (finding, [:])
            return result
        }
        if !isOther, !isConditional, result.isRead, !result.isRightOtherwise, result.suggestion == nil, result.finding == .silent || result.finding.rank == 1 && result.state.hasOpenLink || isLastLink(result), let slip = nearMiss(line.latex, result, at: index, after: node) { return slip }
        if !isOther, let finding = argumentSlip(result, after: node) { result.finding = finding }
        // [5]_{1}^{3} below \int_{1}^{3}5\,dx has bounds.
        if isOther || result.finding.rank > 1 && Moduli.hasClasses(line.latex) && node.state.expression?.written.contains(where: \.hasBounds) != true, result.finding.rank > 1 || result.suggestion != nil { (result.finding, result.suggestion, result.amendments) = (.silent, nil, [:]) }
        return result
    }

    /// `8:30+0:45 = 9:15` is a calculation with times unless it is right as a division.
    private func timed(_ line: MathLine, _ usual: Outcome, at index: Int, after node: Node) -> Outcome? {
        let page = node.state.times
        guard ClockTimes.isAbout(line.latex, page) else { return nil }
        var times = ClockTimes(page), result = usual
        guard let finding = times.judge(line.latex), times.isCertain || usual.finding.rank != 1 || [1, 2].contains(finding.rank) else {
            guard usual.finding.rank == 3, let latex = ClockTimes.withFractions(line.latex) else { return nil }
            return marked(MathLine(latex: latex), at: index, after: node)
        }
        if usual.finding != .silent || times.isCertain { result = Outcome(state: node.state.interrupted()) }
        (result.finding, result.state.times) = (finding, times.page)
        if page.isOpen, finding.rank == 1, line.latex.first == "=" { result.amendments[index - 1] = .completed }
        if finding.rank > 1 {
            result.suggestion = line.alternatives.prefix(5).first { latex in
                var other = ClockTimes(page)
                return other.judge(latex)?.rank == 1
            }
        }
        return result
    }

    /// Lines on a page with a map: `1:50000` is no calculation that the next line goes on with, and `3.5\text{ cm} \to 1.75\text{ km}` fits the scale or not.
    private func scaled(_ line: MathLine, _ usual: Outcome, at index: Int, after node: Node) -> Outcome? {
        var result = usual
        if let scale = Scales.scale(line.latex) {
            result.state.scale = scale
            // 1:50 below 1:25 is another one.
            if usual.finding.rank == 3, node.line.flatMap({ Scales.scale($0.latex) }) != nil { (result.finding, result.suggestion, result.amendments) = (.silent, nil, [:]) }
            return result
        }
        if let row = Scales.row(line.latex) {
            if let scale = node.state.scale, let finding = Scales.judge(row, scale) {
                result = Outcome(state: node.state.interrupted(), finding: finding)
                if finding.rank > 1 { result.suggestion = line.alternatives.prefix(5).first { Scales.row($0).flatMap { Scales.judge($0, scale) }?.rank == 1 } }
                return result
            }
            // 3\text{ kg}: 6\text{ €} below 1\text{ kg}: 2.50\text{ €}: a table, not always in proportion
            if row.isDivision, !row.areLengths, let above = node.line?.latex, Scales.row(above)?.isDivision == true { return Outcome(state: node.state.interrupted()) }
        }
        guard usual.finding.rank == 3, line.latex.first != "=", let above = node.line?.latex, Scales.scale(above) != nil || Scales.isRatio(above, usedIn: line.latex) else { return nil }
        let start = Node(Outcome(state: node.state.broken()), line: nil, parent: nil)
        return withExtendedLifetime(start) { marked(line, at: index, after: start).elsewhere }
    }

    /// The same number in another form: `1011_{2} = 11`, `30^{\circ}15' = 30.25^{\circ}`, `25^{\circ}\text{C} = 298\text{ K}`, `3.5\text{ million} = 3500000`.
    private func converted(_ line: MathLine, _ usual: Outcome, at index: Int, after node: Node) -> Outcome? {
        var result = usual.finding == .silent ? usual : Outcome(state: node.state.interrupted())
        func settled(_ finding: Finding, _ settles: (String) -> Bool) -> Outcome? {
            guard usual.finding.rank != 1 || finding.rank == 2 else { return nil }
            result.finding = finding
            if finding.rank > 1 { result.suggestion = line.alternatives.prefix(5).first(where: settles) }
            return result
        }
        if let (finding, value) = NumberBases.judge(line.latex, after: node.state.baseValue) {
            result.state.baseValue = value
            return settled(finding) { NumberBases.judge($0, after: node.state.baseValue)?.finding.rank == 1 }
        }
        if let (finding, page) = AngleMinutes.judge(line.latex, after: node.state.angle) {
            result.state.angle = page
            if node.state.angle?.isOpen == true, finding.rank == 1 { result.amendments[index - 1] = .completed }
            return settled(finding) { AngleMinutes.judge($0, after: node.state.angle)?.finding.rank == 1 }
        }
        if let finding = Temperatures.judge(line.latex) { return settled(finding) { Temperatures.judge($0)?.rank == 1 } }
        guard usual.finding.rank != 1 else { return nil }
        guard case let units = SpokenNumbers.inLongUnits(line.latex), let figures = units ?? SpokenNumbers.inFigures(line.latex) else { return nil }
        if units == nil, SpokenNumbers.isSame(figures) { return settled(.correct()) { _ in false } }
        result = marked(MathLine(latex: figures), at: index, after: node)
        guard case .wrong(let mistake, let correction, _) = result.finding else { return units != nil || result.finding.rank == 1 ? result : nil }
        // 1\text{ Billion} = 10^{12} in German
        if line.latex.contains("illion"), let other = SpokenNumbers.inFigures(line.latex, isLongScale: true), other != figures {
            let new = SpokenNumbers.isSame(other) ? settled(.correct()) { _ in false } : marked(MathLine(latex: other), at: index, after: node)
            if let new, new.finding.rank == 1 { return new }
        }
        // A correction in powers of ten would not be in the words of the line.
        result.finding = .wrong(mistake, correction: correction.flatMap { figures.contains("\\cdot 10") && !$0.contains("\\text{") || $0.contains("\\cdot 10") ? nil : $0 })
        return units != nil || SpokenNumbers.isAboutSize(figures) ? result : nil
    }

    /// `1.25 \Rightarrow +25\%`: a factor and its change are not the same number.
    private func grown(_ line: MathLine, _ usual: Outcome, at index: Int, after node: Node) -> Outcome? {
        guard line.latex.utf8.contains(37) else { return nil }
        if let row = GrowthFactors.row(line.latex, hasWhole: node.state.page.whole != nil) { return marked(MathLine(latex: row), at: index, after: node) }
        guard let factors = GrowthFactors(line.latex, below: node.line?.latex) else {
            guard usual.finding.rank != 1, let above = node.line?.latex, GrowthFactors.fits(line.latex, below: above) else { return nil }
            return Outcome(state: node.state.interrupted(), finding: .correct())
        }

        guard let finding = factors.judge() else { return nil }
        let start = Node(Outcome(state: node.state), line: node.line, parent: nil)
        var result = factors.isFollowing ? Outcome(state: node.state.interrupted()) : withExtendedLifetime(start) { marked(MathLine(latex: factors.front), at: index, after: start) }
        guard result.finding.rank < 2 else { return result }
        result.finding = finding
        if factors.hasDecimalComma { result.state.page.hasDecimalComma = true }
        if finding.rank > 1 { result.suggestion = line.alternatives.prefix(5).first { GrowthFactors($0, below: node.line?.latex)?.judge()?.rank == 1 } }
        return result
    }

    private func marked(_ line: MathLine, at index: Int, after node: Node) -> Outcome {
        let budget = Budget(milliseconds: milliseconds)
        var result = marked(line, at: index, after: node, budget)
        if budget.isSpent {
            result.state.rushedLine = index
            if !result.finding.isSafe(3) { (result.finding, result.suggestion, result.amendments) = (.silent, nil, [:]) }
        }
        return result
    }

    private func marked(_ line: MathLine, at index: Int, after node: Node, _ budget: Budget) -> Outcome {
        if let other = skipping(line, at: index, after: node, budget) ?? atOnce(line, at: index, after: node, budget) ?? thrownOut(line, at: index, after: node, budget) { return other }
        var first = outcome(line.latex, at: index, from: node.state, [], budget)
        if let finding = belowDots(line.latex, at: index, after: node, budget) { first?.finding = finding }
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
            if isSilent, !hasContext, !names(in: latex).isStrictSubset(of: letters) || first?.state.isSensible == true && first?.parsed.map({ Misreading.endsInLetter($0, line.latex) }) != true { continue }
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

    /// `=\frac{1}{1-x}` below `1+x+x^{2}+\cdots`, or `S = 2` below `S = 1+\frac{1}{2}+\frac{1}{4}+\cdots`: what the sum above is
    private func belowDots(_ latex: String, at index: Int, after node: Node, _ budget: Budget) -> Finding? {
        guard !node.isRead, let above = node.line?.latex, ["dots", "...", "…"].contains(where: above.contains), latex.contains("="), let old = Lexer.tokens(above)?.split(separator: "=", omittingEmptySubsequences: false), let new = Lexer.tokens(latex)?.split(separator: "=", omittingEmptySubsequences: false),
              old.count < 3, new.count < 5, let sum = old.last, sum.last == "\\ldots", new[0].isEmpty || old.count == 2 && new[0] == old[0] else { return nil }
        let start = Lexer.latex(Array(sum)), whole = start + new.dropFirst().map { "=" + Lexer.latex(Array($0)) }.joined()
        guard var finding = outcome(whole, at: index, from: node.state, [], budget)?.finding, finding.rank == 1 || finding.rank == 3 else { return nil }
        if case .wrong(let mistake, let correction?, let above) = finding, correction.hasPrefix(start + "=") { finding = .wrong(mistake, correction: String(correction.dropFirst(start.count + 1)), follows: above) }
        return new[0].isEmpty ? finding : finding.naming(Lexer.latex(Array(new[0])))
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

    /// `\text{not possible}` or `\frac{3}{0}\text{ undefined}` below a value that makes a denominator zero: about that value, not about a matrix product or a limit
    private func thrownOut(_ line: MathLine, at index: Int, after node: Node, _ budget: Budget) -> Outcome? {
        guard case .wrong(let mistake, _, _) = node.finding, mistake.kind == .extraneousSolution, line.latex.count < 80, let word = Lexer.tokens(line.latex).map(Verdicts.plain)?.last, word.first == "\"", Words.verdict(String(word.dropFirst())) == .undefined else { return nil }
        return outcome("\\text{rejected}", at: index, from: node.state, [], budget)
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
        // +(2x+1) = 9 below |2x+1| = 9 is the first of two cases.
        func hasRelation(_ latex: String) -> Bool { latex.contains("=") || Self.hasBound(latex) }
        if isPlus, !isOpen, hasRelation(line.latex), hasRelation(above.latex), let own = outcome(String(start.dropFirst()), at: index, from: node.state, [], budget) {
            let areCases = above.latex.contains("|") || above.latex.contains("\\vert"), inBrackets = ["(", "\\left("].contains { start.dropFirst().drop { $0 == " " }.hasPrefix($0) }
            if own.finding.rank == 1 || areCases && (inBrackets || own.finding.rank == 2) { return own }
        }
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
        if isOpen, !goesOn, let first, first.finding == .silent, first.state.isNewCalculation(at: index), case .wrong(let mistake, _, _) = whole.finding, !mistake.isAboutRule || line.latex.last(where: { $0 != " " }) == "=" || isListed(first, below: node, budget) { return nil }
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

    /// Whether the calculation is of the same kind as the open one above, only with other numbers.
    private func isListed(_ outcome: Outcome, below node: Node, _ budget: Budget) -> Bool {
        guard let old = node.state.expression?.written, let new = outcome.state.expression?.written else { return false }
        return Judge(node.state, line: 0, budget: budget).isSameKindOfTask(old, new)
    }

    /// Most points and commas in numbers are what they look like, most numbers at the end belong to the equation, and a letter that the page uses is hardly a unit, so another meaning has to come out right.
    /// Whether every comma between two digits stands in a point like `A(1,2)`.
    private static func isWithoutDecimalComma(_ latex: String) -> Bool {
        let point = "(^|\\} *|[A-Z]'?(_(\\{[^{}]*\\}|[A-Za-z0-9]))? *=? *)(\\\\left)?\\((-?[0-9.]+, *)+-?[0-9.]+(\\\\right)?\\)"
        return latex.replacingOccurrences(of: point, with: "", options: .regularExpression).range(of: "[0-9](,|\\{,\\})[0-9]", options: .regularExpression) == nil
    }

    private static let unlikely: Reading = [.noteAtEnd, .inverseIsReciprocal, .pointIsTimes, .pointIsThousands, .commaIsThousands, .commaIsList, .letterIsUnit, .factorialIsMark, .zeroIsDegree, .decimalIsLabel, .slashIsOr, .logOfNumber, .rateIsOperator]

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
            // \frac{dy}{dx}4\cos x = 4\sin x: hardly anybody writes an equation for y like this, and the lines below would show it.
            if choice == .rateIsFactor, finding == .silent, case .wrong(let mistake, _, _)? = first?.finding, mistake.weight > 2 || (chain.compactMap(\.parsed) + [first?.parsed].compactMap { $0 }).contains(where: \.hasRateOfCurve) { return false }
            // The y of the exercise above has nothing to do with it, and the slip has a name.
            if choice == .rateIsOperator, first?.finding.rank == 3, case .wrong(let mistake, _, _) = finding { return mistake.weight >= 5 }
            // 5m = 50cm: with centimetres next to it, m is no letter. And 12m/s for \frac{100m}{8s} is off whatever m and s are.
            if choice == .letterIsUnit || choice == .unitIsProduct, first?.finding == .silent, case .wrong(let mistake, _, _) = finding, mistake.kind == .units || choice == .unitIsProduct && mistake.weight >= 5 && [.coefficient, .arithmetic].contains(mistake.kind) { return true }
            // 4.9t^{2} = 60 is not number 4 with 9t^{2} = 60 because of a value that is only close to that.
            if choice == .decimalIsLabel, case .correct(.some, _) = finding { return false }
            if isClear, finding == .silent, !choice.isEmpty, choice.isSubset(of: [.naturalLog, .binaryLog]) { return false }
            // 2.5\cdot 62\text{ min} = 150\text{ min} is not 155 cut off to some hours, and x = 1.927 is no angle of 1927 degrees.
            if case .correct(let note?, _) = finding, Self.unitSystems.contains(choice) && note.contains(Rounding.cutText) || choice == .pointIsThousands && note.hasPrefix("Write the degree sign") { return false }
            // v = 10:4 = 5 divides. Only x = 10: 4 = 5 below an equation for x puts in a value.
            if choice == .colonIsPunctuation, finding == .silent, isWrong, node.state.claim == nil, latex.range(of: "[0-9}] *: *[0-9]+([.,]|\\{,\\})?[0-9]* *=", options: .regularExpression) != nil { return false }
            // Far-fetched readings only count if they make the line right.
            let isUnlikely = !choice.isDisjoint(with: Self.unlikely) || choice == .unitIsProduct && !mayBeProducts || isImaginary && choice == .iIsVariable || hasVectors && choice == .commaInNumber || Self.unitSystems.contains(choice)
            return isUnlikely ? finding.rank == 1 && !isConfirmed : finding == .silent ? !isConfirmed : finding.rank == 1 || isWrong && finding.isAccepted
        }
        /// Adding \binom{4}{2} and \binom{4}{3} like columns is also a slip that happens with numbers.
        func isTrusted(_ choice: Reading, _ other: Outcome) -> Bool {
            if choice == .pointIsTimes { return node.state.page.hasLowDots || Self.hasLowDots(chain.compactMap(\.line?.latex) + [latex], first?.parsed, below: node.state.expression?.written) }
            return choice == .binomialIsVector ? !other.state.page.hasColumns : ![.naturalLog, .binaryLog, .iIsIdentity, .inverseIsReciprocal].contains(choice)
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
        // v(2) = 20 below s(t) = 5t^{2} is a speed, not v times 2.
        let isMotion = ["v", "a"].contains { latex.hasPrefix($0 + "(") && node.state.motion(behind: $0) != nil }
        // A(-2,3), B(4,-1) are points, and A times -2.3 is nothing that anybody writes down on its own.
        let hasPoints = seen.contains(.commaInNumber) && (first?.state ?? node.state).spots.contains { $0.name != nil } && (chain.filter { $0.ambiguities.contains(.commaInNumber) }.compactMap(\.line?.latex) + [latex]).allSatisfy(Self.isWithoutDecimalComma)
        // The A in 3x+5 = A(x+1)+B is a number.
        let isNumber = node.state.ansatz?.isDone == false
        // \sin^{-1}x = \frac{1}{\sin x} is a slip, not another way to write it.
        let isInverse = seen.contains(.inverseIsReciprocal) && first?.parsed.flatMap { Judge(node.state, line: index, budget: budget).inverseSlip($0, below: node.state) } != nil
        // y = 10^{x} below \log y = x says which logarithm it is.
        let hasPowersOfTen = latex.contains("10^"), isCommon = latex.contains("\\lg") || node.state.page.functions["\\log"] == "\\lg"
        for choice in seen.choices where !(isInverse && choice == .inverseIsReciprocal) && !(hasPowersOfTen && [.naturalLog, .binaryLog].contains(choice)) && !(isCommon && choice == .naturalLog) && !(hasMatrices && [.nameIsFunction, .inverseIsReciprocal].contains(choice)) && !(isCalled && choice == .nameIsFactor) && !(hasPoints && choice == .commaInNumber) && !(isMotion && [.nameIsFactor, .nameIsFunction, .valueIsFactor].contains(choice)) && !(isNumber && choice == .nameIsFunction) {
            // What a letter or \log means and how units are read holds for the whole page.
            let isShared = ([.eIsVariable, .naturalLog, .binaryLog].contains(choice) || !choice.isDisjoint(with: .aboutUnits)) && chain.contains { $0.ambiguities.contains(choice) }
            if !isShared, var other = attempt(choice), isBetter(other.finding, choice) {
                if choice == .pointIsTimes { other.state.page.hasLowDots = true }
                if other.finding != .silent, isTrusted(choice, other) { return other }
                silent = silent ?? other
            }
            // \ln 2x = 3 above x = \frac{3}{\ln 2} was read well.
            if choice == .logOfNumber { continue }
            // The same choice from the first line on that has it.
            guard let start = chain.first(where: { $0.ambiguities.contains(choice) }), let (state, isSame) = replay(chain, from: start, choice, index, budget), isShared || !isSame else { continue }
            var from = state
            from.reading.formUnion(choice)
            if choice == .pointIsTimes { from.page.hasLowDots = true }
            if let other = outcome(latex, at: index, from: from, choice, budget)?.elsewhere, isBetter(other.finding, choice) {
                // = 2.5 below \frac{4.5}{2} is close enough to 2.25 to be a slip.
                if choice == .pointIsTimes, !isTrusted(choice, other) { continue }
                // Nobody goes from \lambda = h/mv to v = m\lambda/h because of (h/m)v.
                if other.finding != .silent, isTrusted(choice, other), choice != .divisorIsLetter {
                    guard choice == .rateIsFactor else { return other }
                    // So it was an equation for y, not a slip in the derivative.
                    var other = other
                    for (i, node) in chain.enumerated() where node.finding.rank == 3 && node.ambiguities.contains(choice) { other.amendments[index - chain.count + i] = .posed }
                    return other
                }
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

    /// Whether `2.3+4.5 = 26` can only be about products: with decimals it would be far off. `1.1+1.1 = 2` may be a slip with decimals as well.
    private static func hasLowDots(_ lines: [String], _ line: Line?, below above: Expr?) -> Bool {
        if lines.contains(where: { $0.range(of: #"(?<![0-9])1\.[0-9]|[0-9]\.1(?![0-9])"#, options: .regularExpression) != nil }) { return false }
        guard let chain = line?.steps.last?.claim.chain else { return true }
        let values = ((chain.left == nil ? above.map { [$0] } ?? [] : []) + chain.exprs).map { $0.number([:]) }
        return zip(values, values.dropFirst()).contains { a, b in abs(a - b) > 0.3 * max(abs(a), abs(b)) }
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
        guard other.finding.rank <= node.finding.rank || other.finding.isAccepted else { return .impossible }
        // X\sim B(50;0.4) says the same in every reading.
        state = other.state
        state.chances = node.state.chances
        return .changed(state)
    }

    enum Reader {
        case line(Line)
        /// Words, or the label of an exercise.
        case remark(isLabel: Bool)
        /// Beyond the parser.
        case unknown
        /// This choice makes no sense here.
        case refused
    }

    func read(_ latex: String, from state: Derivation, _ choice: Reading) -> Reader {
        let reading = state.reading.union(choice)
        var context = state.context
        (context.readsUnits, context.units) = (true, state.units)
        context.isCalculation = state.expression.map { !$0.written.children.isEmpty && $0.written.variables.isEmpty } ?? false
        if latex.contains("{d") || latex.contains("/") && latex.contains("d") { (context.letters, context.formulas) = state.formulas }
        var line: Line
        do { line = try LineParser.parse(latex, context: context, reading: reading) } catch ParseFailure.remark(let isLabel) { return .remark(isLabel: isLabel) } catch { return .unknown }
        // Two entries in round brackets that are equal to a number
        if line.ambiguities.contains(.vectorIsBinomial), !choice.contains(.vectorIsBinomial), line.mixesShapes(after: state.expression?.written, state.scope.values) {
            line = (try? LineParser.parse(latex, context: context, reading: reading.union(.vectorIsBinomial))) ?? line
        }
        // A number is no column, so \binom is the other one of the two here.
        if !reading.isDisjoint(with: [.binomialIsVector, .vectorIsBinomial]), line.mixesShapes(after: state.expression?.written, state.scope.values) { return .refused }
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

    func judge(_ line: Line, _ latex: String, at index: Int, from start: Derivation, _ budget: Budget) -> Outcome {
        var (line, state) = (line, start)
        state.fitPercentages(&line)
        state.page.note(line, latex)
        // x = 3\text{ cm}
        if let use = line.units, use.units.count == 1, use.units[0].isSize, let x = line.steps.last?.claim.chain?.solvedName { state.sizes.insert(x) }
        state.sizes.formUnion(OrdinaryLetters.sizes(line, latex))
        var above = (state.claim?.written.exprs ?? []) + (state.expression.map { [$0.written] } ?? [])
        // x = 3.2 further up, and y = 2x
        above += above.variables.sorted().compactMap { state.scope.values[$0] }.filter(\.hasDecimals)
        let text = line.steps.map(\.latex).joined(separator: " "), style = Style(line.steps.flatMap(\.claim.exprs), above: above, texts: [text, state.latex], units: state.unitVectors ?? UnitVectors(line.steps.flatMap(\.claim.exprs).variables))
        var judge = Judge(state, line: index, budget: budget, style: style)
        if latex.replacingOccurrences(of: "\\;", with: "").contains(";") { judge.notation.separator = ";" }
        var finding = judge.judge(line)
        if let check = UnitCheck(line, before: state) { finding = check.settled(finding) } else if case .wrong = finding, UnitCheck.isInOtherUnit(line, before: state) { finding = .silent }
        // 6 = 2\cdot 2+1 = 5 for a point, or 2\cdot 2+1 = 5 = 6?
        let isOnPurpose = latex.last == "?" && finding.rank != 1 || Judge(start, line: index, budget: budget).isFailedCheck(line)
        finding = isOnPurpose ? .silent : judge.naming(finding, line)
        finding = finding.written(in: style).knowing(dotsIn: latex).knowing(placesIn: latex)
        if case .wrong(_, let correction?, _) = finding, let right = try? LineParser.parse(correction, context: start.context, reading: start.reading), right.repeats(line) {
            finding = .silent
            judge.forgive()
        }
        if case .wrong(let mistake, _, let above) = finding, let better = judge.derivedInside(line, mistake) { finding = .wrong(better.0, correction: better.1, follows: above) }
        if let note = line.rateNote, case .correct(nil, let above) = finding { finding = .correct(note: note, follows: above) }
        judge.state.units = UnitCheck.page(after: line, before: state)
        judge.state.latex = text
        judge.state.sides = line.steps.last?.claim.chain?.exprs.dropLast() ?? []
        judge.state.lastExpr = line.steps.last?.claim.chain?.exprs.last
        judge.state.scope.note(line, latex)
        return Outcome(state: judge.state, finding: finding, amendments: judge.cleared.amendments, ambiguities: line.ambiguities, isRightOtherwise: isOnPurpose, parsed: line)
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
        (state.hasOtherArithmetic, state.units, state.scale) = (hasOtherArithmetic, units, scale)
        state.hasGap = hasGap
        return state
    }
}
