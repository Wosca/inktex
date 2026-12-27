import Foundation

/// What one line turned out to be.
enum Finding: Equatable {
    /// Nothing to say: a new statement, or something out of reach.
    case silent
    case correct(note: String? = nil, follows: Int? = nil)
    case incomplete(Mistake, correction: String? = nil)
    case wrong(Mistake, correction: String? = nil, follows: Int? = nil)

    var rank: Int {
        switch self {
        case .silent: return 0
        case .correct: return 1
        case .incomplete: return 2
        case .wrong: return 3
        }
    }

    /// Whether no other reading of the line has to be tried.
    /// The line itself shows what is wrong, whatever stands above it.
    func isSafe(_ weight: Int) -> Bool {
        switch self {
        case .wrong(let mistake, _, _): return mistake.weight >= weight
        case .incomplete(let mistake, _): return mistake.isNotation
        default: return true
        }
    }

    var isSettled: Bool {
        switch self {
        case .correct: return true
        case .incomplete(let mistake, _): return mistake.isNotation || mistake.kind == .missingConstant
        case .silent, .wrong: return false
        }
    }

    var isAccepted: Bool { if case .wrong = self { return false } else { return true } }

    /// The same with other words in the hint
    func saying(_ words: String, for old: String) -> Finding {
        guard case .wrong(var mistake, let correction, let follows) = self else { return self }
        mistake.hint = mistake.hint.replacingOccurrences(of: old, with: words)
        return .wrong(mistake, correction: correction, follows: follows)
    }

    static func worse(_ a: Finding, _ b: Finding) -> Finding {
        // The one with something to say, if both are fine.
        if case .correct(nil, nil) = a, case .correct = b { return b }
        return b.rank > a.rank ? b : a
    }

    var mark: CheckMark? {
        switch self {
        case .silent: return nil
        case .correct(let note, let follows): return CheckMark(level: .correct, note: note, follows: follows)
        case .incomplete(let mistake, let correction): return CheckMark(level: .incomplete, hint: mistake.hint, kind: mistake.kind, correction: correction)
        case .wrong(let mistake, let correction, let follows): return CheckMark(level: .wrong, hint: mistake.hint, kind: mistake.kind, correction: correction, follows: follows)
        }
    }
}

/// A claim or expression that the next line is measured against: as the student wrote it, and as it should have been.
struct Strand<Value: Equatable>: Equatable {
    var written: Value
    /// Set once a slip was made.
    var truth: Value?
    /// The line with that slip.
    var fault: Int?
    var line: Int
}

/// Everything that is known after some lines. A value, so that other readings of a line can be tried without a trace.
struct Derivation: Equatable {
    var scope = Scope()
    var sets = SetPage()
    var claim: Strand<Claim>?
    var expression: Strand<Expr>?
    /// The first claim of this problem; solutions have to fit it as well.
    var origin: Claim?
    /// An equation that is true for every value, such as `2(x+1) = 2x+2`, if nothing else came since.
    var identity: Strand<Claim>?
    /// Statements that hold together, such as the equations of a system.
    var known: [Chain] = []
    /// The solutions of the system that they make up, one by one.
    var pairs: SolutionPairs?
    /// What was worked out from them.
    var worked: [Worked] = []
    /// What the equation above looked like with its determinant, dot product or length.
    var source: Source?
    /// Wrong results that the lines below go on with.
    var carried: [Carried] = []
    /// Formulas that were rewritten with a slip.
    var versions: [TwoVersions] = []
    /// Wrong values of known functions, as the student goes on with them.
    var calls: [WrongCall] = []
    /// The last side of the line above as it was written, with its letters.
    var lastSide: Side?
    /// The square matrices on the page, for their eigenvalues.
    var matrices: [[[Expr]]] = []
    /// The row reduction that the page is in.
    var rows: Rows?
    var eigen = Eigen()
    /// Values that the student found, right or wrong.
    var found: [String: Expr] = [:]
    /// The line above if it only seemed to contradict the rest.
    var doubted: Int?
    /// Solutions still missing from a line, which a later line may add.
    var pending: [Pending] = []
    /// How notation with two meanings is read on this page.
    var reading: Reading = []
    /// The last line with several letters and `\pm`, of which later lines may take one half each.
    var branches: Claim?
    /// How far the way to the solutions of an equation has got.
    var trail = Trail()
    /// Bounds such as `x > 0` that were given on the page.
    var limits: [Claim] = []
    /// What is known about where something holds.
    var bounds = Bounds()
    /// Letters stand for matrices here: their order matters, and most of what holds for numbers does not.
    var hasMatrixLetters = false
    /// What is known about capital letters without entries.
    var letters = MatrixLetters()
    /// Complex numbers with a name that something was worked out for.
    var usedNumbers: Set<String> = []
    /// The letters for unit vectors, if the page has them.
    var unitVectors: UnitVectors?
    /// The LaTeX of the line above, and its sides but for the last.
    var latex = "", sides: [Expr] = []
    var lastExpr: Expr?
    /// Ends of lines further up, which a line that starts with `=` may go on from.
    var earlier: [Expr] = []
    /// The line says `a = b` for something that could not be checked.
    var hasOpenLink: Bool { openLinks > 0 }
    var openLinks = 0
    /// Nothing could be said about the last link of the line.
    var hasOpenEnd = false
    /// The time was over before a line above was looked at from all sides.
    var isRushed = false
    /// Something above could not be read.
    var hasGap = false
    /// Words or something unreadable stand between the last step and the next one.
    var isInterrupted = false
    /// Groups, residues or finite fields: the usual arithmetic does not count.
    var hasOtherArithmetic = false
    /// There is a definite integral, so an antiderivative on the way to it needs no constant.
    var hasBounds = false
    /// The equation that values are put into, line by line.
    var formula: Chain?
    /// The differential equation that the page works on.
    var flow: Flow? { didSet { scope.moving = flow.map { Set([$0.y] + $0.above.map(\.y)) } ?? [] } }
    /// `y(0) = 3` before the equation itself
    var starts: [Flow.Start] = []
    /// The integral that the page works on.
    var integration = Integration()
    /// What is known about integrals of functions without a formula.
    var areas = KnownAreas()
    /// Partial fractions whose numbers are being worked out.
    var ansatz: PartialFractions?
    /// Derivatives that stand on the page.
    var slopes = Slopes()
    /// The last lines went on from a limit without writing `\lim`.
    var hasBareLimit = false
    /// The congruences that the page works on.
    var congruences: Congruences?
    /// Values that were written down without working them out, such as `m = 2`.
    var given: [String: Expr] = [:]
    /// The expression that is being worked on.
    var task: Task?
    /// The last line of that work, while something else is written next to it.
    var main: Strand<Expr>?
    /// Letters that words call a length, an age or a price
    var sizes: Set<String> = []
    /// Whether words said what the expression stands for: `\text{Mia: }x+4`
    var isNamedPart = false
    /// An expression was worked out below an equation.
    var hasLeftClaim = false
    /// What the last line gave a formula for: `f`, `y`.
    var topic: String?
    /// How many of the known equations belong to a problem that has been solved.
    var solved = 0
    /// The last line that differentiated a formula from above.
    var usedAt = -1
    /// The value of `\int_{0}^{L}A^{2}\sin^{2}(kx)\,dx`, when it is one side of an equation.
    var integral: Expr?
    /// Lines of the form "expression = result" that were right. On such a page the next one is no equation to solve either.
    var results = 0

    struct Task: Equatable {
        var start: Expr
        var steps = 0
        /// Its steps are written with `=` in front.
        var hasEquals = false
    }
    var page = PageStyle()
    /// Numbers that are rounded values of something further up.
    var rough: Set<Rational> = []
    /// `0 < x < a` for `G = x(b-a)`: where the last formula with a name on the left holds.
    var range: [Claim] = []
    /// `\sin\beta = 0.714` for the last line `\sin\beta = \frac{5}{7} = 0.714`
    var rounded: Strand<Claim>?
    /// `3.33` for `x` after `x = \frac{10}{3} = 3.33`
    var roundedValues: [String: Expr] = [:]
    var units = PageUnits()
    /// Chances and distributions
    var chances = ChancePage()

    struct Pending: Equatable {
        var line: Int
        var x: String
        /// To be added, or if `isExtra` to be thrown out.
        var values: [Double]
        var isExtra = false
        var parent: Claim
        /// The cases of `parent` that were found so far.
        var parts: [Claim] = []
        /// `values` are all that is missing, as with angles in an interval.
        var isListed = false
        /// The line only holds the angle of the calculator, which is not in the interval.
        var isOutside = false
    }
}

/// Earlier lines that the present one makes right.
struct Cleared: ExpressibleByArrayLiteral {
    /// What was missing has come, or what was too much is thrown out. A slip in such a line stays one.
    private(set) var completed: Set<Int>
    /// It said something else than it seemed to, like `x < 10` as the second condition below `x > 3`.
    private(set) var accepted: Set<Int> = []
    var count: Int { completed.count }
    var amendments: [Int: StepChecker.Amendment] { Dictionary(completed.map { ($0, .completed) } + accepted.map { ($0, .accepted) }) { $1 } }

    init(arrayLiteral lines: Int...) { completed = Set(lines) }

    mutating func insert(_ line: Int) { completed.insert(line) }
    mutating func formUnion(_ lines: some Sequence<Int>) { completed.formUnion(lines) }
    mutating func remove(_ line: Int) { completed.remove(line) }
    mutating func accept(_ line: Int) { accepted.insert(line) }
}

/// Judges one line after the other.
struct Judge {
    var state: Derivation
    let line: Int
    let algebra: Algebra
    let solver: Solver
    let budget: Budget
    var cleared = Cleared()
    var notation = IntervalNotation()
    /// The line was judged as a derivative or tangent of something on the page.
    var isCalculus = false
    /// What the line above gave a formula for.
    private var above: String?
    /// The conditions of the present step.
    var conditions: [Claim] = []

    init(_ state: Derivation, line: Int, budget: Budget, style: Style = Style()) {
        (self.state, self.line, self.budget) = (state, line, budget)
        algebra = Algebra(style: style)
        algebra.rough = state.rough
        solver = Solver(algebra: algebra)
    }

    var identity: Identity { Identity(algebra: algebra, budget: budget) }
    func tidy(_ e: Expr) -> Expr { algebra.form(e).map(algebra.expr) ?? e }

    /// `\frac{1}{2\sqrt{x}}` and not `\frac{\sqrt{x}}{2x}`: the shorter one of the two ways to write a derivative.
    func shorter(_ e: Expr) -> Expr {
        let (tidied, neat) = (tidy(e), e.neat)
        return neat.latex.count <= tidied.latex.count ? neat : tidied
    }

    mutating func judge(_ all: Line) -> Finding {
        state.openLinks = 0
        state.hasOpenEnd = false
        if !all.tables.isEmpty {
            noteMatrices(.any(all.tables.map { .chain(Chain([Side($0.matrix)], [])) }))
            if let finding = reduce(all) { return finding }
        }
        // A note such as `(1)+(2)`
        guard let main = all.steps.first?.claim else { return .silent }
        let start = state, finding = follow(all)
        var isDoubtful = false
        // "II: x \geq 1" after the case x < 1
        let isNew = all.steps.contains { $0.isLabelled && !$0.isNamedCase && !($0.claim.isAnswer && $0.claim.isBound && start.bounds.part != nil) }, isExpression = main.chain.map { $0.sides.count == 1 || $0.sides[0] == nil } ?? false
        switch finding {
        case .correct:
            state.isInterrupted = false
            return checkedToTheEnd(all, finding, below: start.claim)
        case .silent: return falseNumbers(all) ?? finding
        // The next step may be a new exercise, or rest on a line that could not be read.
        case .wrong(let mistake, _, _):
            isDoubtful = isNew || (start.isInterrupted || !isExpression && start.hasLeftClaim) && mistake.weight < 5
            // y^{2} = x below y = x^{2} and y' = 2x
            if !isCalculus, let claim = start.claim, claim.line < start.usedAt, let chain = main.chain, chain.isEquation, chain.solvedName == nil, !chain.exprs.contains(where: \.hasOpenPart) { isDoubtful = true }
        case .incomplete(let mistake, _): isDoubtful = isNew || start.isInterrupted && !mistake.isNotation && mistake.kind != .missingConstant
        }
        guard isDoubtful else { return finding }
        // It may still be wrong in itself.
        state = start.broken(hasGap: start.hasGap)
        cleared = []
        return follow(all)
    }

    private mutating func follow(_ whole: Line) -> Finding {
        let all = joined(trying(withCases(whole)))
        var result = Finding.silent
        if let number = all.number { state.scope.number = number }
        let start = state
        if let e = state.expression?.written, state.earlier.last != e { state.earlier = state.earlier.suffix(4) + [e] }
        // `z = 1 \Rightarrow w = -i` tries a value, `0 < y < \pi \Rightarrow \sin y > 0` a case. The next line may try another.
        var isCase = false, isGuess = false
        defer {
            if isCase {
                let found = state.found
                state = start
                state.found.merge(found) { $1 }
            }
        }
        if let finding = pair(all) {
            for step in all.steps { notePlace(step.claim) }
            return finding
        }
        let putIn = withPart(all)
        for (i, step) in all.steps.enumerated() {
            if i == 0, let putIn {
                state.claim = Strand(written: all.steps.count > 1 ? .chain(putIn) : step.claim, line: line)
                if all.steps.count > 1 { isCase = true } else { state.known.append(putIn) }
                continue
            }
            let step = withColumns(step)
            if !state.hasMatrixLetters, step.claim.contains(where: \.isMatrixNode), step.claim.exprs.contains(where: \.hasMatrixLetters) { state.hasMatrixLetters = true }
            if step.claim.contains(where: \.isMatrixNode) { noteMatrices(step.claim) }
            if !state.hasBounds, step.claim.contains(where: \.hasBounds) { state.hasBounds = true }
            state.limits += step.conditions.filter { single($0) != nil }
            let before = state
            var finding = bothVersions(step) { $0.judge($1) }
            if finding == .silent, Judge(before, line: line, budget: budget).followsFromPart(step) { finding = .correct() }
            if step.isNoted || step.isPicked, case .incomplete(let mistake, _) = finding, [.lostSolution, .missingPlusMinus].contains(mistake.kind), isSolved(step.claim) {
                // x_{1} = 1 \text{ (guessed)}, x = 4 \text{ is the larger root}: the words may say why there is only one, but it is a solution.
                finding = .silent
            } else if step.isNoted, finding.rank > 1 {
                // Whatever the words around it say, it is something of its own.
                (state, cleared) = (before, [])
                startOver()
                finding = judge(step)
            }
            // \cos x = 2 \text{ is impossible}: the other case may still come, that is no gap in this line.
            if finding.rank == 2, i + 1 < all.steps.count, all.steps[i + 1].claim == .noSolution, isHopeless(step.claim) { finding = .correct() }
            // \frac{d}{dt}(f*g) = f*g' is right for a convolution.
            if all.hasStar, case .wrong(let mistake, _, _) = finding, mistake.kind == .productRule, step.claim.chain?.exprs.dropFirst().contains(where: \.hasUnknownFunction) == true { (state, finding) = (before, .silent) }
            if finding.rank == 1, let result = onlyLinked(step.claim) { finding = result }
            // D = 0 \text{, two different solutions}
            if finding.rank < 2, let count = step.count, !step.isCountOnly, let left = step.claim.chain?.left?.expr, isDiscriminant(left), let verdict = judge(count, needsValue: true), verdict.rank == 3 { finding = verdict }
            finding = carry(finding, step.claim, from: before)
            if finding.rank > 1, isOtherRange(step, before) {
                // G = a(b-x) for x > a, and G = x(b-a) for x < a
                (state, cleared, finding) = (before, [], .silent)
                state.claim = Strand(written: step.claim, line: line)
            }
            if step.claim.chain?.solvedName != nil { state.range = step.conditions.filter(isRange) }
            (state.page.isOpen, state.page.hasOperation) = (step.isOpen, step.hasOperation)
            // x^{2} = 4 \to x = 3 can only mean "so".
            var isAnswer = isSolved(step.claim) && single(step.claim).map { x in before.claim.map { single($0.written) == x && !isSolved($0.written) } ?? false } ?? false
            // u = 4 \to x = \pm 2
            if i > 0, let x = single(step.claim), let u = single(all.steps[i - 1].claim), link(u)?.variables == [x] { isAnswer = true }
            if step.isLoose && !isAnswer || isGuess, !finding.isAccepted { (state, finding) = (before, .silent) }
            if i == 0, all.steps.count > 1, !step.isDerived, step.claim.chains.count == 1, isSolved(step.claim) || step.claim.chain.map({ $0.solvedName != nil && $0.right?.expr.name != nil }) == true, start.claim != nil {
                let isBound = step.claim.contains { (r: Relation) in r.isInequality }
                isGuess = state.hasGap
                if state.bounds.question == nil, finding == .silent || isBound && !finding.isAccepted {
                    finding = .silent
                    state.claim = Strand(written: step.claim, line: line)
                    isCase = state.integration == start.integration && (!all.steps[1].claim.variables.isSubset(of: step.claim.variables) || all.steps[1].claim.variables.isEmpty) || isBound
                }
            }
            // x^{2} = 1 \Rightarrow x = 1: what the end lacks is nearer than the other cases.
            result = result.rank == 2 && finding.rank == 2 && step.isDerived ? finding : Finding.worse(result, finding)
        }
        // 2x = 3, x = 4 for (2x-3)(x+4) = 0: all cases are there, but one is wrong.
        if result.rank == 3 { cleared.remove(line) }
        // x^{2}+7x+10 = 0 below x_{1} = 2, x_{2} = 5 was the next exercise if x_{1} = -2 comes out.
        if result.rank == 1, let last = start.doubted, all.steps.flatMap(\.claim.chains).contains(where: { $0.solvedName?.contains("_") == true }) { cleared.accept(last) }
        if state.doubted == start.doubted { state.doubted = nil }
        return result
    }

    private func isRange(_ claim: Claim) -> Bool { claim.contains { (r: Relation) in r.isInequality } }

    /// Whether a function is given in pieces, and this is the next one.
    private func isOtherRange(_ step: Step, _ before: Derivation) -> Bool {
        let range = step.conditions.filter(isRange)
        guard !range.isEmpty, !before.range.isEmpty, range != before.range, let name = step.claim.chain?.solvedName else { return false }
        return before.claim?.written.chain?.solvedName == name
    }

    mutating func judge(_ step: Step) -> Finding {
        algebra.rough = state.rough
        if !(step.claim.chain?.sides.isEmpty == false && step.claim.chain?.left == nil) { (above, state.topic) = (state.topic, nil) }
        if !state.matrices.isEmpty { seekEigenvalues(step.claim) }
        if state.rows != nil { nameColumns(step.claim) }
        conditions = []
        if let (note, rest) = noteBeforeIntegral(step) { return .worse(judge(note), judge(rest)) }
        if let finding = remark(step) ?? plainComparison(step) ?? numberedPair(step.claim) { return finding }
        if state.flow != nil, let equation = rootsBelowFlow(step.claim) { return judge(step).saying("$\(equation.latex)$", for: "the line above") }
        let (whole, kinds) = parted(renamed(withCurves(step.claim))).withoutKinds(recent.flatMap { single($0.written) }), (claim, bounds) = arranged(whole, step.latex)
        state.limits += kinds
        if state.claim == nil, let chain = claim.chain, chain.isEquation, chain.sides.count == 2, chain.exprs[0].hasIndefiniteIntegral, let finding = generalRule(chain.exprs[0], chain.exprs[1]) { return finding }
        // f'(x) = 2x, m = f'(3) = 9
        if case .all(let all) = claim, case let finding = named(all.filter(isNamedCalculation), step), finding.rank == 3 { return finding }
        for condition in step.conditions where condition.contains(where: \.isMatrixNode) { notePlace(condition) }
        if let finding = numberedCalculation(step) { return finding }
        if let finding = operation(claim, step) ?? taylor(claim) ?? partialFractions(claim, step) ?? derivatives(claim, step) ?? nextTerm(claim, step) ?? flow(claim, step) ?? sideNote(claim, step) { return finding }
        if step.isGiven, !isAssumption(step), !isSubstitution(step.claim) { startOver() }
        if let finding = congruence(claim) { return finding }
        conditions = step.conditions + bounds
        enterCase(claim, step)
        // x = -2: x^{2}+3x = ...
        let unknown = recent.flatMap { single($0.written) }, outside = state.given
        for values in step.conditions.map(plainValues) { state.given.merge(values) { $1 } }
        openIntegral(claim)
        notePlace(claim)
        let before = state, areas = fromKnownAreas(claim)
        var finding = pairOfSystem(claim, step) ?? meetingPoint(claim) ?? putIntoPlane(claim) ?? pair(claim, step) ?? named(claim, step) ?? point(claim, step) ?? judge(claim, step)
        finding = countOnce(step, claim, solvesEarlier(claim, iterated(step, as: claim, finding, from: before), from: before))
        if finding == .silent || finding.isAboutSolving, let known = placed(claim, below: before.claim?.written.chain, isWrong: finding != .silent) { finding = known }
        if finding == .silent, let chain = claim.chain, chain.isEquation, chain.sides.count == 2, let left = chain.left?.expr, left.hasVectorLetters, let right = chain.right?.expr, let rule = vectorRule(left, right) { finding = rule }
        finding = knowingTheAngle(finding, claim, before)
        // \cos\theta = 1-\frac{3}{5} = \frac{2}{5} is right as a calculation.
        if finding == .silent || finding.rank == 1 && claim.chain.map({ $0.sides.count > 2 }) == true || finding.rank == 3 && (step.latex.contains("\\circ") || finding.isVague), let slip = overlooked(claim, step, before: before, isMarked: finding.rank == 3), finding == .silent || slip.rank == 3 {
            finding = slip
            // x \in \{-3, 5\} for x^{2}-2x-15 < 0 may only be on the way to the solution.
            if case .wrong(let mistake, _, _) = slip, mistake.kind == .inequalityRegion, let asked = state.bounds.question { state.bounds.partial.append(.init(line: line, part: claim, whole: asked.written)) }
        }
        if finding.rank < 2, let slip = neverFound(step, before) { finding = slip }
        if finding.rank < 2, let slip = contradiction(claim, step, before) { (finding, state.doubted) = (slip, line) }
        continueIntegral(claim, from: before)
        finding = noteAreas(claim, areas, finding)
        // 2x+1 \text{ for } x = 3, and = 7 in the next line
        if let chain = claim.chain, chain.sides.count == 1 || chain.left?.expr.isOpen == true, let e = chain.exprs.last {
            for values in step.conditions.map(plainValues) where Set(values.keys).isSubset(of: e.variables) { state.found.merge(values) { $1 } }
        }
        // A solution that is tried counts for this line only.
        if let unknown, step.conditions.contains(where: { plainValues($0)[unknown] != nil }) { state.given[unknown] = outside[unknown] }
        return finding
    }

    private mutating func judge(_ chain: Chain, _ step: Step) -> Finding {
        if isFailedCheck(chain) { return .silent }
        if let finding = eigenvector(chain) { return finding }
        if let all = entries(chain) {
            nextSystem(chain)
            return follow(all, step)
        }
        if let finding = partsStep(chain, step) { return finding }
        if let finding = polarForm(chain) { return finding }
        if renames(.chain(chain)) { return .silent }
        if let finding = composed(chain) { return finding }
        if let result = scalarEquation(chain) ?? characteristicPolynomial(chain) { return result }
        guard let result = limits(chain, step) ?? calculus(chain, step) else { return reduced(chain, step) ?? withRoundedValues(chain) { $0.chain(chain, step) } }
        if chain.left != nil { (state.usedAt, isCalculus) = (line, true) }
        return result
    }

    mutating func judge(_ claim: Claim, _ step: Step) -> Finding {
        if let plain = withoutTurns(claim) { return judge(plain, step) }
        if let result = rootFormula(claim) { return result }
        switch claim {
        case .chain(let chain):
            // x = \sin^{-1} 2 = \text{undefined}
            if chain.exprs.count > 1, chain.exprs.last == .quotient(.one, .zero), chain.exprs[0].name != nil, chain.exprs[1...].allSatisfy({ $0.variables.isEmpty && !number($0).isFinite }), let finding = unsolvable(step) { return finding }
            return powerRelation(chain) ?? matrixLetters(chain) ?? amongMatrices(judge(chain, step), chain)
        case .member(let side, let set, _) where !step.isDerived && isKind(side, set):
            state.limits.append(claim)
            return .silent
        case .all(let all) where all.allSatisfy({ $0.chain.map(isAboutMatrices) ?? false }):
            return all.reduce(.silent) { Finding.worse($0, judge($1, step)) }
        // 6+1 = 7, 6\cdot 1 = 6
        case .all(let all) where all.allSatisfy(isCalculation):
            let start = state
            return all.reduce(.silent) { result, part in
                state = start
                defer { state = start }
                let finding = judge(part, step)
                return result == .silent ? finding : Finding.worse(result, finding)
            }
        // A = 3\cdot 4 = 12, U = 2\cdot(3+4) = 14
        case .all(let all) where state.claim == nil && all.allSatisfy(isNamedCalculation):
            let finding = named(all, step)
            define(claim)
            return finding
        case .any(let all) where areMatrixSolutions(all): return .silent
        case .any, .all, .member, .solutionSet, .noSolution, .allReals:
            if case .any(let all) = claim, let finding = workedValues(all, step) { return finding }
            if case .all(let all) = claim { noteFacts(all) }
            define(claim)
            let new = state.scope.resolve(claim)
            // f(x) = x^{2}, g(x) = 2x+3
            if case .all(let all) = new, all.allSatisfy(isIdentity) { return .silent }
            return follow(new, step)
        case .undefined:
            if let finding = unsolvable(step) { return finding }
            guard let expression = state.expression else { return .silent }
            if let result = undefinedLimit(expression.written) { return result }
            // x = 2: \text{undefined} is about the formula above.
            if expression.written.steps == 0 { return .silent }
            return note(identity.compare(expression.written, .quotient(.one, .zero)), expression.written, .quotient(.one, .zero))
        }
    }

    /// `\text{undefined}` or `x = \text{undefined}` below `x^{2} = -4`: there is no solution. What else it may mean below an equation is not clear.
    private mutating func unsolvable(_ step: Step) -> Finding? {
        guard let claim = state.claim, let old = claim.written.chain, old.isEquation, old.solvedName == nil || old.right.map { !number($0.expr).isFinite } == true, single(claim.written) != nil, claim.line >= state.expression?.line ?? 0 else { return nil }
        let before = state, finding = follow(.noSolution, step)
        if finding.rank == 1 { return finding }
        state = before
        return .silent
    }

    /// `2\cdot 3 = 6`, where all is known
    private func isCalculation(_ claim: Claim) -> Bool {
        guard let chain = claim.chain, chain.sides.count > 1, chain.left != nil, chain.relations.allSatisfy(\.claimsEquality) else { return false }
        let known = chain.exprs.map(state.scope.resolve)
        return known.variables.isEmpty && !known.contains { $0.hasUnknownFunction || $0.hasMatrix } && known.contains { $0.steps > 0 }
    }

    /// `A = 3\cdot 4 = 12`
    private func isNamedCalculation(_ claim: Claim) -> Bool {
        guard let chain = claim.chain, chain.sides.count == 3, chain.left?.expr.name != nil, chain.relations.allSatisfy(\.claimsEquality) else { return false }
        let known = chain.exprs.dropFirst().map(state.scope.resolve)
        return known.variables.isEmpty && !known.contains { $0.hasUnknownFunction || $0.hasMatrix } && chain.exprs[1].rational == nil
    }

    /// Several of these next to each other, each on its own
    private func named(_ all: [Claim], _ step: Step) -> Finding {
        all.reduce(.silent) { result, part in
            var judge = self
            let finding = judge.judge(part, step)
            return result == .silent ? finding : Finding.worse(result, finding)
        }
    }

    /// `\text{let } u = x^{2}` in the middle of an equation in `x`
    private func isSubstitution(_ claim: Claim) -> Bool {
        guard let chain = claim.chain, chain.isEquation, let old = state.claim?.written, let x = single(old), !isSolved(old) else { return false }
        return zip(chain.exprs, chain.exprs.reversed()).contains { name, value in name.name != nil && name.name != x && value.variables == [x] }
    }

    mutating func startOver() {
        (state.claim, state.expression, state.origin, state.known, state.worked, state.found) = (nil, nil, nil, [], [], [:])
        (state.task, state.main, state.hasLeftClaim, state.given, state.pending, state.earlier) = (nil, nil, false, [:], [], [])
        (state.solved, state.usedAt, state.bounds, state.trail, state.congruences, state.rough, state.rounded) = (0, -1, Bounds(), Trail(), nil, [], nil)
        (state.formula, state.areas) = (nil, KnownAreas())
    }

    /// `x_{1} = 2, x_{2} = 3` are two values of the `x` above, and `L = \{2, 3\}` is its solution set.
    func renamed(_ claim: Claim) -> Claim {
        // x_{1} = 3 also belongs to z = 9 with z = x^{2}.
        let names = (recent?.written.variables ?? []).union(state.trail.links.reduce(into: Set<String>()) { $0.formUnion($1.value.variables.union([$1.key])) })
        func base(_ name: String?, isPair: Bool = false) -> String? {
            guard let name, !names.contains(name), let end = name.range(of: "_{"), name.hasSuffix("}"), !isInFormula(name) else { return nil }
            let plain = String(name[..<end.lowerBound]), index = String(name[end.upperBound...].dropLast())
            let all = index.split(whereSeparator: { [",", ";", "/", "|", " "].contains($0) })
            // On the first line, only x_{1,2} = 2\pm 3 is sure to mean two values of x.
            if index == "\\pm" || all.count > 1 && all.allSatisfy({ Int($0) != nil }) { return names.contains(plain) || isPair ? plain : nil }
            return names.contains(plain) && (["+", "-"].contains(index) || Int(index) != nil) ? plain : nil
        }
        switch claim {
        case .chain(let chain):
            // A_{1} = RQ is another matrix than A.
            if state.hasMatrixLetters || chain.exprs.contains(where: \.hasMatrix) { return claim }
            // x_{1,2}^{2} = 9
            if let left = chain.left?.expr, left.name == nil, left.variables.count == 1, let name = left.variables.first, let plain = base(name) {
                return .chain(Chain([Side(left.replacing(name, with: .variable(plain)))] + chain.sides.dropFirst(), chain.relations, modulus: chain.modulus))
            }
            guard let plain = base(chain.left?.expr.name, isPair: chain.exprs.contains(where: \.hasPlusMinus)) else { return claim }
            // x_{1} = x_{2} = 3
            let count = chain.sides.prefix { $0.map { base($0.expr.name) == plain } == true }.count, first = max(count - 1, 0)
            // x_{2} = 7-x_{1} = 3 below x_{1} = 4
            let numbers = numbers(of: plain), sides = chain.sides.dropFirst(first + 1).map { side in side.map { $0.expr.variables.isDisjoint(with: numbers.keys) ? $0 : Side($0.expr.replacing(numbers), latex: $0.latex) } }
            return .chain(Chain([Side(.variable(plain), latex: plain)] + sides, Array(chain.relations.dropFirst(first)), modulus: chain.modulus))
        case .all(let all):
            // x_{1} = \frac{7+1}{2} = 4, x_{2} = \frac{7-1}{2} = 3
            let new = all.map(renamed), names = Set(new.map { $0.chain.flatMap { $0.relations.allSatisfy(\.claimsEquality) ? $0.left?.expr.name : nil } })
            if new != all, names.count == 1, !names.contains(nil) { return .any(new) }
            return .all(new)
        case .any(let all): return .any(all.map(renamed))
        case .member(let side, let set, false):
            if let name = side.expr.name, !names.contains(name), ["L", "S", "M", "\\mathbb{L}"].contains(name) { return renamed(.solutionSet(set)) }
            return claim
        // \{5\} below x^{2} = 25
        case .solutionSet(.finite):
            guard let x = (recent?.written).flatMap(single) ?? state.trail.claims.last(where: { single($0.written) != nil }).flatMap({ single($0.written) }) else { return claim }
            // L = \{-2, 2\} below u = 4 with u = x^{2} is about x.
            if let y = link(x).flatMap({ $0.variables.count == 1 ? $0.variables.first : nil }), recent.map({ fit($0.written, claim.about(x)) }) != .same { return claim.about(y) }
            return claim.about(x)
        default: return claim
        }
    }

    /// The `P_{0}` in `P = P_{0}e^{kt}` is no value of P.
    private func isInFormula(_ name: String) -> Bool {
        state.scope.values.values.contains { $0.depends(on: name) } || state.slopes.curves.values.contains { $0.depends(on: name) } || state.scope.functions.values.contains { $0.body.depends(on: name) }
    }

    /// `x_{2} \text{ is no solution}` with the value that the page gives it.
    func valued(_ claim: Claim) -> Claim {
        guard let chain = claim.chain, chain.sides.count == 1, let name = chain.left?.expr.name, let value = state.trail.values[name] else { return claim }
        return .chain(Chain(.variable(name), .equal, value))
    }

    // MARK: Definitions

    mutating func define(_ claim: Claim) {
        if case .all(let all) = claim { all.forEach { define($0) } }
        guard case .chain(let chain) = claim, chain.sides.count >= 2, chain.relations[0].claimsEquality, let left = chain.left?.expr, let right = chain.sides[1]?.expr else { return }
        // x^{2}+1 = f(x), vx = y
        if chain.sides.count == 2, left.name == nil, isDefined(right, by: left) { return define(right, left) }
        define(left, difference(left, right, chain) ?? formula(chain, right))
    }

    /// `x^{2}-x-2` for `h(x) = f(x)-g(x) = x^{2}-x-2`
    private func difference(_ left: Expr, _ right: Expr, _ chain: Chain) -> Expr? {
        guard chain.sides.count > 2, case .apply(let name, 0, let places) = left, right.hasUnknownFunction, state.scope.resolve(right).hasUnknownFunction, !right.contains(where: { if case .apply(name, _, _) = $0 { return true } else { return false } }) else { return nil }
        return chain.sides.dropFirst(2).last { side in side.map { !$0.expr.hasUnknownFunction && !$0.expr.usesCalculus && places.contains { $0.name.map(side!.expr.depends) == true } } == true }??.expr
    }

    private func isDefined(_ new: Expr, by body: Expr) -> Bool {
        if case .apply(let name, 0, let arguments) = new { return !arguments.isEmpty && arguments.allSatisfy { $0.name.map(body.depends) ?? false } && !body.hasUnknownFunction && state.scope.functions[name] == nil }
        guard let flow = state.flow, new.name != nil, !body.usesCalculus else { return false }
        return body.depends(on: flow.x) || body.depends(on: flow.y)
    }

    /// `3x^{2}` for `g(x) = f'(x) = 3x^{2}`, and `x^{2}+C` for `f(x) = \int 2x\,dx = x^{2}+C`: the result is easier to go on with.
    func formula(_ chain: Chain, _ right: Expr) -> Expr {
        let isIntegral = right.hasIndefiniteIntegral, isSlope = right.contains { if case .derivative = $0 { return true } else if case .apply(_, 1..., _) = $0 { return true } else { return false } }
        guard isIntegral || isSlope, let last = chain.sides.dropFirst(2).last(where: { $0?.expr.usesCalculus == false })??.expr, isIntegral || !last.variables.isEmpty else { return right }
        return last
    }

    private mutating func define(_ left: Expr, _ right: Expr) {
        if case .apply(let name, 0, let arguments) = left, case let names = arguments.compactMap(\.name), names.count == arguments.count, Set(names).count == names.count {
            let body = state.scope.resolve(right)
            // E[X] = 0 is about one X, y[n] = 0 about all n.
            // m(P_{3}, x) is about one P, and i(\tau) = ... a value of a known i(t).
            if names.count > 1, names.contains(where: { $0.contains("_") }) { return }
            if let known = state.scope.functions[name], known.parameters != names, known.parameters.count == names.count {
                // f(t) = t^{3} after f(x) = x^{2}: the next exercise
                guard names.count == 1, body.variables == Set(names), state.scope.values[names[0]] == nil, !identity.compare(known.body.replacing(known.parameter, with: .variable(names[0])), body, explains: false).isEqual else { return }
            }
            if name.hasSuffix("["), !names.allSatisfy({ ["n", "k", "m", "i", "j", "t", "l", "z"].contains($0) }) { return }
            // \sigma(n) = \prod\frac{p_{i}^{e_{i}+1}-1}{p_{i}-1} and C(x) = \sum C_{n}x^{n}: nothing can be worked out with these.
            if body.contains(where: { if case .series(let a, let k, _, _, _) = $0 { return a.hasUnknownFunction || a.variables.contains { $0.contains("_{") && $0.contains(k) } } else { return false } }) { return }
            // f(x) = g(x) asks where two known functions meet.
            if state.scope.functions[name] != nil, case .apply(let other, 0, arguments) = right, state.scope.functions[other] != nil { return }
            // f(x) = f(x+1) defines nothing.
            guard !body.contains(where: { if case .apply(name, _, _) = $0 { return true } else { return false } }) else { return }
            // u(L) = 1 is a value at one place.
            if body.variables.isDisjoint(with: names), !names.allSatisfy({ ["x", "y", "z", "t", "s", "n", "k", "\\theta", "f", "\\omega"].contains($0) }) { return }
            if let known = state.scope.functions[name], body.variables.isDisjoint(with: names), !known.body.variables.isDisjoint(with: names) {
                // f(x) = 0 asks where that is so. f(x) = 5 could also be the next function.
                if !body.isZero { state.versions = state.versions.filter { $0.name != name } + [TwoVersions(name: name, truth: .init(parameters: names, body: body))] }
                return
            }
            state.scope.functions[name] = .init(parameters: names, body: body)
            state.topic = name
        } else if let name = left.name, !right.depends(on: name), !name.hasPrefix("d") || name.count == 1 {
            // A = LL^{T} and A_{0} = Q_{1}R_{1} say nothing new about a matrix with numbers.
            if state.scope.values[name]?.hasMatrix == true, right.hasMatrixLetters || !right.variables.isEmpty && right.variables.allSatisfy(MatrixLetters.isName) { return }
            state.scope.noteSequence(name, right)
            noteCurve(name, right)
            state.scope.values[name] = state.scope.resolve(right)
            state.topic = name
            if right.variables.isEmpty { state.slopes.facts[name] = .init(value: right, line: line) }
        }
    }

    // MARK: Chains

    mutating func chain(_ chain: Chain, _ step: Step) -> Finding {
        if let result = share(chain) { return result }
        // `3+4\cdot 5 =` and `3+20 = 23` in the next line
        if state.page.isOpen, state.claim == nil, let old = state.expression?.written, let new = chain.left?.expr, chain.relations.first == .equal, old.variables == new.variables, identity.compare(old, new, explains: false).isEqual {
            state.page.isOpen = false
            return self.chain(Chain([nil] + chain.sides, [.equal] + chain.relations), step)
        }
        if let continued = continued(chain, step) { return self.chain(continued, step) }
        let resolved = resolved(chain), sides = resolved.sides
        if sides.count == 1 { return loneExpression(sides[0]!.expr, step) }

        var result = Finding.silent, isUndecided = false
        let start = state
        defer { if sides[0] == nil { state.main = state.expression } }
        if sides[0] == nil {
            // `= ...` goes on from the line above.
            guard let next = sides[1]?.expr, let expression = resumed(next) ?? filledIn(next) ?? anchor(for: next) else {
                if let last = sides[sides.count - 1]?.expr { state.expression = Strand(written: last, line: line) }
                return .silent
            }
            if resolved.relations[0] == .equal, let finding = knownLink(expression.written, next, nil) {
                return sides.count == 2 ? finding : Finding.worse(finding, self.chain(Chain([nil] + chain.sides.dropFirst(2), Array(chain.relations.dropFirst())), step))
            }
            let isEqual = isMeantAsEqual(expression.written, next)
            // [x^{2}]_{0}^{1} = 1+C is no equation for C.
            let isValue = awaitsNumber || expression.written.contains(where: \.hasBounds) && next.variables.allSatisfy(Expr.isConstantOfIntegration)
            if !isEqual, isCondition(expression.written, next), !isValue, identity.movedOut(expression.written, next) == nil, next.isZero || atGivenValues(expression.written) == nil {
                // F = ma, = 2\cdot 3: values are put in.
                if next.steps > 0, let formula = state.claim?.written.chain, formula.left?.expr.name != nil, formula.right?.expr == expression.written { return self.chain(Chain([formula.left] + chain.sides.dropFirst(), chain.relations), step) }
                condition(Chain(expression.written, .equal, next))
                return .silent
            }
            state.task?.hasEquals = true
            state.task?.steps += 1
            // `\geq ...` and `\approx ...` start from here.
            if !resolved.relations[0].claimsEquality || resolved.relations[0] != .equal && !next.variables.isEmpty {
                state.expression = Strand(written: next, line: line)
                state.earlier = []
                return .silent
            }
            let before = state
            result = rewrite(expression, next, isCertain: true, allowsFewer: isEqual, isApproximate: resolved.relations[0] == .approximately)
            // Something may have been worked out in between: the line goes on from an earlier one.
            if !result.isAccepted, before.earlier.contains(where: { identity.compare($0, next, explains: false).isEqual }) {
                state = before
                state.expression = Strand(written: next, line: line)
                result = .correct()
            } else if case .wrong(let mistake, _, _) = result, before.hasGap, mistake.weight < 5 {
                state = before
                state.expression = Strand(written: next, line: line)
                result = .silent
            }
        } else {
            result = first(resolved, chain, step)
            if chain.relations[0].claimsEquality, let left = chain.left?.expr, let right = chain.sides[1]?.expr {
                // x^{2}-4 = f(x)
                if chain.isEquation, chain.sides.count == 2, left.name == nil, case .apply = right, isDefined(right, by: left) { define(right, left) }
                else if result.isAccepted || left.name != nil { define(left, formula(chain, right)) }
            }
            if result == .silent, sides.count > 2, resolved.relations[0] == .equal, let a = resolved.sides[0]?.expr, let b = resolved.sides[1]?.expr, a != b { state.openLinks += 1 }
            isUndecided = result == .silent && sides.count > 2 && (isOpenLink(resolved) || isDoubtful(sides[0]?.expr, sides[1]?.expr))
        }
        let isWork = chain.left.map { $0.expr.name == nil && !$0.expr.isOpen } ?? true && chain.relations.allSatisfy { $0 == .equal }
        // The links behind the first are rewriting: a = b = c.
        for i in 1..<(sides.count - 1) {
            guard let a = sides[i]?.expr, let b = sides[i + 1]?.expr, resolved.relations[i].claimsEquality else { continue }
            if let finding = knownLink(a, b, sides[0]?.expr) {
                result = Finding.worse(result, finding)
                continue
            }
            if let finding = discriminantLink(a, b) {
                state.expression = Strand(written: b, line: line)
                result = Finding.worse(result, finding)
                continue
            }
            if resolved.relations[i] == .equal, let mistake = FormulaMatch.clash(chain.sides[i]?.expr ?? a, chain.sides[i + 1]?.expr ?? b) {
                state.expression = Strand(written: b, line: line)
                result = Finding.worse(result, .wrong(mistake))
                continue
            }
            // f'(x) = 2x-4 = 0 asks where that is so.
            if isCondition(a, b), b.isZero || atGivenValues(a) == nil, !isConstant(a) || asksForLetter(a, b) {
                condition(Chain([sides[i], sides[i + 1]], [.equal]))
                // x^{2}+2x+1-x^{2}+2x-1 = 0 may be meant as the result.
                if isWork, b.isZero, a.terms.count > 2, let form = algebra.form(a), form.isPolynomial, form.top.terms.count < a.terms.count { isUndecided = true }
                continue
            }
            let strand = state.expression.map { $0.written == a ? $0 : Strand(written: a, truth: nil, fault: nil, line: line) } ?? Strand(written: a, line: line)
            let before = state, isFewer = isWork && !b.variables.isEmpty && isElementary(a) && isElementary(b) && !isLimitStep(a, b)
            var finding = rewrite(strand, b, isCertain: true, allowsFewer: isFewer, isApproximate: resolved.relations[i] == .approximately)
            if finding == .silent, resolved.relations[i] == .equal, let constant = never(a, b, identity.compare(a, b, explains: false)) { finding = note(.different(constant), a, b) }
            // \frac{2}{3} = 0.\overline{6} = 0.9
            if finding == .silent, Rounding.areTwoDecimals(a, b, isApproximate: resolved.relations[i] == .approximately), let source = sides[i - 1]?.expr, source.variables.isEmpty, source.decimalValue == nil { finding = rewrite(Strand(written: source, line: line), b, isCertain: true, isApproximate: resolved.relations[i] == .approximately) }
            if resolved.relations[i] != .equal, !finding.isAccepted, !b.variables.isEmpty {
                state = before
                if i == 1, let left = sides[0] { state.claim = Strand(written: .chain(Chain([left, sides[2]], [.equal])), line: line) }
                state.expression = Strand(written: b, line: line)
                continue
            }
            if finding == .silent, a != b, !Notations.hasPlace(chain.latex, a.variables.union(b.variables)), let slip = repair(Chain(a, .equal, b), before, isLink: true) { finding = slip }
            if finding == .silent, a != b {
                state.openLinks += 1
                if i == sides.count - 2 { state.hasOpenEnd = true }
                state.known.append(Chain(a, .equal, b))
                isUndecided = isUndecided || isWork && b.name == nil && b.variables.isSubset(of: a.variables) || isDoubtful(a, b) || resolved.relations[i] == .equal && differs(a, b)
            }
            if !finding.isAccepted, let name = sides[0]?.expr { misjudge(name, b) }
            result = Finding.worse(result, finding)
        }
        // A = B \geq C goes on with C.
        if sides.count > 2, let last = resolved.right?.expr, !last.variables.isEmpty, resolved.relations.last?.isInequality == true, resolved.relations.contains(.equal) { state.expression = Strand(written: last, line: line) }
        if sides.count > 2, result.isAccepted, !isUndecided { conclude(resolved, asked: (start.claim?.written.variables ?? []).union(start.origin?.variables ?? [])) }
        // The student goes on with 6 after a = 2+3 = 6.
        if !result.isAccepted, let name = chain.left?.expr.name, let last = sides[sides.count - 1]?.expr, last.variables.isEmpty { state.scope.values[name] = last }
        guard isUndecided, case .correct = result else { return result }
        // One link holds and the other does not: a slip, unless the first one is an equation of its own.
        guard isWork, let a = sides[0]?.expr, let b = sides[1]?.expr, !isCondition(a, b) || isMeantAsNumber(a, b), case let verdict = measure(a, b), case .different = verdict else { return .silent }
        let end = state
        (state.claim, state.origin, state.known) = (start.claim, start.origin, start.known)
        let finding = finding(verdict, a, b, isCertain: true, allowsFewer: isElementary(a) && isElementary(b))
        guard case .wrong = finding else {
            state = end
            return .silent
        }
        state.expression = Strand(written: sides[sides.count - 1]!.expr, truth: a, fault: line, line: line)
        return finding
    }

    /// `y' = 4u^{3}\cdot 3 = 12(3x+1)^{6}` with a known `u`: the last link does not hold, whatever the first one says.
    private func differs(_ a: Expr, _ b: Expr) -> Bool {
        let (a, b) = (state.scope.resolve(a), state.scope.resolve(b))
        guard !b.variables.isEmpty, b.name == nil, b.variables.isSubset(of: a.variables), !a.hasOpenPart, !b.hasOpenPart, !a.hasMatrix, !b.hasMatrix, case .different = identity.compare(a, b, explains: false) else { return false }
        return true
    }

    /// `\frac{7}{28} = 0.2`: a value that is neither right nor clearly wrong. What comes behind it says nothing about it.
    private func isDoubtful(_ a: Expr?, _ b: Expr?) -> Bool {
        guard let a, let b, a != b, a.variables.isEmpty, !a.hasMatrix, let new = WrittenNumber(b) else { return false }
        let value = number(a), gap = abs(value - new.value)
        // \frac{5}{4} = 1.2 is not rounded, \frac{3}{8} = 0.38 is.
        return a.decimalValue != nil && b.decimalValue != nil || gap > 0.05 * abs(new.value) || abs(new.value) < abs(value) && gap > 0.499 * new.unit
    }

    /// Whether the first link of `a = b = c` is no identity, although both sides are about the same letters.
    private func isOpenLink(_ chain: Chain) -> Bool {
        guard chain.relations[0] == .equal, let a = chain.sides[0]?.expr, let b = chain.sides[1]?.expr, a.name == nil, !isWord(a), !a.isOpen, b.variables.isSubset(of: a.variables), !a.variables.isEmpty else { return false }
        guard case .different = identity.compare(a, b, explains: false) else { return false }
        // b^{2}-4ac = 16-16: the values stand elsewhere.
        return !b.variables.isEmpty || isMeantAsNumber(a, b) || isConstant(a)
    }

    /// `F = 2\cdot 3 = 6` leaves `F = 6`.
    private mutating func conclude(_ chain: Chain, asked: Set<String>) {
        noteRounded(chain)
        // r = \frac{d}{2} = \frac{10}{2} = 5 gives r for A = \pi r^{2} = 25\pi.
        if let name = chain.left?.expr.name, !name.contains("_"), let last = chain.right?.expr, isPlain(last), chain.sides.count > 2, chain.relations.allSatisfy(\.claimsEquality), chain.sides[chain.sides.count - 2]?.expr.variables.isEmpty == true, !asked.contains(name) { (state.found[name], state.given[name]) = (last, last) }
        guard let name = chain.left?.expr.name, let last = chain.right, chain.relations.allSatisfy(\.claimsEquality), last.expr.variables.isEmpty, let current = state.claim, current.line == line, current.written.chain?.solvedName == name else { return }
        state.claim?.written = .chain(Chain([chain.sides[0], last], [chain.relations[0]]))
        state.found[name] = last.expr
        if last.expr.hasDecimals, WrittenNumber(last.expr) != nil, state.scope.values[name].map({ $0 != last.expr }) == true { state.roundedValues[name] = last.expr }
    }

    /// What a line that starts with `=` goes on from: the last expression, or the one before something on the side.
    private func anchor(for new: Expr) -> Strand<Expr>? {
        guard let last = state.expression else { return nil }
        // The links of one line go on from each other.
        guard last.line != line, let main = state.main, main != last, !identity.compare(last.written, new, explains: false).isEqual else { return last }
        return main
    }

    /// `= \lim_{h\to 0}\frac{2xh+h^{2}}{h}` goes on from `\lim_{h\to 0}\frac{f(x+h)-f(x)}{h}` if `f(x) = x^{2}` stands in between.
    private func filledIn(_ new: Expr) -> Strand<Expr>? {
        guard let last = state.expression, let old = state.earlier.last(where: { $0 != last.written }), old.hasUnknownFunction, let name = state.scope.functions.first(where: { $0.value.body == last.written })?.key, old.contains(where: { if case .apply(name, _, _) = $0 { return true } else { return false } }) else { return nil }
        let whole = state.scope.resolve(old)
        guard !whole.hasUnknownFunction, !identity.compare(last.written, new, explains: false).isEqual else { return nil }
        return Strand(written: whole, line: last.line)
    }

    /// Whether `a = b` asks for something: `b` is a number and `a` is not.
    func isCondition(_ a: Expr, _ b: Expr) -> Bool {
        b.variables.isEmpty != a.variables.isEmpty && !a.hasMatrix && !b.hasMatrix && !b.hasPlusMinus && !identity.compare(a, b, explains: false).isEqual && agreeWithinBounds(a, b) != true
    }

    /// With derivatives worked out.
    func worked(_ e: Expr) -> Expr {
        guard e.usesCalculus else { return e }
        return e.map { node in
            switch node {
            case .derivative(let a, let x, let order) where a.depends(on: x):
                let result = (0..<order).reduce(a) { e, _ in e.differentiated(by: x) }
                return result.isUndefined ? node : tidy(result)
            case .evaluated(let a, let x, nil, let to): return a.replacing(x, with: to)
            case .evaluated(let a, let x, let from?, let to) where !a.usesCalculus: return a.replacing(x, with: to) - a.replacing(x, with: from)
            case .integral(let a, let x, let from?, let to?): return a.antiderivative(by: x, algebra).map { $0.replacing(x, with: to) - $0.replacing(x, with: from) } ?? node
            default: return node
            }
        }
    }

    mutating func condition(_ chain: Chain) {
        let chain = Chain(chain.sides.map { $0.map { side in Side(worked(side.expr), latex: side.latex) } }, chain.relations)
        state.claim = Strand(written: .chain(chain), line: line)
        state.origin = .chain(chain)
        state.bounds = state.bounds.renewed(given: nil)
        state.trail = Trail(.chain(chain), line: line)
        state.pending = []
        state.known.append(chain)
        state.expression = nil
    }

    /// Whether something else on the page links these letters, so that two different expressions may still be equal here.
    private func hasFacts(about names: Set<String>) -> Bool {
        // V = \pi r^{2}h = 330 says nothing about r as long as h stands nowhere else.
        var facts = state.known
        func isFree(_ i: Int) -> Bool {
            let others = facts.indices.reduce(into: Set<String>()) { if $1 != i { $0.formUnion(facts[$1].exprs.variables) } }
            return facts[i].exprs.variables.subtracting(names).subtracting(others).count >= facts[i].sides.count - 1
        }
        while let i = facts.indices.first(where: isFree) { facts.remove(at: i) }
        return facts.contains { fact in
            guard !fact.exprs.variables.isDisjoint(with: names) else { return false }
            if case .apply = fact.left?.expr { return false }
            // y = 3x+2 says nothing about x.
            if let name = fact.solvedName, !names.contains(name) { return false }
            return !(fact.isEquation && algebra.form(fact.exprs[0] - fact.exprs[1])?.isZero == true)
        }
    }

    /// The first two sides of `a = b = c`.
    private mutating func first(_ chain: Chain, _ raw: Chain, _ step: Step) -> Finding {
        guard let left = chain.sides[0]?.expr, let right = chain.sides[1]?.expr, let rawLeft = raw.sides[0]?.expr else { return .silent }
        let relation = chain.relations[0], isApproximate = relation == .approximately
        // \sin x \approx x is a formula of its own, x \approx 3.33 an answer.
        if isApproximate, !right.variables.isEmpty || !left.variables.isEmpty && left.name == nil, !identity.compare(left, right, explains: false).isEqual { return approximated(left, right) ?? .silent }
        if left.hasIntegral {
            if let finding = transformed(Strand(written: left, line: line), right, isCertain: true) { return finding }
            // \int k\,dx = kx+C
            if left.isIndefiniteIntegral, left.isOpen {
                let verdict = identity.compare(left, right, explains: false)
                if verdict.isEqual { return .correct() }
                if verdict == .missingConstant, left.variables.subtracting([left.integralLetter!]).isSubset(of: ["a", "b", "k", "m"]) { return note(verdict, left, right) }
            }
        }
        let whole = Claim.chain(chain.sides.count > 2 && chain.relations.contains(where: \.isInequality) ? chain.withoutCalculations : Chain([chain.sides[0], chain.sides[1]], [relation]))
        defer { if state.expression?.line != line || state.expression?.written != right { state.expression = Strand(written: right, truth: nil, fault: nil, line: line) } }
        if !isAside(whole.chain ?? chain) { (state.main, state.task) = (nil, nil) }
        guard relation.claimsEquality else { return follow(whole, step) }
        if relation == .equal, rawLeft == left, let finding = namedNumber(left, right, chain, step) { return finding }
        // x^{2}+3x = 4-6 for x = -2
        if let known = atGivenValues(left), left.name == nil, right.variables.isEmpty, !right.hasMatrix, rawLeft == left, !isStillMissing(whole) {
            let verdict = measure(known, right)
            if verdict.isEqual { return .correct() }
            if case .different = verdict, !right.isZero, right.steps > 0 && right.rational == nil || chain.sides.count > 2 || !hasWholeRoot(left, right) { return note(verdict, known, right) }
        }

        // F(2) = 4+1 for F(x) = x^{2}+C and C = 1. Without a calculation another value may be given.
        if case .apply(_, 0, let places) = rawLeft, places.allSatisfy({ $0.variables.isEmpty }), !left.variables.isEmpty, right.variables.isEmpty, case let value = filled(left, keeping: []), value.variables.isEmpty, !value.hasUnknownFunction, !value.usesCalculus {
            let verdict = measure(value, right)
            if verdict.isEqual { return .correct() }
            if case .different = verdict, right.steps > 0 { return note(verdict, value, right).naming(chain.sides[0]!.latex) }
        }
        // f(3) = 9 is no calculation as long as nobody knows f.
        let isValue = { if case .apply(_, 0, _) = left { return !right.hasUnknownFunction && (state.claim == nil || state.claim?.written.chain?.exprs.first == left) } else { return false } }()
        if left.variables.isEmpty, right.variables.isEmpty, !isValue, !left.hasMatrix, !right.hasMatrix || left.isMatrixNode {
            // Two numbers: a calculation, or the end of an equation without solutions.
            let verdict = identity.compare(left, right, isApproximate: isApproximate)
            if rawLeft != left, !verdict.isEqual, isElsewhere(rawLeft, verdict, step) {
                if let (name, x) = signature(rawLeft) { state.scope.functions[name] = .init(parameters: x, body: right) }
                return .silent
            }
            if case .different = verdict, rawLeft == left, let current = state.claim, current.written.chain?.isEquation == true, let x = single(current.written), isHopeless(current.written) {
                return .correct(note: neverTrue(x))
            }
            if relation == .equal, rawLeft == left, let result = remains(whole) { return result }
            if let result = balance(rawLeft, right) { return result }
            // 0.\overline{9} = 1 and f(2) = \frac{1}{2} are more than 1 = 1.
            let isValue = if case .apply = rawLeft { true } else { false }
            if verdict.isEqual, left == right && !step.latex.contains("(9)") && !isValue || left == .power(.i, 2) { return .silent }
            return note(verdict, left, right, isApproximate: isApproximate)
        }
        // \int_{0}^{a}2x\,dx = 16 is an equation for a.
        if right.variables.isEmpty, !right.hasMatrix, !left.variables.isEmpty, left.contains(where: \.hasBounds) {
            let value = tidy(worked(left))
            guard !value.usesCalculus else { return .silent }
            state.integral = value
            let equation = Chain([Side(value), chain.sides[1]], [relation])
            if state.claim != nil { return follow(.chain(equation), step) }
            condition(equation)
            return .silent
        }
        if asksForLetter(left, right) {
            let equation = Chain([Side(tidy(worked(left))), chain.sides[1]], [relation])
            if state.claim != nil { return follow(.chain(equation), step) }
            condition(equation)
            return .silent
        }
        // Something that has to be worked out: a derivative, a value of f, a determinant.
        let isKnown = rawLeft != left && !(raw.sides[0]?.expr.name != nil && left.hasMatrix && state.scope.values[raw.sides[0]!.expr.name!] == right)
        if isKnown || left.usesCalculus && right.isZero && !isEquationWithDerivative(left, right) || left.contains(where: { if case .determinant = $0 { return true } else { return false } }), isCondition(left, right), !isKnown || !isConstant(left) {
            // f(x) = 5, but f(x+1)-f(x) = 3 holds for all x or for none.
            condition(Chain([chain.sides[0], chain.sides[1]], [.equal]))
            return .silent
        }
        if left.usesCalculus && !isEquationWithDerivative(left, right) || isKnown || left.contains(where: { if case .determinant = $0 { return true } else { return false } }) {
            let verdict = measure(left, right)
            // i(t) = I_{0}e^{-t/\tau} for i(t) = I_{0}e^{-Rt/L} with \tau = \frac{L}{R}
            if isKnown, !verdict.isEqual, let own = withFacts(right, besides: left), measure(left, own).isEqual { return .correct() }
            if isKnown, !verdict.isEqual, asksWhere(rawLeft, raw.sides[1]?.expr) {
                condition(Chain([chain.sides[0], chain.sides[1]], [.equal]))
                return .silent
            }
            if isKnown, !verdict.isEqual, let name = isRedefined(rawLeft, right, verdict) {
                let other = state.scope.functions.filter { $0.value.body.contains { $0.isOpen } }
                startOver()
                state.scope.values[name] = nil
                for name in other.keys { state.scope.functions[name] = nil }
                return .silent
            }
            if isKnown, !verdict.isEqual, isElsewhere(rawLeft, verdict, step) {
                if case .function = definition(of: rawLeft), let (name, x) = signature(rawLeft) { state.scope.functions[name] = .init(parameters: x, body: right) }
                return .silent
            }
            if verdict != .unknown || isKnown {
                if rawLeft.usesCalculus { state.usedAt = line }
                if case .function(let f) = definition(of: rawLeft), f == right { return .silent }
                var finding = note(verdict, left, right)
                if isKnown, finding == .silent, let constant = never(left, right, verdict) { finding = note(.different(constant), left, right) }
                return isKnown ? finding.naming(chain.sides[0]!.latex) : finding
            }
        }
        if left.hasMatrix || right.hasMatrix {
            guard rawLeft.name == nil else { return .silent }
            // \cos\theta = \frac{\vec a\cdot\vec b}{|\vec a||\vec b|} is an equation for \theta.
            if !left.hasMatrix, !left.variables.isEmpty, relation == .equal, case .scalar(let value)? = try? algebra.value(right) { return follow(.chain(Chain(left, .equal, algebra.expr(value))), step) }
            // (t, x) = (t, at) is an equation.
            if case .matrix = left, !left.variables.isEmpty, !identity.compare(left, right, explains: false).isEqual { return .silent }
            return note(measure(left, right), left, right)
        }
        // The expression above, written again with its new form. x+5 = 2(x-5) below \text{in 5 years: }x+5 is an equation.
        if let expression = state.expression, expression.line != line, left.name == nil, state.claim == nil, !(state.isNamedPart && relation == .equal && algebra.form(left - right).map { $0.constant == nil } == true), identity.compare(expression.written, left, explains: false).isEqual {
            if isCondition(left, right) {
                condition(Chain([chain.sides[0], chain.sides[1]], [.equal]))
                return .silent
            }
            remember(identity: Strand(written: whole, line: line), from: whole)
            return note(measure(left, right), left, right)
        }
        if left.name == nil || state.claim != nil {
            if relation == .equal, let finding = rewritten(left, right) ?? rewritten(right, left) ?? wrongDivisor(left, right, step) { return finding }
            let before = state, own = parameter(whole)
            let finding = follow(whole, step)
            if let own, finding == .silent || !finding.isAccepted { return own }
            if finding != .silent { return finding }
            // On its own: an identity, a slip in one, or an equation to be solved.
            guard left.name == nil else { return .silent }
            let after = state
            state = before
            // x^{2}-9 = x^{2}-9 below \frac{x^{2}-9}{x-3} = x+3
            if left == right, let last = state.bounds.identity, recent == last, single(last.written) == single(whole) {
                remember(identity: Strand(written: whole, line: line), from: whole)
                return .correct()
            }
            if relation == .equal, let finding = divided(left, right, step) { return finding }
            var alone = lone(left, right, relation)
            // The line above says more about a slip than the two sides.
            if case .wrong(_, _, let fault)? = alone, let chain = whole.chain, let found = changedSide(chain), found.mistake.weight >= 4 { alone = .wrong(found.mistake, correction: found.latex, follows: fault) }
            if case .correct? = alone {
                if !left.variables.isEmpty { state.results += 1 }
                remember(identity: Strand(written: whole, line: line), from: whole)
            } else { state = after }
            return alone ?? .silent
        }
        return follow(whole, step)
    }

    /// Whether a known function may have another value here: in another case, for a letter of another kind, or where the formula says nothing.
    func isElsewhere(_ left: Expr, _ verdict: Identity.Verdict, _ step: Step) -> Bool {
        if step.conditions.contains(where: { $0.contains { (r: Relation) in r.isInequality } }) { return true }
        // u = x^{2} after u(x) = ... may be another u.
        if let name = left.name, state.scope.functions[name] != nil { return true }
        guard case .apply(let name, 0, let arguments) = left, let f = state.scope.functions[name] else { return false }
        if zip(f.parameters, arguments).contains(where: { x, argument in argument.name.map { $0 != x } == true }) { return true }
        if case .different(let diagnosis?) = verdict, diagnosis.mistake.kind == .divisionByZero { return true }
        return false
    }

    /// `f(x) = g(x)` asks where two known functions meet.
    private func asksWhere(_ left: Expr, _ right: Expr?) -> Bool {
        func isKnown(_ e: Expr) -> Bool { e.contains { if case .apply(let name, _, let arguments) = $0 { return state.scope.functions[name] != nil && arguments.contains { !$0.variables.isEmpty } } else { return false } } }
        guard let right, case .apply(let f, let n, _) = left, isKnown(right) else { return false }
        return !right.contains { if case .apply(f, let m, _) = $0 { return m >= n } else { return false } }
    }

    /// The name of a function or matrix that gets a new formula, because the next exercise uses the same letter.
    /// The formulas on the page put in for letters that only one side has.
    private func withFacts(_ e: Expr, besides other: Expr) -> Expr? {
        let names = e.variables.subtracting(other.variables)
        guard !names.isEmpty else { return nil }
        let chains = state.known + state.trail.claims.flatMap(\.written.chains) + (state.claim?.written.chains ?? [])
        var values: [String: Expr] = [:]
        for chain in chains where chain.isEquation && chain.exprs.count == 2 { if let name = chain.solvedName, names.contains(name), let value = chain.right?.expr, !value.depends(on: name), !value.usesCalculus { values[name] = value } }
        return values.isEmpty ? nil : e.replacing(values)
    }

    private func isRedefined(_ left: Expr, _ right: Expr, _ verdict: Identity.Verdict) -> String? {
        if let name = left.name, case .matrix(let new) = right, case .matrix(let old)? = state.scope.values[name] { return (old + new).joined().allSatisfy(isPlain) ? name : nil }
        guard case .function(let body) = definition(of: left), case .apply(let name, _, _) = left, !right.isOpen else { return nil }
        // F(x) = \int 3x^{2}\,dx asks for the formula in the next line.
        if case .integral = body.unsigned.1, !right.usesCalculus { return nil }
        if above != name { return isRewriting(body, right) ? nil : name }
        if case .different(let diagnosis?) = verdict, diagnosis.isExplained, diagnosis.mistake.weight >= 3, !hasSameShape(body, right), !isAnswer(body) { return nil }
        return isRewriting(body, right) ? nil : name
    }

    private func signature(_ e: Expr) -> (String, [String])? {
        guard case .apply(let name, 0, let arguments) = e, case let names = arguments.compactMap(\.name), names.count == arguments.count else { return nil }
        return (name, names)
    }

    private enum Definition { case none, function(Expr) }
    private func definition(of e: Expr) -> Definition {
        if case .apply(let name, 0, let arguments) = e, let f = state.scope.functions[name], arguments.compactMap(\.name) == f.parameters { return .function(f.body) }
        return .none
    }

    /// `V' = 2\pi rh` for `V = \pi r^{2}h`: nobody says which letter changes. And `y' = 2\pi` for `y = \pi^{2}`, where none does.
    func primed(_ left: Expr, _ right: Expr, _ raw: Chain) -> Finding? {
        guard case .apply(let name, 1, let arguments) = left, arguments.count == 1, let x = arguments[0].name, raw.sides.count == 2, raw.left?.latex.contains("(") != true, !right.usesCalculus,
              let body = state.scope.values[name] ?? state.claim.flatMap({ $0.written.chain?.solvedName == name ? $0.written.chain?.right?.expr : nil }), !body.depends(on: x), !body.usesCalculus, !body.hasMatrix, !body.isOpen else { return nil }
        if body.variables.isEmpty {
            // y = \pm 4 may be a value on a curve, and y' the slope there.
            let others = [state.slopes.source, state.claim?.written.chain] + state.known
            guard !others.contains(where: { $0.map { $0.variables.contains(name) && $0.variables.count > 1 } ?? false }), !body.hasPlusMinus else { return nil }
            guard body.steps > 0, body.rational == nil, !right.isZero, right.variables.isEmpty, case .different(let found?) = identity.compare(.derivative(body, by: x, order: 1), right), found.mistake.kind == .constantRule else { return nil }
            return .wrong(found.mistake, correction: "\(raw.left!.latex)=0")
        }
        guard body.variables.count > 1, body.variables.sorted().contains(where: { identity.compare(body.differentiated(by: $0), right, explains: false).isEqual }) else { return nil }
        return .correct()
    }

    /// `y' + y = 0`, or a derivative of letters that do not depend on the variable: nothing to work out.
    private func isEquationWithDerivative(_ left: Expr, _ right: Expr) -> Bool {
        // \frac{d}{dx}(x^{2}+y^{2}) = \frac{d}{dx}(25): both sides are to be differentiated.
        if case .derivative(let a, let x, _) = left, case .derivative(let b, x, _) = right, a.variables.union(b.variables).count > 1, !identity.compare(left, right, explains: false).isEqual { return true }
        return left.contains { node in
            switch node {
            case .apply(_, let primes, _): return primes > 0
            case .derivative(let a, let x, _): return !a.depends(on: x)
            case .integral(let a, let x, _, _): return !a.depends(on: x) && a.rational == nil && !a.variables.isEmpty
            default: return false
            }
        }
    }

    /// `\frac{3}{2}\sqrt{x} = \frac{3}{2\sqrt{x}}` below `f'(x) = \frac{3}{2}\sqrt{x}-\frac{3}{2\sqrt{x}}`: the derivative is set to zero, nobody says that both sides are the same.
    private func isSlopeAtZero(_ left: Expr, _ right: Expr) -> Bool {
        let slopes = state.slopes.entries.suffix(3).map(\.value.written) + [state.expression?.written].compactMap { $0 }
        return slopes.contains { slope in !slope.variables.isEmpty && slope.variables == left.variables.union(right.variables) && !slope.usesCalculus && Solver.isMultiple(Chain(slope, .equal, .zero), Chain(left, .equal, right)) }
    }

    /// An equation without anything above it. Only slips that leave no sensible equation are pointed out.
    private func lone(_ left: Expr, _ right: Expr, _ relation: Relation) -> Finding? {
        guard relation.claimsEquality, left != right, !isWord(left) || left.variables == right.variables, !isSlopeAtZero(left, right) else { return nil }
        if relation == .equal, left.hasUnknownFunction || right.hasUnknownFunction || left.hasIndefiniteIntegral, let finding = generalRule(left, right) { return finding }
        if relation == .equal, let found = identity.movedOut(left, right) { return .wrong(found.mistake, correction: found.correction) }
        // \int_{a}^{b}f'(x)\,dx = f(b)-f(a)
        if isEquationWithDerivative(left, right) { return left.hasIntegral && identity.compare(left, right, explains: false).isEqual ? .correct() : nil }
        // P^{2} = P and I_{n}^{-1} = I_{n} are about matrices.
        func isPowerOfMatrix(_ e: Expr) -> Bool {
            if case .power(let a, let n) = e { return n.int != nil && isPowerOfMatrix(a) }
            return e.name?.first?.isUppercase == true
        }
        if isPowerOfMatrix(left), isPowerOfMatrix(right) { return nil }
        if relation == .equal, let finding = vectorRule(left, right) { return finding }
        if let mistake = vectorSlip(left, right) { return .wrong(mistake) }
        let verdict = measure(left, right)
        switch verdict {
        case .equal: return .correct()
        case .missingConstant: return state.hasBounds ? .correct() : finding(verdict, left, right, isCertain: true)
        case .different(let diagnosis?):
            // \sqrt{a^{2}} = -a holds for a < 0.
            // a^{0} = 0, \sin^{2}x+\cos^{2}x = 2
            let isValue = right.variables.isEmpty && diagnosis.isExplained && diagnosis.mistake.weight >= 5 && (isConstant(left) || isWrongRule(left, right, diagnosis))
            guard left.variables == right.variables || isValue, !state.limits.contains(where: { limit in limit.contains { (r: Relation) in r.isInequality } && !limit.variables.isDisjoint(with: left.variables) }), isValue || isResult(left, right, diagnosis) else { return nil }
            return finding(verdict, left, right, isCertain: true)
        case .partly: return rootOfSquare(left, right)
        default: return nil
        }
    }

    // MARK: Expressions

    private mutating func loneExpression(_ e: Expr, _ step: Step) -> Finding {
        if let finding = withoutZero(e, step) { return finding }
        // `2x=` below `2x+3 = 11` is not finished.
        if step.isOpen, let claim = state.claim, !e.variables.isEmpty, e.variables.isSubset(of: claim.written.variables) { return .silent }
        defer {
            if state.expression?.line != line { state.expression = Strand(written: e, line: line) }
            state.isNamedPart = step.isNamed
            state.main = state.expression
        }
        let isAnother = !step.isDerived && e.isMatrixNode && (state.main ?? state.expression).map { isPlainMatrix($0.written) } ?? false
        guard let expression = state.main ?? state.expression, state.claim == nil, expression.written != e, !isAnother else {
            // Something is worked out next to an equation, or this is the next exercise.
            if state.claim != nil, !step.isDerived { (state.claim, state.known, state.worked, state.origin, state.hasLeftClaim) = (nil, [], [], nil, true) }
            if !step.isDerived { state.task = .init(start: e) }
            return .silent
        }
        // The answer below `3+4\cdot 5 =` is certainly meant to go with it.
        let isCertain = step.isDerived || state.page.isOpen && !step.isOpen && e.rational != nil || isAsked(expression.written, e)
        let before = state, finding = rewrite(expression, e, isCertain: isCertain)
        guard !isCertain, !finding.isAccepted || finding.rank == 2 else {
            state.task?.steps += 1
            return finding
        }
        let after = state
        state = before
        var isNext = state.isInterrupted || isNextTask(e)
        if case .wrong(let mistake, _, _) = finding, mistake.weight < 3 || isNextInList(expression.written, e, mistake, isOpen: step.isOpen) { isNext = true }
        // 45\% and 120 are two numbers.
        if !isCertain, [expression.written, e].allSatisfy({ ($0.percentage ?? $0).steps == 0 && $0.variables.isEmpty }) || isTable(expression.written, e) { isNext = true }
        guard isNext else {
            state = after
            return finding
        }
        (state.expression, state.earlier, state.task) = (Strand(written: e, line: line), [], .init(start: e))
        return .silent
    }

    /// `1:5` above `2:7`, or `4:6` above `2:12`: lines of a table rather than equal ratios, as the first numbers count up or the second halves when the first doubles.
    private func isTable(_ a: Expr, _ b: Expr) -> Bool {
        guard state.latex.contains(":"), case .quotient(let a, let c) = a, case .quotient(let b, let d) = b, let p = a.rational, let q = c.rational, let r = b.rational, let s = d.rational else { return false }
        return r - p == .one || p * q == r * s
    }

    /// A matrix in which there is nothing to work out.
    private func isPlainMatrix(_ e: Expr) -> Bool {
        guard case .matrix(let rows) = e else { return false }
        return rows.joined().allSatisfy(isPlain)
    }

    /// One expression after another that should have the same value.
    mutating func rewrite(_ strand: Strand<Expr>, _ new: Expr, isCertain: Bool, allowsFewer: Bool = false, isApproximate: Bool = false) -> Finding {
        if let finding = transformed(strand, new, isCertain: isCertain) { return finding }
        let finding = rewritten(strand, new, isCertain: isCertain, allowsFewer: allowsFewer, isApproximate: isApproximate)
        if finding == .silent, isCertain, strand.fault == nil, let result = withUnknownFunction(strand.written, new) { return result }
        if finding == .silent, state.integration.origin != nil { state.integration.isOpen = true }
        return finding
    }

    private mutating func rewritten(_ strand: Strand<Expr>, _ new: Expr, isCertain: Bool, allowsFewer: Bool, isApproximate: Bool) -> Finding {
        let old = strand.written
        let verdict = measure(old, new, isApproximate: isApproximate)
        if case .different(let diagnosis) = verdict {
            // Back on the right track after a slip, or with a value put in.
            if let truth = strand.truth, identity.compare(truth, new, explains: false, isApproximate: isApproximate).isEqual {
                remember([truth], [new], isApproximate)
                state.expression = Strand(written: new, line: line)
                return .correct()
            }
            // \int_{0}^{\ln 2}\frac{1}{u}\,du with the bounds of x: that this one diverges only comes from the slip.
            if strand.fault != nil, old.hasLongSum, (old.divergence ?? old.endlessArea(algebra)) != nil {
                state.expression = Strand(written: new, truth: strand.truth, fault: strand.fault, line: line)
                return .silent
            }
            if !state.found.isEmpty || !state.scope.values.isEmpty, let known = substituted(old), known != old {
                let inner = identity.compare(known, new, isApproximate: isApproximate)
                if inner.isEqual { remember([known], [new], isApproximate) }
                if inner.isEqual || (new.variables.isSubset(of: known.variables) && !new.variables.isSuperset(of: old.variables) && diagnosis?.isExplained != true) {
                    state.expression = Strand(written: new, truth: inner.isEqual ? nil : known, fault: inner.isEqual ? nil : line, line: line)
                    return finding(inner, known, new, isCertain: true)
                }
            }
            // The same once u = 2x and the like are put in.
            let values = state.scope.values.filter { !$0.value.depends(on: $0.key) }
            if !values.isEmpty, !old.variables.union(new.variables).isDisjoint(with: values.keys) {
                let (p, q) = (old.replacing(values).replacing(values), new.replacing(values).replacing(values))
                if p != old || q != new, identity.compare(p, q, explains: false).isEqual {
                    state.expression = Strand(written: new, truth: strand.truth, fault: strand.fault, line: line)
                    return .correct(follows: strand.fault)
                }
            }
            let result = finding(verdict, old, new, isCertain: isCertain, allowsFewer: allowsFewer)
            if case .wrong = result { state.expression = Strand(written: new, truth: strand.truth ?? old, fault: strand.fault ?? line, line: line) }
            else { state.expression = Strand(written: new, line: line) }
            return result
        }
        if verdict == .missingConstant, state.hasBounds {
            state.expression = Strand(written: new, truth: strand.truth, fault: strand.fault, line: line)
            return .correct(follows: strand.fault)
        }
        if verdict == .missingConstant {
            // Go on as if it were there.
            state.expression = Strand(written: new + .variable("C"), truth: strand.truth, fault: strand.fault, line: line)
            return finding(verdict, old, new, isCertain: true)
        }
        state.expression = Strand(written: new, truth: strand.truth, fault: strand.fault, line: line)
        remember([old], [new], isApproximate)
        if old.hasVectorLetters, let mistake = vectorSlip(old, new) { return .wrong(mistake) }
        guard verdict == .equal else { return verdict == .partly ? rootOfSquare(old, new) ?? .silent : .silent }
        return .correct(note: Rounding.remark(old, new, rough: algebra.rough), follows: strand.fault)
    }

    /// With the values found so far put in.
    private func substituted(_ e: Expr) -> Expr? {
        var values = state.found
        for (name, value) in state.scope.values where value.variables.isEmpty && values[name] == nil { values[name] = value }
        guard !values.isEmpty else { return nil }
        return e.replacing(shares(values, in: e))
    }

    /// Whether nothing would be said even if the two differ.
    func isPointless(_ old: Expr, _ new: Expr) -> Bool {
        !new.variables.subtracting(["C", "c", "K", "k"]).isSubset(of: old.variables) || old.contains(where: { $0.isOpen && $0.usesCalculus }) || new.contains(where: \.isOpen) && new.usesCalculus && !old.hasOpenPart
            || old.hasMatrixLetters || new.hasMatrixLetters || old.hasVectorLetters != new.hasVectorLetters
    }

    /// Compares, and only looks for an explanation if it could be shown.
    func measure(_ old: Expr, _ new: Expr, isApproximate: Bool = false) -> Identity.Verdict {
        let verdict = identity.compare(old, new, explains: !isPointless(old, new), isApproximate: isApproximate)
        guard !state.limits.isEmpty, !verdict.isEqual, let agree = agreeWithinBounds(old, new) else { return verdict }
        if agree { return .equal }
        guard case .different(let diagnosis) = verdict else { return verdict }
        return diagnosis.map { $0.mistake.weight >= 5 } == true ? verdict : .unknown
    }

    func finding(_ verdict: Identity.Verdict, _ old: Expr, _ new: Expr, isCertain: Bool, allowsFewer: Bool = false) -> Finding {
        if !verdict.isEqual || old.hasMatrixLetters, old != new, let mistake = vectorSlip(old, new) { return .wrong(mistake) }
        switch verdict {
        case .equal: return .correct()
        case .partly: return rootOfSquare(old, new) ?? .silent
        case .unknown: return .silent
        case .missingConstant: return .incomplete(Mistake(.missingConstant, "Add the constant: $+\\,C$."), correction: Printer.join(new.latex, "+C"))
        case .different(let diagnosis):
            guard let diagnosis else { return backwards(old, new) ?? .silent }
            if let digits = moreDigits(old, new) { return .correct(note: "More exactly, this is $\(digits)$.") }
            // y[n] = b^{n}u[n]: the step only says where it starts.
            if old.hasUnknownFunction || new.hasUnknownFunction, old.withoutSteps != old || new.withoutSteps != new, identity.compare(old.withoutSteps, new.withoutSteps, explains: false).isEqual { return .silent }
            if isPointless(old, new) || isWholeRounding(old, new) { return .silent }
            // With a > b on the page, |a-b| = a-b is fine.
            if [.absoluteValue, .rootOfSquare].contains(diagnosis.mistake.kind), !state.limits.isEmpty { return .silent }
            if diagnosis.mistake.weight < 5 && (old.hasIndexInWave || new.hasIndexInWave || old.countsWithInfinity || new.countsWithInfinity && !new.isInfinite) { return .silent }
            if diagnosis.mistake.weight < 5, old.variables.count > 1, old.variables != new.variables, !old.usesCalculus, !allowsFewer { return .silent }
            if diagnosis.mistake.weight < 5 || old.variables != new.variables, hasFacts(about: old.variables.union(new.variables)) { return .silent }
            // Other letters mean that something else is going on, unless a slip explains it.
            let (a, b) = (old.variables, new.variables)
            // f'(x) = 0 and \int p\,dx = 1 ask for something; they do not claim a result.
            let isResult = old.isSimpleAntiderivative || old.usesCalculus && b.subtracting(["C", "c", "K", "k"]).isSubset(of: a) && !(b.isEmpty && identity.result(old)?.variables.isEmpty != true)
            let isSame = (a == b || isResult || allowsFewer && b.isSubset(of: a)) && !old.hasUnknownFunction && !new.hasUnknownFunction
            guard diagnosis.isExplained && diagnosis.mistake.weight >= 3 || isCertain && isSame else { return .silent }
            if diagnosis.mistake.isNotation { return .incomplete(diagnosis.mistake) }
            return .wrong(diagnosis.mistake, correction: correction(diagnosis, old, new))
        }
    }

    /// `60 = 2\cdot 3\cdot 5`: the calculation stands on the right. Below an equation, `3 = 2-5` may only try out a value.
    private func backwards(_ old: Expr, _ new: Expr) -> Finding? {
        guard WrittenNumber(old) != nil, new.steps > 0, old.variables.isEmpty, new.variables.isEmpty, !old.hasUnknownFunction, !new.hasUnknownFunction, !old.hasMatrix, !new.hasMatrix, !old.isInfinite,
              state.claim.map({ $0.line == line }) ?? true, case .different(let diagnosis?) = identity.compare(new, old), !isPointless(new, old), !isWholeRounding(new, old), moreDigits(new, old) == nil else { return nil }
        return diagnosis.mistake.isNotation ? .incomplete(diagnosis.mistake) : .wrong(diagnosis.mistake)
    }

    /// `\frac{40700}{373}\,J = 109\,J`: rounded to a whole number without a word. Something like `12.25` would have been written out.
    private func isWholeRounding(_ old: Expr, _ new: Expr) -> Bool {
        guard !old.hasMatrix, let written = new.unsigned.1.factors.first(where: { $0.rational != nil })?.int, written > 9, let f = algebra.form(new), !f.isZero, let g = algebra.form(old), let quotient = try? algebra.divide(g, f) else { return false }
        var env = Env()
        let ratio = algebra.expr(quotient), exact = ratio.lanes(&env).v[0] * Double(written)
        return ratio.variables.isEmpty && abs(exact - Double(written)) < 0.5 && (quotient.constant.map { ($0 * Rational(written)).decimalPlaces.map { $0 > 2 } ?? true } ?? true)
    }

    /// `\frac{50000}{8.314}(...) = 0.648` with a last digit that is a little off, because numbers were rounded on the way.
    private func moreDigits(_ old: Expr, _ new: Expr) -> String? {
        guard case .decimal(let value, let places) = new.unsigned.1, places > 0, old.variables.isEmpty, !old.hasMatrix, old.steps >= 3, algebra.form(old)?.constant.map({ $0.decimalPlaces.map { $0 > places + 2 } ?? true }) ?? true else { return nil }
        var env = Env()
        let exact = old.lanes(&env).v[0], written = value.double * (new.unsigned.isNegative ? -1 : 1), gap = abs(exact - written)
        guard gap <= 3 * pow(10, -Double(places)), gap <= 0.005 * abs(exact) else { return nil }
        return Difference.text(exact, places + 1)
    }

    mutating func note(_ verdict: Identity.Verdict, _ old: Expr, _ new: Expr, isApproximate: Bool = false) -> Finding {
        if verdict.isEqual, !old.hasVectorLetters {
            let remark = Rounding.remark(old, new, rough: algebra.rough)
            remember([old], [new], isApproximate)
            return .correct(note: remark)
        }
        let result = verdict == .missingConstant && state.hasBounds ? .correct() : finding(verdict, old, new, isCertain: true)
        if case .wrong = result, case .different(let diagnosis) = verdict { state.expression = Strand(written: new, truth: diagnosis?.right, fault: line, line: line) }
        return result
    }

    /// The right expression in the shape that the student was going for.
    func correction(_ diagnosis: Diagnosis, _ old: Expr, _ new: Expr) -> String? {
        if let written = diagnosis.correction { return written }
        if diagnosis.isOpen { return nil }
        if let right = diagnosis.right, right.isRatio { return right.latex }
        // \ln\frac{5}{2} for \ln 3
        if let right = diagnosis.right, case .function(let name, _) = right, case .function(name, _) = new, right != old, right != new { return right.latex }
        // x\sqrt{x} for x^{2}\sqrt{x}, not \sqrt{x^{3}}
        if let right = diagnosis.right, right.isDrawnRoot, new.isDrawnRoot, !right.hasLooseFactors, right != old, right != new { return right.latex }
        // \frac{1}{x} for e^{-\ln x} = -x
        var right = diagnosis.right ?? old
        if right.hasLogarithm, !new.hasLogarithm, let short = algebra.form(right).map(algebra.expr), !short.hasLogarithm { right = short }
        // x^{2}-x-2-x^{2}+6x-9 for x^{2}-2-x^{2}+6x-9: the middle term is missing, and none of the others is wrong.
        if diagnosis.mistake.kind == .crossTerm, new.terms.count > 3, shape.hasLikeTerms(new), let gap = algebra.form(old - new), gap.isPolynomial, gap.top.terms.count == 1, !new.terms.contains(where: { algebra.form($0) == algebra.form(algebra.expr(gap).negated) }) {
            return Expr.sum([new.terms[0], algebra.expr(gap)] + new.terms.dropFirst()).latex
        }
        guard let result = shape.repaired(old, new) ?? shape.of(right, like: new, after: old) else { return nil }
        let text = result.expr.latex
        if text == old.latex || text == new.latex { return nil }
        return result.isExact ? text : Printer.join(Relation.approximately.rawValue, " " + text)
    }

    var shape: Shape { Shape(algebra: algebra, budget: budget) }
}
