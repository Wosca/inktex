import Foundation

/// Checks written working line by line: whether each line follows from the ones above, and if not, which slip explains it.
///
/// A line is only called wrong when it cannot be right: letters that nothing is known about, notation with two meanings and anything
/// out of reach leave it unmarked.
public final class StepChecker: @unchecked Sendable {
    /// Lines that were checked before are remembered, so that only what changed is looked at again.
    private final class Node {
        let line: MathLine?
        let state: Derivation
        let finding: Finding
        /// Changes to marks further up.
        let amendments: [Int: Amendment]
        /// Another reading of the ink that was used instead.
        let suggestion: String?
        /// Readings that came up in this line.
        let ambiguities: Reading
        unowned let parent: Node?
        var next: [MathLine?: Node] = [:]
        lazy var simplified: String? = state.simplified()

        init(_ outcome: Outcome, line: MathLine?, parent: Node?) {
            (self.line, self.parent) = (line, parent)
            (state, finding, amendments, suggestion, ambiguities) = (outcome.state, outcome.finding, outcome.amendments, outcome.suggestion, outcome.ambiguities)
        }
    }

    enum Amendment: Equatable {
        /// What was missing came later.
        case completed
        /// It only fits with another reading.
        case misread(String)
    }

    struct Outcome {
        var state: Derivation
        var finding = Finding.silent
        var amendments: [Int: Amendment] = [:]
        var suggestion: String?
        var ambiguities: Reading = []
    }

    private let lock = NSLock()
    private var root = Node(Outcome(state: Derivation()), line: nil, parent: nil)
    private var count = 0
    private let milliseconds: Double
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
    public func check(_ lines: [MathLine?]) -> [CheckMark?] {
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
                case .completed: if marks[line]?.level != .misread { marks[line] = CheckMark(level: .correct) }
                case .misread(let latex): marks[line] = CheckMark(level: .misread, hint: "Possible misreading: with $\(latex)$ the next step is right.", kind: .handwriting, suggestion: latex)
                }
            }
        }
        // The last line of a piece of working may still be simplified.
        for i in path.indices where marks[i]?.level == .correct && marks[i]?.note == nil {
            guard i + 1 == path.count || path[i + 1].finding == .silent, let simpler = path[i].simplified else { continue }
            marks[i]?.note = "This can be simplified to $\(simpler)$."
        }
        return marks
    }

    // MARK: One line

    private static let otherArithmetic = ["\\mathbb{Z}_", "\\mathbb{Z}/", "\\mathbb{F}", "\\mid", "\\oplus", "\\otimes", "\\cong", "\\triangleleft", "\\langle a\\rangle", "\\langle g\\rangle", "\\times C_", "{char}", "charF", "charK"]

    private func judge(_ line: MathLine?, at index: Int, after node: Node) -> Outcome {
        guard let line else { return Outcome(state: node.state.broken()) }
        let isOther = node.state.hasOtherArithmetic || Self.otherArithmetic.contains { line.latex.contains($0) }
        var result = marked(line, at: index, after: node)
        if isOther {
            result.state.hasOtherArithmetic = true
            if result.finding.rank > 1 || result.suggestion != nil { (result.finding, result.suggestion, result.amendments) = (.silent, nil, [:]) }
        }
        return result
    }

    private func marked(_ line: MathLine, at index: Int, after node: Node) -> Outcome {
        let budget = Budget(milliseconds: milliseconds)
        let first = outcome(line.latex, at: index, from: node.state, [], budget)
        let hasContext = node.state.claim != nil || node.state.expression != nil
        if let first, first.finding.isSettled || !hasContext && first.finding == .silent { return first }

        // Notation with two meanings: it is only wrong if it is wrong either way.
        if let other = reread(line.latex, first, at: index, after: node, budget), other.finding != .silent || first?.finding != .silent { return other }

        // The ink may have been misread, here or in the line above.
        for latex in line.alternatives.prefix(5) where latex != line.latex {
            guard var other = outcome(latex, at: index, from: node.state, [], budget), other.finding.rank == 1 || other.finding.rank == 2 && first?.finding != .silent else { continue }
            other.suggestion = latex
            return other
        }
        if first?.finding.isAccepted == false, node.finding == .silent, let above = node.line, let parent = node.parent {
            for latex in above.alternatives.prefix(5) where latex != above.latex {
                guard let before = outcome(latex, at: index - 1, from: parent.state, [], budget), before.finding.isAccepted,
                      var other = outcome(line.latex, at: index, from: before.state, [], budget), other.finding.rank == 1 else { continue }
                other.amendments[index - 1] = .misread(latex)
                return other
            }
        }
        return first ?? Outcome(state: node.state.broken())
    }

    private func reread(_ latex: String, _ first: Outcome?, at index: Int, after node: Node, _ budget: Budget) -> Outcome? {
        // The lines that this one builds on, as far as they can be read in two ways.
        var chain: [Node] = [], seen = first?.ambiguities ?? [.labelAtStart, .labelAtEnd]
        var at = node
        while chain.count < 8, let parent = at.parent, at.line != nil, at.suggestion == nil {
            chain.insert(at, at: 0)
            seen.formUnion(at.ambiguities)
            at = parent
        }
        var silent: Outcome?
        let isWrong = first?.finding.isAccepted != true
        func isBetter(_ finding: Finding) -> Bool { finding == .silent || finding.rank == 1 || isWrong && finding.isAccepted }
        for choice in seen.choices {
            if let other = outcome(latex, at: index, from: node.state, choice, budget), isBetter(other.finding) {
                if other.finding != .silent, ![.naturalLog, .binaryLog, .iIsIdentity].contains(choice) { return other }
                silent = silent ?? other
            }
            // The same choice from the first line on that has it.
            guard let start = chain.first(where: { $0.ambiguities.contains(choice) }), var from = replay(chain, from: start, choice, index, budget) else { continue }
            from.reading.formUnion(choice)
            if let other = outcome(latex, at: index, from: from, choice, budget), isBetter(other.finding) {
                if other.finding != .silent, ![.naturalLog, .binaryLog, .iIsIdentity].contains(choice) { return other }
                silent = silent ?? other
            }
        }
        // A choice that an earlier line called for need not hold for every line since.
        for choice in node.state.reading.choices where silent == nil && budget.check() {
            guard let start = chain.lastIndex(where: { $0.ambiguities.contains(choice) }), var from = chain[start].parent?.state else { continue }
            from.reading.subtract(choice)
            for (i, node) in chain[start...].enumerated() {
                guard let line = node.line, let other = outcome(line.latex, at: index - chain.count + start + i, from: from, [], budget), other.finding.isAccepted else { from = from.broken(); continue }
                from = other.state
            }
            if let other = outcome(latex, at: index, from: from, [], budget), isBetter(other.finding) {
                if other.finding != .silent { return other }
                silent = other
            }
        }
        // Two of them at once, such as \log x/2y
        if silent == nil, seen.choices.count > 1 {
            let usual = seen.intersection([.slashTakesProduct, .naturalLog, .functionTakesAll, .functionTakesFirst, .jIsImaginary, .nameIsFunction, .slashInsideFunction]).choices
            for (i, a) in usual.enumerated() {
                for b in usual[(i + 1)...] where silent == nil && budget.check() {
                    let choice = a.union(b)
                    if let start = chain.first(where: { !$0.ambiguities.isDisjoint(with: choice) }), let state = replay(chain, from: start, choice, index, budget), let other = outcome(latex, at: index, from: state, choice, budget), isBetter(other.finding) { silent = other }
                    else if let other = outcome(latex, at: index, from: node.state, choice, budget), isBetter(other.finding) { silent = other }
                }
            }
        }
        guard var result = silent, first != nil || result.state.claim != nil || result.state.expression != nil else { return nil }
        result.finding = .silent
        return result
    }

    /// Reads the lines above again with another choice, or `nil` if one of them only makes sense as it was read.
    private func replay(_ chain: [Node], from first: Node, _ choice: Reading, _ index: Int, _ budget: Budget) -> Derivation? {
        guard let start = chain.firstIndex(where: { $0 === first }), var state = chain[start].parent?.state else { return nil }
        for (i, node) in chain[start...].enumerated() {
            guard let line = node.line, let other = outcome(line.latex, at: index - chain.count + start + i, from: state, choice, budget) else {
                state = state.broken()
                continue
            }
            guard other.finding.rank <= node.finding.rank || other.finding.isAccepted else { return nil }
            state = other.state
        }
        return state
    }

    /// `nil` if it cannot be read.
    private func outcome(_ latex: String, at index: Int, from state: Derivation, _ reading: Reading, _ budget: Budget) -> Outcome? {
        guard var line = try? LineParser.parse(latex, context: state.scope.context, reading: state.reading.union(reading)) else { return nil }
        // Two entries in round brackets that are equal to a number
        if line.ambiguities.contains(.vectorIsBinomial), line.steps.contains(where: { step in Set(step.claim.exprs.map(\.hasMatrix)).count > 1 }) {
            line = (try? LineParser.parse(latex, context: state.scope.context, reading: state.reading.union(reading).union(.vectorIsBinomial))) ?? line
        }
        let hasDecimals = line.steps.contains { $0.claim.exprs.contains(where: \.hasDecimals) }
        var judge = Judge(state, line: index, budget: budget, prefersDecimals: hasDecimals)
        let finding = judge.judge(line)
        return Outcome(state: judge.state, finding: finding, amendments: Dictionary(uniqueKeysWithValues: judge.cleared.map { ($0, .completed) }), ambiguities: line.ambiguities)
    }
}

extension Derivation {
    /// After something that could not be read, only definitions still count.
    func broken() -> Derivation {
        var state = Derivation()
        state.scope = scope
        state.reading = reading
        (state.limits, state.hasMatrixLetters, state.hasBounds) = (limits, hasMatrixLetters, hasBounds)
        state.hasOtherArithmetic = hasOtherArithmetic
        state.hasGap = true
        return state
    }

    /// The end result in a simpler form, if there is one.
    func simplified() -> String? {
        let algebra = Algebra(prefersDecimals: false)
        func simpler(_ e: Expr) -> Expr? {
            guard !e.hasDecimals, !e.usesCalculus, !e.hasMatrix, !e.hasPlusMinus, !e.isComplex, e.size(limit: 60) < 60, let f = algebra.form(e) else { return nil }
            let plain = algebra.expr(f)
            guard plain != e, plain.size(limit: 60) < e.size(limit: 60) else { return nil }
            // Factored and expanded forms are both fine as they are.
            if !e.variables.isEmpty { return plain.terms.count < e.terms.count || e.terms.count == 1 && plain.size(limit: 60) * 2 <= e.size(limit: 60) ? plain : nil }
            return plain
        }
        if let chain = claim?.written.chain, let name = chain.solvedName, let value = chain.right?.expr { return simpler(value).map { "\(name)=\($0.latex)" } }
        if claim == nil, let expression { return simpler(expression.written).map(\.latex) }
        return nil
    }
}
