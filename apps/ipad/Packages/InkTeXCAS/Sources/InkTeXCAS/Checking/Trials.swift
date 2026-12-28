import Foundation

/// A value that is only tried: `x = 2` below `x^{3}+x-2 = 0`, if `8+2-2 = 8` and then `x = 1` come next.
struct Trial: Equatable {
    /// The line with the value, which has a mark.
    var line: Int
    /// What the two sides of the equation are for it.
    var left: Double
    var right: Double
    /// The page has worked out that they differ.
    var isShown = false
    var last: Int
}

extension StepChecker {
    private enum Shown {
        /// `8+2-2 = 8`
        case oneSide
        /// `2 = 10`, which nobody takes for true
        case falseEquation
        /// `8 \neq 0` or `4 < 7`
        case unequal
    }
    /// Takes the mark back from a value as soon as the page shows that it was only tried: with `8 \neq 0`, or with the next value after `8+2-2 = 8`. The work then goes on from above it.
    func tried(_ line: MathLine, _ outcome: Outcome, at index: Int, after node: Node) -> Outcome {
        var result = outcome
        result.state.trial = nil
        if var trial = node.state.trial, index - trial.last < 3, let base = above(trial.line, node, index) {
            if let shown = shows(line, trial, node.state) {
                let isUnequal = shown == .unequal
                if isUnequal || outcome.finding.rank == 3 && (shown == .falseEquation || line.latex.first == "=") {
                    result = Outcome(state: base.state, finding: outcome.finding.rank == 3 ? .silent : outcome.finding, amendments: outcome.amendments, parsed: outcome.parsed)
                    if isUnequal { result.amendments[trial.line] = .posed }
                }
                (trial.isShown, trial.last) = (true, index)
                result.state.trial = trial
            } else if isAboutNumbers(outcome) { result.state.trial = trial } else if trial.isShown {
                let isNext = steps(line, base.state).first.flatMap(value) != nil
                var other = judge(line, at: index, after: base)
                if isNext || other.finding.rank < 2 {
                    // One value that was found by trying says nothing about the others yet.
                    if isNext, other.finding.rank == 2 { other.finding = .correct() }
                    other.amendments[trial.line] = .posed
                    other.state.trial = nil
                    result = other
                }
            }
        }
        guard result.finding.rank == 3, result.suggestion == nil, line.latex.utf8.count < 200, line.latex.contains("="), case let steps = steps(line, node.state), steps.count < 3, let new = steps.first.flatMap(value), var trial = trial(new.name, new.value, at: index, node.state) else { return result }
        if steps.count == 2 {
            // x = 2 \Rightarrow 8+2-2 = 8
            guard shows(steps[1], trial, node.state) != nil else { return result }
            trial.isShown = true
            result = Outcome(state: node.state, parsed: outcome.parsed)
        }
        result.state.trial = trial
        return result
    }

    /// The page above a line further up.
    private func above(_ line: Int, _ node: Node, _ index: Int) -> Node? {
        var node: Node? = node
        for _ in line..<index { node = node?.parent }
        return node
    }

    private func steps(_ line: MathLine, _ state: Derivation) -> [Chain] {
        guard line.latex.utf8.count < 200, var tokens = Lexer.tokens(line.latex) else { return [] }
        // =-4 below x = 2
        if tokens.first == "=" { tokens.removeFirst() }
        let steps = (try? LineParser.parse(tokens, context: state.context, reading: state.reading))?.steps ?? [], chains = steps.compactMap(\.claim.chain)
        var seen: Reading = []
        // -4 on its own may also be what is done to both sides.
        if steps.isEmpty, let value = try? ExpressionParser.parse(tokens, context: state.context, reading: state.reading, seen: &seen) { return [Chain([Side(value)], [])] }
        return chains.count == steps.count ? chains : []
    }

    /// 2 and `x` for `x = 2` or `x_{1} = 2`
    private func value(_ chain: Chain) -> (name: String, value: Expr)? {
        guard chain.relations == [.equal], let name = chain.left?.expr.name, let value = chain.exprs.last, value.variables.isEmpty, value.steps < 2, !value.hasPlusMinus else { return nil }
        return (name.range(of: "_{").map { String(name[..<$0.lowerBound]) } ?? name, value)
    }

    private func trial(_ x: String, _ value: Expr, at index: Int, _ state: Derivation) -> Trial? {
        let judge = Judge(state, line: index, budget: Budget(milliseconds: 1))
        guard let problem = judge.problem(x)?.chain, problem.isEquation, problem.exprs.count == 2, problem.solvedName == nil else { return nil }
        let (a, b) = (judge.put(value, problem.exprs[0], x), judge.put(value, problem.exprs[1], x))
        return a.isFinite && b.isFinite && !Self.isClose(a, b) ? Trial(line: index, left: a, right: b, last: index) : nil
    }

    private static func isClose(_ a: Double, _ b: Double) -> Bool { abs(a - b) <= 1e-6 * max(1, abs(a), abs(b)) }

    private func isAboutNumbers(_ outcome: Outcome) -> Bool { outcome.parsed?.steps.allSatisfy { !$0.claim.exprs.isEmpty && $0.claim.variables.isEmpty } == true }

    private func shows(_ line: MathLine, _ trial: Trial, _ state: Derivation) -> Shown? {
        let steps = steps(line, state)
        return steps.count == 1 ? shows(steps[0], trial, state) : nil
    }

    /// What numbers say about the two sides of the equation for the value, or `nil` if they are about something else.
    private func shows(_ chain: Chain, _ trial: Trial, _ state: Derivation) -> Shown? {
        guard !chain.sides.isEmpty, chain.exprs.count == chain.sides.count, chain.modulus == nil, chain.variables.isEmpty || !state.scope.functions.isEmpty, case let exprs = chain.exprs.map(state.scope.resolve), exprs.variables.isEmpty else { return nil }
        let values = exprs.map { $0.number() }
        guard values.allSatisfy(\.isFinite) else { return nil }
        for (a, b) in [(trial.left, trial.right), (trial.right, trial.left)] {
            guard let first = values.firstIndex(where: { Self.isClose($0, a) }) else { continue }
            guard let other = values.firstIndex(where: { Self.isClose($0, b) }), first < other else {
                if first == 0, let last = values.last, !Self.isClose(last, b) { return .oneSide }
                continue
            }
            if chain.relations[first..<other].contains(where: { [.unequal, .less, .greater].contains($0) }) { return .unequal }
            // 2 = 10 below 1^{3}+1 = 10
            if chain.exprs[other - 1].isWritten, chain.exprs[other].isWritten { return .falseEquation }
        }
        return nil
    }
}
