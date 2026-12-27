import Foundation

/// Lines below a slip go on with the student's own result: `c = \sqrt{26}` is right below `c^{2} = 9+16 = 26`.
extension StepChecker {
    /// The page as if the lines with a slip in them had been given.
    struct OwnPage {
        var state: Derivation
        /// The first of these lines
        var fault: Int
        /// The slip is in a value that the lines below can use, as in `c^{2} = 9+16 = 26` or `c = 6`.
        var isValue: Bool
    }

    /// What this line is on the student's own page, if that is better than `finding`. A line that is right whatever stands above it says nothing about the slip.
    func asWritten(_ line: MathLine, _ finding: Finding, at index: Int, after node: Node) -> Finding? {
        guard finding == .silent || !finding.isAccepted, let page = ownPage(node, at: index - 1), page.isValue || finding != .silent else { return nil }
        let budget = Budget(milliseconds: limit / 2)
        guard let result = outcome(line.latex, at: index, from: page.state, [], budget), !budget.isSpent, result.parsed?.steps.contains(where: { $0.isRefusal || !$0.refused.isEmpty }) != true else { return nil }
        switch result.finding {
        case .correct(let note, let follows):
            if case .correct? = outcome(line.latex, at: index, from: Derivation(), [], budget)?.finding { return nil }
            return .correct(note: note, follows: follows ?? page.fault)
        case .incomplete where finding != .silent: return result.finding
        default: return nil
        }
    }

    /// `nil` if every line up to here is right, if the slip is too far up, or if it was put right since.
    private func ownPage(_ node: Node, at index: Int) -> OwnPage? {
        if let known = node.ownPage { return known }
        var page: OwnPage?
        if let parent = node.parent, let line = node.line {
            let above = ownPage(parent, at: index - 1), budget = Budget(milliseconds: limit / 2)
            if case .wrong(let mistake, _, nil) = node.finding, node.suggestion == nil {
                // Of x = 3, x = -2 one value is wrong, which the lines below do not have to use.
                if ![.extraneousSolution, .squaringAddsSolutions].contains(mistake.kind) { page = given(node, line, at: index, above, budget) }
            } else if let above, index - above.fault < 12, let result = outcome(line.latex, at: index, from: above.state, [], budget), node.finding.rank != 1 || result.finding.rank == 1 {
                page = above
                page?.state = result.state
            }
            if budget.isSpent || Deadline.isOver { return page }
        }
        node.ownPage = .some(page)
        return page
    }

    /// The page after `c^{2} = 26` for `c^{2} = 9+16 = 26`. A line without such a calculation counts as the start of something new.
    private func given(_ node: Node, _ line: MathLine, at index: Int, _ above: OwnPage?, _ budget: Budget) -> OwnPage? {
        guard var state = above?.state ?? node.parent?.state, case .line(let parsed) = read(line.latex, from: state, []) else { return nil }
        var own = parsed
        for i in own.steps.indices { own.steps[i].claim = own.steps[i].claim.withResults }
        let isNew = own == parsed, isValue = !isNew || parsed.steps.allSatisfy { step in step.claim.chain.map { $0.solvedName != nil && $0.exprs[1].variables.isEmpty && !$0.exprs[1].hasPlusMinus } == true }
        if isNew { state = state.broken(hasGap: false) }
        // The c in c^{2} = 3^{2}+4^{2} = 26 is a length.
        let lengths = Judge(node.state, line: index, budget: budget)
        state.sizes.formUnion(own.steps.flatMap { $0.claim.chains }.compactMap { $0.left?.expr.variables }.filter { $0.count == 1 }.joined().filter { lengths.isPositive($0) })
        return OwnPage(state: judge(own, line.latex, at: index, from: state, budget).state, fault: above?.fault ?? index, isValue: isValue && above?.isValue != false)
    }
}

extension Claim {
    /// `c^{2} = 26` for `c^{2} = 9+16 = 26`
    fileprivate var withResults: Claim {
        switch self {
        case .chain(let chain):
            guard chain.sides.count > 2, let left = chain.left, let right = chain.right, chain.modulus == nil, chain.relations.allSatisfy(\.claimsEquality) else { return self }
            return .chain(Chain([left, right], [chain.relations.last!]))
        case .all(let all): return .all(all.map(\.withResults))
        case .any(let all): return .any(all.map(\.withResults))
        default: return self
        }
    }
}
