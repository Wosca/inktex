import Foundation

/// Solution sets of single cases, and calculations with sets of numbers.
extension Judge {
    /// `L_{2} = (-2, 1)`: what the case or the condition above gives. The lines below go on without it.
    mutating func partOfSolution(_ claim: Claim, _ step: Step) -> Finding? {
        guard case .member(let side, let set, false) = claim, let name = side.expr.name, SetNames.isPart(name), recent?.written.variables.contains(name) != true else { return nil }
        // L_{1} = (1, \infty) for x > 1, which was wrong
        let whole = state.bounds.signs.result, fault = whole.flatMap { whole in single(whole.written).map { isSame(whole.written, Claim.solutionSet(set).about($0), $0) } == true ? whole.fault : nil }
        let result = fault.map { .correct(follows: $0) } ?? judgePart(claim, set, step), index = Self.index(name)
        state.bounds.sets[index] = claim.isEmptySet ? .noSolution : .solutionSet(set)
        state.bounds.faults[index] = result.rank == 3 ? line : fault ?? state.claim?.fault
        return result
    }

    /// `L = L_{1}\cap L_{2} = \{1, 3\}` for the solutions of two cases: that is the union.
    mutating func partsTogether(_ claim: Claim, _ step: Step) -> Finding? {
        guard state.bounds.sets.count > 1, claim.isSet, let x = state.bounds.question.flatMap({ single($0.written) }) ?? recent.flatMap({ single($0.written) }) else { return nil }
        let names = step.joined?.names ?? state.bounds.sets.keys.sorted(), parts = names.compactMap { state.bounds.sets[Self.index($0)]?.about(x) }
        guard parts.count == names.count, case let new = claim.isEmptySet ? Claim.noSolution : claim.about(x) else { return nil }
        let known = parts.filter { $0 != .noSolution }, either = known.isEmpty ? Claim.noSolution : .any(known), both = known.count < parts.count ? Claim.noSolution : .all(parts)
        let region = region(x), isEither = region.compare(either, new)?.isEqual == true, isBoth = region.compare(both, new)?.isEqual == true
        if let joined = step.joined, isEither != isBoth, joined.isUnion != isEither {
            let all = { (sign: String) in names.joined(separator: sign + " ") }, end = new == .noSolution ? "\\emptyset" : answer(new, like: claim, x).map { $0.replacingOccurrences(of: "\(x)\\in", with: "") }
            let hint = isEither ? "Each case has solutions of its own. All of them count, so the sets are put together with $\\cup$, not with $\\cap$." : "Every condition has to hold at the same time. That is what $\\cap$ says, not $\\cup$."
            _ = followWhole(claim, step)
            return .wrong(Mistake(.sets, hint, weight: 7), correction: end.map { all(isEither ? "\\cup" : "\\cap") + "=" + $0 })
        }
        // Right for a wrong L_{1}
        guard isEither, step.joined?.isUnion != false, case let faults = state.bounds.faults, let fault = names.compactMap({ faults[Self.index($0)] }).first else { return nil }
        let result = followWhole(claim, step)
        return result.rank > 1 ? .correct(follows: fault) : result
    }

    /// `_{1}` for `L_{1}` and for `\mathbb{L}_{1}`
    private static func index(_ name: String) -> String { name.range(of: "_{", options: .backwards).map { String(name[$0.lowerBound...]) } ?? name }

    private mutating func judgePart(_ claim: Claim, _ set: SetExpr, _ step: Step) -> Finding {
        guard let current = recent, let x = single(current.written) ?? state.bounds.question.flatMap({ single($0.written) }), set.variables.isEmpty else { return .silent }
        defer { state.bounds.hasParts = true }
        let region = region(x), asked = state.bounds.question ?? current, answer = claim.isEmptySet ? Claim.noSolution : Claim.solutionSet(set).about(x)
        if !state.bounds.restrictions.isEmpty, let spans = region.spans(.all([asked.written] + state.bounds.restrictions)), answer == .noSolution ? spans.isEmpty : region.spans(answer) == spans { return .correct(follows: current.fault) }
        // L_{1} = (2, \infty) for x > 2, x < 5
        if case .all(let all) = asked.written, all.contains(where: { isSame($0, answer, x) }) { return .correct(follows: current.fault) }
        // L_{1} = \{\frac{1}{4}\} below x = \frac{1}{2}
        if case .finite(let all) = set, all.count == 1, let right = current.written.chain, right.solvedName == x, let value = right.right?.expr, value.variables.isEmpty, !value.hasPlusMinus, !Compare.values(value, all[0]).isEqual, fit(current.written, answer) != .same {
            return .wrong(Mistake(.coefficient, "The result above is $\(right.latex)$, not \(all[0].inline).", weight: 5), correction: "\\{\(value.latex)\\}", follows: current.fault)
        }
        if let result = partOfCase(answer, current, x) { return result }
        let before = state
        state.bounds.hasParts = false
        let result = followWhole(answer, step)
        state = before
        // (-\infty, 4) below x < 4 in the case x \geq 1 is not cut off yet.
        let isWide = isSame(current.written, answer, x) && !state.bounds.restrictions.isEmpty && region.compare(.all([answer] + state.bounds.restrictions), answer)?.extra.isEmpty == false
        if result.rank < 2 { return isWide ? .silent : result }
        let isBeyond = [current, asked].allSatisfy { region.compare($0.written, answer)?.extra.isEmpty == false }
        return isBeyond ? result : .silent
    }

    /// `L_{1} = [2, 7]` below `x \geq 2` in the case `x \leq 6`
    private func partOfCase(_ new: Claim, _ current: Strand<Claim>, _ x: String) -> Finding? {
        guard let part = state.bounds.part?.chain, current.written.isBound, new != .noSolution, !isSame(new, current.written, x) else { return nil }
        let region = region(x), whole = Claim.all([current.written] + state.bounds.restrictions)
        guard let gap = region.compare(whole, new), !gap.isCoarse, let known = region.edges(current.written), let limits = region.edges(.chain(part)) else { return nil }
        if gap.isEqual { return .correct(follows: current.fault) }
        let right = answer(whole, like: new, x)
        func has(_ all: [Double], _ value: Double) -> Bool { all.contains { abs($0 - value) < 1e-9 * max(1, abs(value)) } }
        func ends(_ claim: Claim) -> [Root] { (region.spans(claim) ?? []).flatMap { [$0.from, $0.to].compactMap { $0 } } }
        let old = ends(whole), own = ends(new), lost = old.filter { !has(own.map(\.value), $0.value) }, wrong = own.filter { !has(old.map(\.value), $0.value) }
        if old.count == own.count, lost.count == 1, wrong.count == 1 {
            let end = "$\(tidy(lost[0].expr).latex)$, not $\(tidy(wrong[0].expr).latex)$."
            return .wrong(Mistake(.coefficient, has(known, lost[0].value) || !has(limits, lost[0].value) ? "The line above has " + end : "The case $\(part.latex)$ ends at " + end, weight: 5), correction: right, follows: current.fault)
        }
        guard let found = InequalityDiagnosis(region: region, equations: equations, old: whole, new: new, gap: gap, notation: notation).explain() else { return nil }
        return .wrong(found.mistake, correction: right, follows: current.fault)
    }

    /// `L = (-\infty, -1)` below `L_{2} = (-\infty, -1)`, although `L_{1} = (3, \infty)` belongs to it as well.
    mutating func lastCaseOnly(_ new: Claim, _ current: Strand<Claim>, _ step: Step, _ x: String) -> Finding? {
        guard state.bounds.hasParts, new.isSet, step.latex.contains("="), state.bounds.part != nil, let asked = state.bounds.question, current != asked, current.fault == nil,
              isSame(current.written, new, x) || isSame(.all([current.written] + state.bounds.restrictions), new, x), let gap = region(x).compare(asked.written, new), gap.extra.isEmpty, let lost = gap.missing.first else { return nil }
        state.bounds.partial.append(.init(line: line, part: new, whole: asked.written))
        fail(new, asked)
        let value = lost.root.map { tidy($0.expr).latex } ?? Difference.text(InequalityDiagnosis.sample(lost))
        return .incomplete(Mistake(asked.written.isBound ? .inequalityRegion : .lostSolution, "This is only the solution of the last case. The other cases belong to it as well, for example $\(x)=\(value)$.", weight: 7), correction: asked.written.isBound ? answer(asked.written, like: new, x) : solutions(asked.written, x))
    }

    /// `[3, 4]` below `[1, 4]\cap[3, 7]`. A line that starts another calculation is not compared.
    mutating func calculated(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let set = numbers(new), set.variables.isEmpty else { return nil }
        let x = single(current.written) ?? "x", region = region(x), isOpen = isUnfinished(set)
        guard let old = numbers(current.written), old.variables.isEmpty, isUnfinished(old) || isUnion(old) && current.line == line, let gap = region.compare(current.written, new) else {
            // (-\infty, -2)\cap(2, \infty) is an answer to x^{2} > 4.
            let known = ([current.written, state.bounds.question?.written].compactMap { $0 } + state.bounds.restrictions + state.bounds.exclusions.map(\.written)).compactMap { region.edges($0) }.joined()
            guard isOpen, let ends = region.edges(new), 2 * ends.filter({ end in known.contains { abs($0 - end) < 1e-9 } }).count < max(ends.count, 1) else { return nil }
            begin(new)
            return .silent
        }
        if gap.isEqual || current.truth.map({ isSame($0, new, x) }) == true { return follows(new.about(x), current, x) }
        if isOpen {
            begin(new)
            return .silent
        }
        fail(new, current)
        let hint = gap.extra.first.map { tooMuch(old, $0) } ?? gap.missing.first.map { tooLittle(old, $0) } ?? ""
        let right = region.spans(current.written)?.isEmpty == true ? "\\emptyset" : answer(current.written, like: .solutionSet(set), x)?.replacingOccurrences(of: "x\\in", with: "")
        return .wrong(Mistake(.inequalityRegion, hint, weight: 8), correction: right, follows: current.fault)
    }

    private func numbers(_ claim: Claim) -> SetExpr? {
        switch claim {
        case .solutionSet(let set), .member(_, let set, false): return set
        case .noSolution: return .empty
        default: return nil
        }
    }

    /// Whether something is still to be worked out: `[1, 4]\cap[3, 7]`, but not `(-\infty, 1)\cup(3, \infty)` or `\mathbb{R}\setminus\{2\}`.
    private func isUnfinished(_ set: SetExpr) -> Bool {
        switch set {
        case .intersection: return true
        case .without(let base, .finite): return base != .reals
        case .without: return true
        case .union(let all): return region("x").spans(.solutionSet(set)).map { $0.count < all.count || $0.allSatisfy(\.isPoint) } == true || all.contains(where: isUnfinished)
        default: return false
        }
    }

    private func isUnion(_ set: SetExpr) -> Bool { if case .union = set { return true } else { return false } }

    private func value(_ stretch: Stretch) -> String { stretch.root.map { "$\(tidy($0.expr).latex)$" } ?? "$\(Difference.text(InequalityDiagnosis.sample(stretch)))$" }

    private func tooMuch(_ old: SetExpr, _ stretch: Stretch) -> String {
        let value = value(stretch)
        switch old {
        case .intersection(let all): return "$\\cap$ keeps only the numbers that are in \(all.count == 2 ? "both sets" : "all of the sets"). That is not true for \(value)."
        case .union(let all): return "\(value) is in \(all.count == 2 ? "neither of the two sets" : "none of the sets"), so it is not in the union."
        case .without(_, let out) where region("x").holds(.solutionSet(out), at: InequalityDiagnosis.sample(stretch)): return "$\\setminus$ takes the second set away, and \(value) is in it."
        default: return "\(value) is not in the set above."
        }
    }

    private func tooLittle(_ old: SetExpr, _ stretch: Stretch) -> String {
        let value = value(stretch)
        switch old {
        case .intersection(let all): return "\(value) is in \(all.count == 2 ? "both sets" : "all of the sets"), so it belongs to the intersection."
        case .union: return "$\\cup$ takes the numbers of all the sets together, also \(value)."
        case .without(_, let out) where !region("x").holds(.solutionSet(out), at: InequalityDiagnosis.sample(stretch)): return "$\\setminus$ only takes the second set away, and \(value) is not in it."
        default: return "\(value) belongs to the set above as well."
        }
    }
}
