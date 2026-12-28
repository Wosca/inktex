import Foundation

/// Work that is split into cases, as for `|x-1| = 2x`: `x \geq 1` first, then `x < 1`.
extension Judge {
    /// Looks at one part of the numbers. The question waits until all cases are done.
    mutating func open(_ part: Claim, _ x: String) {
        if state.bounds.question == nil { (state.bounds.question, state.bounds.origin) = (state.claim, state.origin) }
        // x > 1, x > 4 still has to be put together.
        let isList = { if case .all(let all) = part { return all.count > 1 && all.allSatisfy(\.isAnswer) } else { return false } }(), list = part
        // x > 3 for "x-3 > 0, x > 3"
        let part = { if case .all(let all) = part { return all.first { $0.isAnswer && isSame($0, part, x) } ?? part } else { return part } }()
        (state.bounds.restrictions, state.bounds.part, state.bounds.condition) = ([part] + zeros(in: part, x), part, isList ? list : part.isAnswer ? nil : part)
        (state.claim, state.origin) = (state.bounds.question, state.bounds.origin)
    }

    /// `x-1 \neq 0` for the case `x \geq 1` of `\frac{x+3}{x-1} \leq 2`
    private func zeros(in part: Claim, _ x: String) -> [Claim] {
        let region = region(x)
        guard let needs = state.bounds.question?.written.requirements(on: x), let ends = region.edges(part)?.filter({ region.holds(part, at: $0) }) else { return [] }
        return needs.filter { need in need.denominator.map { bottom in ends.contains { abs(region.value(bottom, at: $0)) < 1e-9 } } == true }.map(\.claim)
    }

    /// `x \geq 1` as a case of `\frac{x+3}{x-1} \leq 2`, if nothing on the page says that 1 is left out.
    mutating func opensWithZero(_ new: Claim, _ step: Step, _ x: String) -> Finding? {
        guard let chain = new.chain, chain.exprs.count == 2, chain.exprs[0] == .variable(x), chain.relations[0].isInequality, !chain.relations[0].isStrict, !step.isDerived, isLinear(new, x) else { return nil }
        let strict = Claim.chain(Chain(chain.sides, [chain.relations[0].otherStrictness])), before = state
        guard let asked = state.bounds.question ?? state.claim, isCase(strict, Step(claim: strict), [asked.written], x), !isCase(new, Step(claim: new), [asked.written], x) else { return nil }
        open(new, x)
        guard let bottom = zeros(in: new, x).first?.chain?.left?.expr, let end = region(x).edges(new)?.first else {
            state = before
            return nil
        }
        guard !before.limits.contains(where: { $0.variables == [x] && $0 != asked.written && $0 != before.bounds.origin && !region(x).holds($0, at: end) }) else { return .silent }
        return .wrong(Mistake(.domain, "For $\(x)=\(tidy(chain.right!.expr).latex)$ the denominator \(bottom.inline) is $0$, so this value has to be left out.", weight: 6), correction: strict.chain?.latex)
    }

    /// `x \geq 1.5` below the case `2x-3 \geq 0`
    mutating func worksOutCase(_ new: Claim, _ asked: Strand<Claim>, _ x: String) -> Finding? {
        guard let condition = state.bounds.condition, new.isBound else { return nil }
        state.bounds.condition = nil
        if isSame(condition, new, x) {
            open(new, x)
            return .correct()
        }
        // x > 1 below x > 1, x > 4
        if new.isAnswer, case .all(let parts) = condition, parts.allSatisfy(\.isAnswer), parts.contains(where: { isSame($0, new, x) }), let gap = region(x).compare(condition, new),
           let found = InequalityDiagnosis(region: region(x), equations: equations, old: condition, new: new, gap: gap, given: [], notation: notation).explain() {
            (state.bounds.restrictions, state.bounds.part) = ([new], new)
            fail(new, Strand(written: condition, line: line))
            return .wrong(found.mistake, correction: answer(condition, like: new, x))
        }
        // x > -\frac{2}{3} below 3x+1 > 0: solved with a slip
        if new.isAnswer, !new.isSet, isLinear(condition, x), isLinear(new, x), let gap = region(x).compare(condition, new), !gap.isRounded, let ends = region(x).edges(new), let right = region(x).edges(condition), ends.count == 1, right.count == 1,
           asked.written.isBound, region(x).edges(.all([asked.written, condition]))?.contains(where: { abs($0 - ends[0]) < 1e-9 }) != true, gap.extra.isEmpty != gap.missing.isEmpty,
           let found = InequalityDiagnosis(region: region(x), equations: equations, old: condition, new: new, gap: gap, notation: notation).explain(), found.mistake.weight >= 3 {
            return .wrong(found.mistake, correction: answer(condition, like: new, x))
        }
        // 2x+1 < 0, x < -\frac{1}{3} for |3x+1|
        if new.isAnswer, !new.isSet, let chain = condition.chain, chain.exprs.count == 2, chain.exprs[1].isZero, isLinear(condition, x), isCase(new, Step(claim: new), [asked.written], x) {
            let insides = asked.written.exprs.flatMap { $0.turns(on: x) }, bottoms = (asked.written.requirements(on: x) ?? []).compactMap(\.denominator)
            if let u = (insides + bottoms).first(where: { u in region(x).edges(new)?.allSatisfy { abs(region(x).value(u, at: $0)) < 1e-9 } == true }) {
                open(new, x)
                return .wrong(Mistake(insides.isEmpty ? .coefficient : .absoluteValue, "$\(new.chain?.latex ?? x)$ does not come from $\(chain.latex)$. \(insides.isEmpty ? "The denominator is" : "Between the bars stands") \(u.inline), not \(chain.exprs[0].inline).", weight: 6))
            }
        }
        // The case may be solved without a word about its condition.
        guard new.isAnswer, !new.isSet, !asked.written.isBound || !isSame(.all([asked.written, condition]), .all([new, condition]), x), let gap = region(x).compare(condition, new),
              let found = InequalityDiagnosis(region: region(x), equations: equations, old: condition, new: new, gap: gap, given: [], notation: notation).explain(), found.mistake.weight >= 5 else { return nil }
        return .wrong(found.mistake, correction: answer(condition, like: new, x))
    }

    /// `L = \{1, 3\}` solves `|2x-3| = x` from the top of the page, not the last of its cases.
    mutating func solvesEarlier(_ claim: Claim, _ finding: Finding, from before: Derivation) -> Finding {
        if case .wrong(let mistake, let right, let fault) = finding, claim.isSet, let asked = before.bounds.question, !asked.written.isBound { return .wrong(naming(asked, in: mistake), correction: right, follows: fault) }
        guard finding.rank > 1, !before.bounds.earlier.isEmpty, claim.isAnswer || claim.isSet || claim.isAnswerOfEquation, let x = single(claim) ?? before.bounds.earlier.last.flatMap(single) else { return finding }
        let region = region(x), new = claim.about(x)
        guard let spans = region.spans(new), spans.count > 1 || claim.isSet && !spans.isEmpty, before.bounds.earlier.contains(where: { single($0) == x && isSame($0, new, x) }) else { return finding }
        (state, cleared) = (before, [])
        begin(claim.about(x))
        return .correct()
    }

    /// Takes one condition out of a list to work on it: `2x > 4` below `2x > 4, 3x < 15`. The list is still what is asked.
    mutating func picks(_ new: Claim, _ strands: [Strand<Claim>], _ x: String) -> Bool {
        if case .all = new { return false }
        // x > 1 below x > 1, x > 4 is meant as the solution of both.
        if new.isAnswer, case .all(let parts)? = strands.first?.written, parts.count > 1, parts.allSatisfy({ $0.isAnswer && $0.isBound }) { return false }
        // x \geq 7 already is the solution of all of them, but the others are still worked out.
        let first = (state.bounds.origin ?? state.origin).map { Strand(written: $0, line: line) }
        guard let whole = ([first].compactMap { $0 } + strands).last(where: { strand in
            guard !strand.written.isAnswer, case .all(let parts) = strand.written else { return false }
            return parts.contains { $0.isBound && isSame($0, new, x) }
        }) else { return false }
        if state.bounds.question == nil { (state.bounds.question, state.bounds.origin) = (whole, state.origin) }
        state.claim = Strand(written: new, line: line)
        noteAnswer(new)
        return true
    }

    /// Whether this line comes from one condition of a list.
    func isPicked(_ strand: Strand<Claim>, from whole: Strand<Claim>, _ x: String) -> Bool {
        guard case .all(let parts) = whole.written else { return false }
        return parts.contains { isSame($0, strand.truth ?? strand.written, x) }
    }

    /// Whether no number of the case fits this line: `x < 3` after the case `x > 3`.
    func leavesCase(_ new: Claim, _ x: String) -> Bool {
        let known = state.bounds.restrictions.filter { $0.variables.contains(x) }
        return !known.isEmpty && region(x).compare(.all(known), new)?.shared.isEmpty == true
    }

    /// Whether a line that starts with "suppose" or "if" is about the unknown above, not a new exercise.
    func isAssumption(_ step: Step) -> Bool {
        guard step.isCase, step.claim.isAnswer, let x = single(step.claim), let claim = state.bounds.question?.written ?? state.claim?.written else { return false }
        return single(claim) == x
    }

    /// Whether a bound splits the work into cases: it ends where a denominator or the inside of `|\ldots|` is zero.
    func isCase(_ new: Claim, _ step: Step, _ lines: [Claim], _ x: String) -> Bool {
        let isList = { if case .all(let all) = new { return all.allSatisfy { $0.chain?.exprs.count == 2 } } else { return false } }()
        // x-2 > 0, but not \frac{3}{x-2} > 0
        let isPlain = (new.chain?.exprs.count == 2 || isList) && new.requirements(on: x)?.isEmpty != false && new.exprs.allSatisfy { $0.turns(on: x).isEmpty }
        guard new.isAnswer && !new.isSet || isPlain, let ends = region(x).edges(new), !ends.isEmpty else { return false }
        if step.isCase { return true }
        // \frac{3}{x-2} > 0 has no cases.
        if lines.contains(where: { line in line.chain.map { $0.exprs.count == 2 && $0.exprs[1].isZero && { if case .quotient(let top, _) = $0 { return !top.depends(on: x) } else { return false } }($0.exprs[0].unsigned.1) } ?? false }) { return false }
        let region = region(x), bottoms = lines.flatMap { ($0.requirements(on: x) ?? []).compactMap(\.denominator) }, insides = lines.flatMap { $0.exprs.flatMap { $0.turns(on: x) } }
        return ends.allSatisfy { end in
            insides.contains { abs(region.value($0, at: end)) < 1e-9 } || bottoms.contains { abs(region.value($0, at: end)) < 1e-9 } && !region.holds(new, at: end)
        }
    }

    /// "Case 1: `x \geq -5`" for `|2x+6| < 4`: what stands between the bars still has both signs there. Or "case 1: `2x-6 \geq 0`", with another sign than on the page.
    mutating func wrongCase(_ step: Step) -> Finding? {
        guard step.isNamedCase, let x = single(step.claim), let chain = step.claim.chain, chain.exprs.count == 2, chain.relations[0].isInequality, let asked = state.bounds.question?.written ?? recent?.written, single(asked) == x else { return nil }
        let region = region(x), insides = asked.exprs.flatMap { $0.turns(on: x) }, bottoms = (asked.requirements(on: x) ?? []).compactMap(\.denominator)
        guard let u = (insides + bottoms).first, let spans = region.spans(step.claim), spans.count == 1, let end = spans[0].from ?? spans[0].to, spans[0].from == nil || spans[0].to == nil,
              let zeros = region.spans(.chain(Chain(u, .equal, .zero))), zeros.count == 1, zeros[0].isPoint, let zero = zeros[0].from, abs(end.value - zero.value) > 1e-9 * max(1, abs(zero.value)),
              // |x-1|+|x+2| = 5 has more than two cases.
              (insides + bottoms).allSatisfy({ abs(region.value($0, at: zero.value)) < 1e-9 }) else { return nil }
        let isUp = spans[0].to == nil, relation = chain.relations[0], kind: MistakeKind = insides.isEmpty ? .wrongSign : .absoluteValue
        func slope(_ e: Expr) -> Double { region.value(e, at: 1) - region.value(e, at: 0) }
        let right: Chain, hint: String
        if chain.exprs[1].isZero, chain.exprs[0].terms.count > 1, u.terms.count == chain.exprs[0].terms.count, abs(abs(slope(chain.exprs[0])) - abs(slope(u))) < 1e-9 {
            right = Chain(u, slope(u) * slope(chain.exprs[0]) > 0 ? relation : relation.flipped, .zero)
            hint = "\(insides.isEmpty ? "The denominator is" : "Between the bars stands") \(u.inline), not \(chain.exprs[0].inline)."
        } else {
            guard isUp ? end.value < zero.value : end.value > zero.value else { return nil }
            right = Chain(.variable(x), relation.isStrict ? (isUp ? .greater : .less) : isUp ? .greaterOrEqual : .lessOrEqual, tidy(zero.expr))
            hint = "In this case \(u.inline) can still be positive or negative: it changes its sign at $\(x)=\(tidy(zero.expr).latex)$, not at $\(tidy(end.expr).latex)$."
        }
        // The lines below are read as if the case was right.
        open(.chain(right), x)
        return .wrong(Mistake(kind, hint, weight: 6), correction: right.latex)
    }

    /// `|x-1| = 2x` as it reads for `x \geq 1`: `x-1 = 2x`.
    func opened(_ claim: Claim, _ x: String) -> Claim? {
        let region = region(x), part = Claim.all(state.bounds.restrictions)
        var isOpen = false
        let result = claim.map { e in
            e.map { node in
                guard case .function(.abs, let u) = node, u.depends(on: x) else { return node }
                for (relation, value) in [(Relation.greaterOrEqual, u), (.lessOrEqual, u.negated)] {
                    if let gap = region.compare(part, .all([part, .chain(Chain(u, relation, .zero))])), gap.isEqual, !gap.shared.isEmpty {
                        isOpen = true
                        return value
                    }
                }
                return node
            }
        }
        guard isOpen else { return nil }
        // The bars are gone, also where the line is shown.
        return result.chain.map { .chain(Chain($0.sides.map { side in side.map { Side($0.expr) } }, $0.relations)) } ?? result
    }

    /// `\frac{x-4}{2x-3} > -1` as it reads for `x < \frac{3}{2}`: `x-4 < -1(2x-3)`.
    private func multiplied(_ claim: Claim, _ x: String) -> Claim? {
        guard let chain = claim.chain, chain.exprs.count == 2, chain.sides.count == 2, let i = [0, 1].first(where: { chain.exprs[1 - $0].variables.isEmpty }), case .quotient(let top, let bottom) = chain.exprs[i], bottom.depends(on: x) else { return nil }
        let region = region(x), part = Claim.all(state.bounds.restrictions)
        guard let sign = [Relation.greater, .less].first(where: { region.compare(part, .all([part, .chain(Chain(bottom, $0, .zero))]))?.isEqual == true }) else { return nil }
        let relation = sign == .greater ? chain.relations[0] : chain.relations[0].flipped, other = Expr.multiply([chain.exprs[1 - i], bottom])
        return .chain(i == 0 ? Chain(top, relation, other) : Chain(other, relation, top))
    }

    /// The line above as it reads in the case that is open.
    private func inThisCase(_ strand: Strand<Claim>, _ x: String) -> Claim? {
        strand == state.bounds.question ? opened(strand.written, x) ?? multiplied(strand.written, x) : strand.written
    }

    /// `x \geq \frac{13}{2}` below `-2x < -13` in the case `x < \frac{7}{2}`: neither has a solution there, but the step is wrong.
    mutating func hiddenSlip(_ new: Claim, _ strand: Strand<Claim>, _ x: String) -> Finding? {
        let region = region(x), known = Claim.all(state.bounds.restrictions)
        guard state.bounds.part != nil, isLinear(new, x), let old = inThisCase(strand, x), isLinear(old, x), !isSame(old, new, x), let shared = region.compare(known, .all([known, new])), shared.shared.isEmpty || shared.isEqual,
              // x > -6 below x \geq -18 in the case x > -6
              region.compare(.all([known, new]), new)?.isEqual != true else { return nil }
        advance(new, strand)
        // x \geq \frac{1}{2} in the case x > \frac{1}{2}
        if let edge = region.compare(.all([known, new]), new)?.extra, edge.count == 1, let root = edge[0].root {
            guard let part = state.bounds.part?.chain, let asked = state.bounds.question, !region.holds(asked.written, at: root.value) else { return .silent }
            return .wrong(Mistake(.inequalityStrictness, "$x=\(tidy(root.expr).latex)$ does not belong to the case $\(part.latex)$.".replacingOccurrences(of: "$x=", with: "$\(x)="), weight: 6), correction: part.latex, follows: strand.fault)
        }
        return slip(new, strand, from: old, x) ?? .silent
    }

    /// `3x+6 \geq x+1` for `|3x+6| \leq x+1` in the case `x \geq -2`, or `x < 3` below `-2x > 6`: the next step, with a slip.
    mutating func slipInCase(_ new: Claim, _ strand: Strand<Claim>, _ x: String) -> Finding? {
        guard state.bounds.part != nil, !strand.written.isAnswer, strand.line + 1 == line || strand == state.bounds.question && !new.isAnswer, isLinear(new, x), let old = inThisCase(strand, x), isLinear(old, x) else { return nil }
        return slip(new, strand, from: old, x)
    }

    private mutating func slip(_ new: Claim, _ strand: Strand<Claim>, from old: Claim, _ x: String) -> Finding? {
        guard let gap = region(x).compare(old, new), !gap.isEqual, !gap.isRounded, let found = InequalityDiagnosis(region: region(x), equations: equations, old: old, new: new, gap: gap, notation: notation).explain(),
              found.mistake.weight >= 4 || new.isAnswer || isNear(old, new) || isNear(old.map(tidy), new) else { return nil }
        fail(new, strand)
        // Values are put into the line without the bars.
        let isTried = ["Try", "both sides of"].contains(where: found.mistake.hint.contains)
        return .wrong(naming(isTried ? Strand(written: old, line: strand.line) : strand, in: found.mistake), correction: found.right ?? (new.isAnswer ? answer(old, like: new, x) : old.chain?.latex), follows: strand.fault)
    }

    private func isLinear(_ claim: Claim, _ x: String) -> Bool {
        guard let chain = claim.chain, chain.exprs.count == 2, let f = algebra.form(chain.exprs[0] - chain.exprs[1]), f.isPolynomial else { return false }
        return f.top.coefficients(in: algebra.atom(.variable(x))).count == 2
    }

    /// A line below an equation of which one case is looked at.
    mutating func inCase(_ new: Claim, _ current: Strand<Claim>, _ step: Step, _ x: String) -> Finding? {
        guard let asked = state.bounds.question, !asked.written.isBound, !state.bounds.restrictions.isEmpty else { return nil }
        // Back at the question, with the solutions of all cases. x = 9 may be the only one, but the other case is still to come.
        if new.isAnswerOfEquation, fit(asked.written, new) == .same, new.isSet || fit(current.written, new) != .same {
            state.bounds.restrictions = []
            return follows(new, asked, x)
        }
        // L = \{-1, 1\} is about all cases as well.
        if new.isSet, new.isAnswerOfEquation, fit(current.written, new) != .same {
            (state.claim, state.origin, state.bounds.restrictions) = (asked, state.bounds.origin, [])
            (state.bounds.question, state.bounds.origin) = (nil, nil)
            return nil
        }
        guard current == asked, let plain = opened(asked.written, x) else { return checked(new, current, x) }
        if let result = otherBars(new, plain, asked, x) { return result }
        switch fit(plain, new) {
        case .same:
            state.claim = Strand(written: new, line: line)
            state.origin = new
            return checked(new, state.claim!, x) ?? .correct()
        case .different, .wider, .narrower:
            guard let found = explain(plain, new), found.mistake.weight >= 3 || isNear(plain, new) else { return nil }
            state.claim = Strand(written: new, truth: plain, fault: line, line: line)
            state.origin = plain
            return .wrong(found.mistake, correction: found.right?.latex ?? solutions(plain, x))
        default: return nil
        }
    }

    /// `-3x+4 = 6` for `|2x-4| = 6` in the case `x < 2`: the 6 stays, so `-(2x-4)` has to stand on the left.
    private mutating func otherBars(_ new: Claim, _ plain: Claim, _ asked: Strand<Claim>, _ x: String) -> Finding? {
        guard let a = asked.written.chain, let b = plain.chain, let c = new.chain, [a, b, c].allSatisfy({ $0.exprs.count == 2 }), a.relations == c.relations, let part = state.bounds.restrictions.first?.chain,
              let i = [0, 1].first(where: { if case .function(.abs, _) = a.exprs[$0] { return true } else { return false } }), case .function(.abs, let u) = a.exprs[i], isLinear(.chain(Chain(u, .equal, .zero)), x),
              c.exprs[i].depends(on: x), !a.exprs[1 - i].isZero, Compare.values(a.exprs[1 - i], c.exprs[1 - i]).isEqual, !Compare.values(b.exprs[i], c.exprs[i]).isEqual, isLinear(.chain(Chain(c.exprs[i], .equal, .zero)), x) else { return nil }
        // -2x-4 = 6 has a name of its own.
        if let found = explain(plain, new), found.mistake.weight >= 5 { return nil }
        let isTurned = !Compare.values(u, b.exprs[i]).isEqual, right = isTurned ? Expr.add(u.terms.map(\.negated)) : u
        state.claim = Strand(written: new, truth: plain, fault: line, line: line)
        state.origin = plain
        return .wrong(Mistake(.absoluteValue, "For $\(part.latex)$, \(a.exprs[i].inline) is \(isTurned ? "$-\\left(\(u.latex)\\right)=\(right.latex)$" : u.inline).", weight: 6), correction: Chain(c.sides.enumerated().map { $0.offset == i ? Side(right) : $0.element }, c.relations).latex)
    }

    /// `x = -1` in the case `x \geq 1` is no solution.
    private mutating func checked(_ new: Claim, _ current: Strand<Claim>, _ x: String) -> Finding? {
        let region = region(x), known = state.bounds.restrictions
        guard new.isAnswerOfEquation, fit(current.written, new) == .same, region.spans(.all([new] + known))?.isEmpty == true, let part = known.first?.chain else { return nil }
        advance(new, current)
        return .correct(note: "This is not in the case $\(part.latex)$, so it does not count as a solution.", follows: current.fault)
    }
}
