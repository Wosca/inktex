import Foundation

/// What is known about where something holds, next to the line that is worked on.
struct Bounds: Equatable {
    /// The inequality to be solved, while the lines below it look at its boundary, one half of it or one case.
    var question: Strand<Claim>?
    /// The first line of the problem behind `question`.
    var origin: Claim?
    /// Where this problem makes sense: `x \neq 2`, or the case `x > 0`.
    var restrictions: [Claim] = []
    /// Conditions such as `x^{2}-4 \neq 0`, with their lines. They can be worked out as well.
    var exclusions: [Strand<Claim>] = []
    /// Lines that hold a part of what was asked: one bound of two, or an answer without the domain.
    var partial: [Partial] = []
    /// `x-1 > 0` and `x+3 > 0` for `(x-1)(x+3) > 0`
    var signs = FactorSigns()
    /// The parts between the boundary values that are looked at one by one.
    var table: [Claim] = []
    /// Solved inequalities, which may be put together later.
    var solved: [Claim] = []
    /// `\sqrt{x+2} > x`, if the lines below go on with `x+2 > x^{2}`. They have other solutions.
    var squared: Squared?
    /// The last line of this kind, also if it was left aside.
    var previous: Claim?
    /// `x = 0` below the zeros, to put it into the inequality on the next line.
    var tried: Strand<Expr>?
    /// An equation that is true for every value, such as `2(x+1) = 2x+2`. It is not worked on, but its solution may follow.
    var identity: Strand<Claim>?
    /// The first one of such equations, which may have denominators that the later ones lost.
    var start: Claim?
    /// The line in which it came down to `0 = 0`.
    var truism: Int?
    /// The case that is looked at.
    var part: Claim?
    /// Whether the cases have solution sets of their own: `L_{1} = (3, \infty)`.
    var hasParts = false
    /// Both halves of the question are on the page: `x-3 \leq 4` and `x-3 \geq -4`.
    var isCompleted = false
    /// What `L_{1}`, `L_{2}` stand for, and the lines of those that are wrong.
    var sets: [String: Claim] = [:], faults: [String: Int] = [:]
    /// `2x-3 \geq 0` for a case of `|2x-3| = x`, until it is solved for x.
    var condition: Claim?
    /// `2x > -6` for the condition `2x-6 > 0` of an equation, until it is solved for x.
    var slip: Strand<Claim>?
    /// The problems before this one. The last case may have been taken for a problem of its own.
    var earlier: [Claim] = []

    /// The right side of `y = \sqrt{x-1}`, for a domain further down.
    var formula: Expr?

    struct Squared: Equatable {
        var asked: Claim
        var squares: Strand<Claim>
    }

    struct Partial: Equatable {
        var line: Int
        var part: Claim
        var whole: Claim
    }

    /// For the next problem. A bound that stood alone before it, such as `x > 0`, still counts.
    func renewed(given: Claim?, after asked: Claim? = nil) -> Bounds {
        var result = Bounds()
        result.earlier = (earlier + [origin ?? asked].compactMap { $0 }.filter { !$0.isAnswer && $0.variables.count == 1 }).suffix(3)
        (result.solved, result.formula) = (solved, formula)
        if let given { result.restrictions = [given] }
        return result
    }
}

/// How a student writes intervals: `(2, 5]` or `]2; 5]`.
struct IntervalNotation {
    /// An open end has the bracket turned away.
    var isOutward = false
    var separator = ","

    /// What an end that does not belong to the interval needs.
    var open: String { isOutward ? "the bracket has to turn away from it" : "it needs a round bracket" }
    var closed: String { isOutward ? "the bracket has to turn towards it" : "it needs a square bracket" }

    func written(_ from: String, _ to: String, isLeftClosed: Bool, isRightClosed: Bool) -> String {
        (isLeftClosed ? "[" : isOutward ? "]" : "(") + from + separator + to + (isRightClosed ? "]" : isOutward ? "[" : ")")
    }
}

extension Claim {
    /// Whether it says where something holds: an inequality, `x \neq 2`, or an interval.
    var isBound: Bool {
        switch self {
        case .chain(let chain): return chain.sides.count > 1 && chain.relations.contains { $0.isInequality || $0 == .unequal }
        case .member(_, .finite, _), .solutionSet(.finite), .member(_, .empty, _), .solutionSet(.empty): return false
        case .member, .solutionSet: return true
        case .any(let all), .all(let all): return all.contains(where: \.isBound)
        case .allReals: return true
        case .noSolution, .undefined: return false
        }
    }

    /// `x \neq 2` and lists of such conditions.
    var isExclusion: Bool {
        switch self {
        case .chain(let chain): return chain.sides.count > 1 && chain.relations.allSatisfy { $0 == .unequal }
        case .any(let all), .all(let all): return !all.isEmpty && all.allSatisfy(\.isExclusion)
        default: return false
        }
    }

    /// The solution itself: `x > 2`, `-1 < x \leq 3`, `x \in (0, 2)`.
    var isAnswer: Bool {
        switch self {
        case .chain(let chain): return chain.exprs.count == chain.sides.count && chain.exprs.contains { $0.name != nil } && chain.exprs.allSatisfy { $0.name != nil || $0.variables.isEmpty }
        case .any(let all), .all(let all): return all.allSatisfy(\.isAnswer)
        case .member, .solutionSet, .noSolution, .allReals: return true
        case .undefined: return false
        }
    }

    /// `|z-1| = 2`
    var hasDistance: Bool { contains { (e: Expr) in if case .function(.abs, _) = e { return true } else { return false } } }

    /// `x \in \emptyset` and `L = \{\}`
    var isEmptySet: Bool {
        switch self {
        case .member(_, .empty, false), .solutionSet(.empty): return true
        default: return self == .noSolution
        }
    }

    /// Whether it is written as a set.
    var isSet: Bool {
        switch self {
        case .member, .solutionSet: return true
        case .any(let all), .all(let all): return all.contains(where: \.isSet)
        default: return false
        }
    }

    /// `x \in \mathbb{N}`
    var isKindOfNumber: Bool {
        guard case .member(let side, let set, false) = self else { return false }
        return side.expr.name != nil && [.naturals, .integers, .rationals, .reals].contains(set)
    }

    /// Splits off which numbers count: `2x < 8` and `x \in \mathbb{N}`, also inside of `\{x \in \mathbb{Z} \mid x < 4\}`. `x` is the unknown of the line above.
    func withoutKinds(_ x: String?) -> (Claim, [Claim]) {
        switch self {
        case .all(let all):
            let kinds = all.filter(\.isKindOfNumber), rest = all.filter { !$0.isKindOfNumber }
            return kinds.isEmpty || rest.isEmpty ? (self, []) : (rest.count == 1 ? rest[0] : .all(rest), kinds)
        case .member(let side, .builder(let name, let claim), let isNot):
            let (rest, kinds) = claim.withoutKinds(nil)
            return (.member(side, .builder(name, rest), isNot: isNot), kinds.map { $0.map { $0.replacing(name, with: side.expr) } })
        case .solutionSet(.builder(let name, let claim)):
            let (rest, kinds) = claim.withoutKinds(nil)
            return (.solutionSet(.builder(name, rest)), kinds.map { $0.map { $0.replacing(name, with: .variable(x ?? name)) } })
        default: return (self, [])
        }
    }

    /// `k < 4` for `k < 4, k \neq 0` and for `(-\infty, 4)\setminus\{0\}`. `nil` if no single values are left out.
    var withoutExclusions: Claim? {
        switch self {
        case .all(let all):
            let rest = all.filter { !$0.isExclusion }
            return rest.isEmpty || rest.count == all.count ? nil : rest.count == 1 ? rest[0] : .all(rest)
        case .member(let side, .without(let set, .finite), false): return .member(side, set, isNot: false)
        default: return nil
        }
    }

    /// The numbers of `\{1, 2, 3\}` or `x = 1, 2, 3`.
    var listed: [Expr]? {
        switch self {
        case .member(_, .finite(let all), false), .solutionSet(.finite(let all)): return all
        case .any(let all), .all(let all): return isAnswerOfEquation ? all.compactMap { $0.chain?.right?.expr } : nil
        default: return nil
        }
    }

    /// `x > 2` for `x \in \{t \mid t > 2\}`
    func withoutBuilder(_ x: String) -> Claim {
        guard case .member(let side, .builder(let name, let claim), false) = self, side.expr.name == x else { return self }
        return name == x ? claim : claim.map { $0.replacing(name, with: .variable(x)) }
    }

    /// `36-4c > 0` for `D = 36-4c > 0`, unless the letter is one of the unknowns.
    func withoutName(_ old: Claim?) -> Claim {
        guard case .chain(let chain) = self, chain.sides.count > 2, chain.relations[0] == .equal, chain.relations.dropFirst().allSatisfy(\.isInequality), let name = chain.left?.expr.name, old?.variables.contains(name) != true else { return self }
        let rest = Chain(Array(chain.sides.dropFirst()), Array(chain.relations.dropFirst()))
        return rest.exprs.variables.isEmpty || rest.exprs.contains { $0.depends(on: name) } ? self : .chain(rest)
    }

    /// `(2, \infty)` as `x \in (2, \infty)`
    func about(_ x: String) -> Claim {
        switch self {
        case .solutionSet(let set): return .member(Side(.variable(x)), set, isNot: false)
        case .any(let all): return .any(all.map { $0.about(x) })
        case .all(let all): return .all(all.map { $0.about(x) })
        default: return self
        }
    }
}

/// Inequalities, their domains, and solution sets.
extension Judge {
    /// Lines that say where something holds, and the lines that lead to them. `nil` if a line is about something else.
    mutating func bounded(_ raw: Claim, _ step: Step) -> Finding? {
        if raw.isExclusion, !step.isDomain { return tried(raw) ?? exclusion(raw, step) }
        // x \in \mathbb{R}\setminus\{2\} below x-2 \neq 0
        if !step.isDomain, case .member(let side, .without(.reals, .finite(let all)), false) = raw, let x = side.expr.name, state.bounds.exclusions.contains(where: { single($0.written) == x }) { return exclusion(.all(all.map { .chain(Chain(side.expr, .unequal, $0)) }), step) }
        if raw.isSet { notation.isOutward = step.latex.contains("\\rbrack") || step.latex.contains("\\lbrack") }
        let raw = raw.isEmptySet ? .noSolution : raw
        if let result = allButGaps(raw) ?? domain(raw, step) { return result }
        if let x = single(raw), let result = isTooWide(raw, x) ?? hasOtherSign(raw, x) { return result }
        guard var current = recent, raw.isBound || current.written.isBound || state.bounds.question != nil || raw == .noSolution else { return nil }
        if let result = calculated(raw, current) { return result }
        // u < 4 \to x^{2} < 4, and a_{n} > 0.9 \to n > 9
        if case let seen = linked(current, raw), seen != current {
            current = seen
            state.bounds.question = state.bounds.question.map { linked($0, raw) }
            (state.origin, state.bounds.origin) = (seen.written, nil)
        } else if raw.isBound, let u = single(raw), let x = single(current.written), u != x, current.written.isBound, let there = view(raw, x), isSame(current.written, there, x) {
            // x-5\sqrt{x}+4 > 0 \to u^{2}-5u+4 > 0
            (state.origin, state.bounds.question, state.bounds.origin) = (raw, nil, nil)
            return follows(raw, current, u)
        }
        let asked = state.bounds.question ?? current
        let isCalculation = raw.isSet && current.written.isSet && current.written.variables.isEmpty
        guard let x = single(asked.written) ?? single(current.written) ?? (isCalculation ? "x" : nil), raw.variables.isSubset(of: [x]), current.written.variables.isSubset(of: [x]), !state.hasMatrixLetters,
              !(current.written.exprs + raw.exprs).contains(where: { $0.hasMatrix || $0.isComplex || $0.hasOpenPart }) else { return nil }
        // |z-1| < |z+1| is about the plane.
        if x == "z" || x == "w", (current.written.exprs + raw.exprs).contains(where: { !$0.turns(on: x).isEmpty }) { return nil }
        let new = together(raw.about(x), current.written, step, x), isAsked = asked.written.isBound
        if let result = factorSigns(new, current, asked, step, x) ?? lastCaseOnly(new, current, step, x) { return result }
        // 1 > 2x for x > 0
        if let part = step.conditions.first(where: { $0.isBound && isCase($0, Step(claim: $0, isCase: isAsked), [asked.written], x) }) {
            open(part, x)
            current = asked
        }
        switch new {
        // "No real roots" says that the two sides are never equal.
        case .noSolution where isAsked && ["root", "zero", "intercept"].contains(where: step.latex.replacingOccurrences(of: "sqrt", with: "").contains): return region(x).edges(asked.written)?.isEmpty == true ? .correct() : .silent
        case .noSolution: return nothing(new, current, asked, x)
        case .allReals, .member(_, .reals, false): return everything(new, asked, x, isAnswer: new == .allReals || raw == .solutionSet(.reals) && step.latex.contains("="))
        default: break
        }
        if new.variables.isEmpty { return new.isBound ? statement(new, asked, step, x) : nil }
        defer { if new.isBound { state.bounds.previous = new } }
        // "Case 2: x > 1" after the case x > 1
        if step.isNamedCase, state.bounds.condition == nil, let part = state.bounds.part, isSame(part, new, x) {
            open(new, x)
            return .silent
        }
        if let result = worksOutCase(new, asked, x) { return result }
        // n_{1} = 2 for n^{3}+3n^{2}-16n+12 \leq 0 is a zero.
        let zeros = region(x).edges(asked.written) ?? [], isZero = !new.isBound && !asked.written.isAnswer && new.chain?.right.map { side in
            // n = 0 is tried below n = 2, n = -1, while n = 14 follows from n \approx 13.65.
            step.latex.hasPrefix(x + "_") || zeros.contains(number(side.expr)) || !current.written.isBound && zeros.allSatisfy { $0 == $0.rounded() } && hasZeros(current.written, zeros, x)
        } == true
        if !isZero, let result = counted(new, current.written.isBound ? current : asked, x) { return result }
        if !new.isBound { return isAsked ? boundary(new, current, asked, x) : inCase(new, current, step, x) }
        return isAsked ? solve(new, current, step, x) : limit(new, current, step, x)
    }

    /// `x-3 > 0, 1-x > 0` below \sqrt{x-3}+\sqrt{1-x}: no number does both, and still the comma means "and".
    func listed(_ new: Claim, _ step: Step) -> Claim {
        guard case .any(let all) = new, let x = single(new), !step.latex.contains("or"), !step.latex.contains("\\vee"), isDomain(.all(all), x) else { return new }
        return .all(all)
    }

    /// `x > 1, x < -3` below `x-1 > 0, x+3 < 0`: the comma still means "and".
    private func together(_ new: Claim, _ old: Claim, _ step: Step, _ x: String) -> Claim {
        guard case .any(let all) = new, case .all(let parts) = old, all.count == parts.count, !step.latex.contains("or"), !step.latex.contains("\\vee"), zip(all, parts).contains(where: { isSame($0, $1, x) }) else { return new }
        return .all(all)
    }

    /// The last line that something is asked about.
    var recent: Strand<Claim>? {
        guard let identity = state.bounds.identity, identity.line >= state.claim?.line ?? 0, state.expression?.line ?? 0 <= identity.line else { return state.claim }
        return identity
    }

    func isSame(_ a: Claim, _ b: Claim, _ x: String) -> Bool {
        if a == b { return true }
        guard a.variables.union(b.variables).isSubset(of: [x]) else { return false }
        if region(x).compare(a, b)?.isEqual == true { return true }
        // n^{2} > 50 \to n > \sqrt{50}
        let known = always(x)
        // Whoever writes -4 \leq n \leq 3 thinks of negative numbers as well.
        if isNatural(x), b.isAnswer, region(x).edges(b)?.contains(where: { $0 < 0 }) == true { return false }
        guard !known.isEmpty, let gap = region(x).compare(.all([a] + known), .all([b] + known)) else { return false }
        return gap.isEqual && !gap.shared.isEmpty
    }

    /// What holds for a letter anyway: `n > 0` for a number of steps, `u \geq 0` for `u = x^{2}`, `t > 0` for `t = e^{x}`.
    private func always(_ x: String) -> [Claim] {
        func bound(_ relation: Relation, _ value: Expr) -> Claim { .chain(Chain(.variable(x), relation, value)) }
        if isNatural(x) { return [bound(.greater, .zero)] }
        switch link(x) {
        case .power(_, let n)? where n.int.map { $0 % 2 == 0 } == true: return [bound(.greaterOrEqual, .zero)]
        case .power(let base, let n)? where base.variables.isEmpty && !n.variables.isEmpty: return [bound(.greater, .zero)]
        case .root(_, let n)? where n.int.map { $0 % 2 == 0 } == true: return [bound(.greaterOrEqual, .zero)]
        case .function(.abs, _)?: return [bound(.greaterOrEqual, .zero)]
        case .function(.sin, _)?, .function(.cos, _)?: return [bound(.greaterOrEqual, .minusOne), bound(.lessOrEqual, .one)]
        default: return []
        }
    }

    // MARK: One inequality after the other

    private mutating func solve(_ new: Claim, _ current: Strand<Claim>, _ step: Step, _ x: String) -> Finding {
        let region = region(x), asked = state.bounds.question
        if let mistake = closedInfinity(new) {
            fail(new, current)
            return .wrong(mistake, correction: answer(current.truth ?? current.written, like: new, x))
        }
        if current.written.isAnswer, let (need, whole) = keepsExcluded(new, x) { return closed(new, current, need, of: whole, x) }
        if let result = goesBeyond(new, current, step, x) { return result }
        let strands = [current, state.bounds.squared?.squares, asked].compactMap { $0 }.filter(\.written.isBound)
        // The line above, the inequality that this is about, or the first line
        for strand in strands where isSame(strand.written, new, x) {
            if let result = rewritten(new, strand, x) ?? partwise(new, strand, step, x) { return result }
            guard strand.written == state.origin, strand.written.isAnswer, !new.isAnswer, strand.fault == nil else {
                // x+2 \geq 2x+2 for |x+2| \geq 2x+2 in the case x \geq -2: the other case is still to come.
                let isOneCase = strand == asked && !new.isSet && state.bounds.part != nil && !state.bounds.restrictions.isEmpty
                defer { if isOneCase { (state.bounds.question, state.bounds.origin) = (asked, state.origin) } }
                return follows(new, strand, x)
            }
            // x > 0, then x+\frac{1}{x} \geq 2: what was given still holds below.
            begin(new)
            return .correct()
        }
        if let truth = current.truth, isSame(truth, new, x) { return follows(new, Strand(written: truth, line: line), x) }
        if let origin = state.bounds.origin ?? state.origin, origin.isBound, isSame(origin, new, x) { return follows(new, Strand(written: origin, line: line), x) }
        if picks(new, strands, x) { return .correct() }
        if completes(new, x) { return .correct() }
        // Where the line above makes sense
        if !step.isDerived || !new.isAnswer, requires(strands.map(\.written) + [state.origin].compactMap { $0 }, new, x) {
            restrict(new, x)
            return .silent
        }
        if !new.isAnswer, let result = forgetsZero(new, strands.map(\.written), x) { return result }
        if new.isAnswer, isDomain(new, x) {
            restrict(new, x)
            noteAnswer(new)
            return .correct()
        }
        if new.isAnswer, isNeeded(current.written, x) || isDomain(current.written, x), isPositivePart(new, of: current.written, x) {
            restrict(new, x)
            noteAnswer(new)
            return .silent
        }
        // \ln x \leq x-1 for 0 < x < 1 is true for every x.
        if !step.isDerived, !new.isAnswer, current.written.isAnswer, isAlwaysTrue(new, x) {
            begin(new)
            return .correct()
        }
        if !step.isDerived, isNeeded(new, x) {
            begin(new)
            noteAnswer(new)
            return .silent
        }
        let known = state.bounds.restrictions.filter { $0.variables.contains(x) }
        // 2x+2 \leq x+1 for |2x+2| \leq x+1 in the case x > -1, although it has no solution there
        if !known.isEmpty, !step.isCase, !new.isAnswer, let asked, current == asked, let plain = opened(asked.written, x), isSame(plain, new, x) {
            advance(new, asked)
            return .correct(follows: asked.fault)
        }
        if let result = opensWithZero(new, step, x) { return result }
        // x < 3 after the case x > 3
        if !step.isDerived, leavesCase(new, x), isCase(new, step, strands.map(\.written), x) {
            open(new, x)
            return .silent
        }
        // The same as far as the conditions that are already on the page go
        for strand in strands where !known.isEmpty && !changesEnd(new, strand.written, known, x) {
            // With x \geq 2 known, 3x \geq 6 adds nothing, and 3x-1 \geq 4 would be true whatever stands above.
            if strand == current, strand != asked, !step.isCase, !new.isAnswer, !strand.written.isAnswer, isPlainBound(new, x), isPlainBound(strand.written, x), let gap = region.compare(.all(known), .all([strand.written] + known)), gap.isEqual { continue }
            guard let gap = region.compare(.all([strand.written] + known), .all([new] + known)), gap.isEqual, !gap.shared.isEmpty || strand == current, !new.isAnswer || hasKnownEnds(new, [strand.written] + known, x) else { continue }
            if new.isAnswer, let result = afterSquaring(new, strand, x) { return result }
            if let result = hiddenSlip(new, strand, x) { return result }
            advance(new, strand)
            noteAnswer(new)
            return .correct(follows: strand.fault)
        }
        for strand in strands { if let result = leavesOut(new, strand, x) { return result } }
        for strand in strands { if let need = lacking(new, strand.written, x) { return outside(new, strand, need, of: strand.written, x) } }
        // x \leq 3 below x^{2} \leq 9 for 2\ln x \leq \ln 9
        if new.isAnswer, let origin = state.bounds.origin ?? state.origin, let need = lacking(new, origin, x) { return outside(new, current, need, of: origin, x) }
        // x \geq 1 and x < 1 for |x-1|
        if !step.isDerived, isCase(new, step, strands.map(\.written), x) {
            open(new, x)
            return .silent
        }
        if !known.isEmpty, !step.isCase, let result = slipInCase(new, current, x) { return result }
        // x-1 > 0 and x+3 < 0 for (x-1)(x+3) < 0: no number does that, but it had to be looked at.
        for strand in strands + [state.bounds.origin ?? state.origin].compactMap({ $0 }).map({ Strand(written: $0, line: line) }) where !new.isSet && isCaseOfSigns(new, strand.written, x) && region.spans(new)?.isEmpty == true {
            if state.bounds.question == nil { (state.bounds.question, state.bounds.origin) = (strand, state.origin) }
            state.claim = Strand(written: new, line: line)
            return .correct()
        }
        // x > 1 and x < 4, then 1 < x < 4
        if new.isAnswer, let whole = combined(new, x) {
            begin(new)
            return whole
        }
        if let result = builtOnValues(new, x) { return result }
        if isPartOfTable(new, x) { return .silent }
        if let result = squares(new, current) { return result }
        // -4 \geq x > -3
        if new.chain?.exprs.count == 3, region.spans(new)?.isEmpty == true {
            let first = (state.bounds.origin ?? state.origin).map { Strand(written: $0, line: line) }
            return explained(new, strands + [first].compactMap { $0 }.filter(\.written.isBound), current, step, x)
        }
        // The solution of the question or of the case, with one wrong end
        if state.bounds.part != nil || known.isEmpty && state.bounds.isCompleted, let asked, isOneOff(new, asked.written, x) { return explained(new, [asked], asked, step, x) }
        // 3 < x < 20 below 2x > 6 and x < 10
        if let item = state.bounds.partial.last(where: { $0.whole != asked?.written && !isSame($0.whole, new, x) && isOneOff(new, $0.whole, x) && !isOneOff(new, $0.part, x) }) {
            return explained(new, [Strand(written: item.whole, line: item.line)], current, step, x)
        }
        // 3 \leq x < 8 below x-3 < 4 for \sqrt{x-3} < 2: the 3 comes from the domain.
        if state.bounds.part == nil, current.fault == nil, let first = state.bounds.origin ?? state.origin, first.isBound, !first.isAnswer, first != current.written, first.requirements(on: x)?.isEmpty == false, isOneOff(new, first, x), !isOneOff(new, current.written, x) {
            return explained(new, [Strand(written: first, line: state.trail.claims.first { $0.written == first }?.line ?? 0)], current, step, x)
        }
        let isResult = state.bounds.part != nil && isOneOff(new, .all([current.written] + known), x)
        // -2 < x \leq 5 below x > -2 \text{ and } x \leq 3
        if known.isEmpty, state.bounds.part == nil, asked == nil, current.fault == nil, new.isSet || new.chain?.exprs.count == 3, let both = bothBounds(current, x), isOneOff(new, both, x) { return explained(new, [Strand(written: both, line: current.line)], current, step, x) }
        let isRestated = !isResult && current.written.isAnswer && !isWeaker(new, current.written, x) && current.written.isBound && !new.isSet && !isSimplified(current.written, new) && !isTurnedAround(current.written, new, x)
        if isRestated, !step.isDerived {
            begin(new)
            noteAnswer(new)
            return .silent
        }
        // The next exercise
        if !step.isDerived, isRestated || isNext(new, current.written) { return fresh(new, current) }
        // x > 3 \Rightarrow x^{2} > 9: true, but not the same.
        if step.isDerived, current.written.isAnswer, asked == nil, !new.isSet || !isOneOff(new, current.written, x), isImplied(new, by: current.written, x) {
            begin(new)
            return new.isSet || new.isAnswer && hasSameEnds(current.written, new, x) ? .silent : .correct(follows: current.fault)
        }
        // 2x > 4 \to x > 3, one condition of several: only this line counts. A solution of all of them comes later.
        if !current.written.isAnswer, let asked, isPicked(current, from: asked, x) { return explained(new, [current], current, step, x) }
        for strand in strands { if let result = partwise(new, strand, step, x, least: 5) { return result } }
        return explained(new, strands, current, step, x)
    }

    /// `x \geq -1` below `x+1 > 0`, although `x > 3` is known as well. With `x \neq -1` on the page it would be right the other way round.
    private func changesEnd(_ new: Claim, _ old: Claim, _ known: [Claim], _ x: String) -> Bool {
        let region = region(x)
        guard hasSameEnds(old, new, x), let ends = region.edges(old) else { return false }
        return ends.contains { end in region.holds(old, at: end) != region.holds(new, at: end) && !known.contains { region.edges($0)?.contains { abs($0 - end) < 1e-9 } == true } }
    }

    /// `[-1, 2]` says too much below `x > -2` and `-1 \leq x \leq 1`, and `(-\infty, 1]` below `\frac{1}{x-1} < 0`.
    private func hasKnownEnds(_ new: Claim, _ all: [Claim], _ x: String) -> Bool {
        let region = region(x), known = all.compactMap { region.edges($0) }.joined()
        guard let ends = region.edges(new), ends.allSatisfy({ end in known.contains { abs($0 - end) <= 1e-9 * max(1, abs(end)) } }) else { return false }
        // [-4, 3] in the case x < 3, and [1, \infty) where x = 5 is left out further up
        let points = region.compare(.all(all), new)?.extra.compactMap(\.root) ?? []
        return points.isEmpty || !new.isSet && (ends.count < 2 || !points.contains { root in ends.contains { abs($0 - root.value) < 1e-9 } })
    }

    /// `x > -2, x < -3` for `x+2 < 0, x+3 < 0`: every condition of a list counts, also if the whole comes out the same. For `x^{2} \geq 4, x > 3` nobody needs `x \leq -2`.
    private mutating func partwise(_ new: Claim, _ strand: Strand<Claim>, _ step: Step, _ x: String, least: Int = 1) -> Finding? {
        var old: [Claim] = [], left: [Claim] = []
        switch (strand.written, new) {
        case (.all(let a), .all(let b)), (.any(let a), .any(let b)): (old, left) = (a, b)
        default: return nil
        }
        guard old.count == left.count else { return nil }
        var open: [Claim] = []
        for part in old {
            if let i = left.firstIndex(where: { isSame($0, part, x) }) { left.remove(at: i) } else { open.append(part) }
        }
        guard open.count == 1, let gap = region(x).compare(open[0], left[0]), let found = InequalityDiagnosis(region: region(x), equations: equations, old: open[0], new: left[0], gap: gap, given: [], notation: notation).explain(), found.mistake.weight >= least, !found.isPartial || !isSame(strand.written, new, x) else { return nil }
        fail(new, strand)
        let whole = new.isAnswer && region(x).spans(strand.written)?.isEmpty == false ? answer(strand.written, like: new, x) : nil
        return .wrong(found.mistake, correction: whole ?? found.right ?? answer(open[0], like: left[0], x), follows: strand.fault)
    }

    /// `x^{2}-4x+7 > 0 \to (x-2)^{2}+7 > 0`: both are true for every x, and still there is a slip.
    private mutating func rewritten(_ new: Claim, _ strand: Strand<Claim>, _ x: String) -> Finding? {
        guard !new.isAnswer, let a = strand.written.chain, let b = new.chain, a.exprs.count == 2, b.exprs.count == 2, a.relations == b.relations, new.variables == [x], let spans = region(x).spans(new), spans.isEmpty || spans[0].isEverything else { return nil }
        let atom = algebra.atom(.variable(x)), forms = (a.exprs + b.exprs).compactMap { algebra.form($0) }
        guard forms.count == 4, forms.allSatisfy(\.isPolynomial) else { return nil }
        let p = forms[0].top - forms[1].top, q = forms[2].top - forms[3].top, left = forms[0].top.coefficients(in: atom), right = forms[2].top.coefficients(in: atom)
        guard p.degree(in: atom) == q.degree(in: atom), left.count == right.count, left.count > 1, let first = left.last?.constant, let last = right.last?.constant, p.scaled(by: last) != q.scaled(by: first),
              let found = equations.explain(Chain(a.exprs[0], .equal, a.exprs[1]), .relation(Chain(b.exprs[0], .equal, b.exprs[1]))), found.mistake.weight >= 3, ![.coefficient, .oneSided, .missingTerm, .extraTerm, .notEqual].contains(found.mistake.kind) else { return nil }
        fail(new, strand)
        return .wrong(found.mistake, correction: found.right.map { Chain($0.sides, a.relations).latex }, follows: strand.fault)
    }

    /// `k < 4, k \neq 0` for `16-4k > 0`: with other letters on the page there may be a reason further up, as in `kx^{2}+4x+1 = 0`.
    private mutating func leavesOut(_ new: Claim, _ strand: Strand<Claim>, _ x: String) -> Finding? {
        let region = region(x), hasReason = !state.units.names.subtracting([x]).isEmpty
        guard new.isAnswer, let gap = region.compare(strand.written, new), gap.extra.isEmpty, !gap.isCoarse, let first = gap.missing.first?.root, gap.missing.allSatisfy({ $0.root != nil }) else { return nil }
        if let bare = new.withoutExclusions, isSame(strand.written, bare, x) {
            if hasReason {
                advance(new, strand)
                return .correct(follows: strand.fault)
            }
            fail(new, strand)
            return .wrong(Mistake(.excludedValue, "Try $\(x)=\(tidy(first.expr).latex)$ in the line above: it fits, so it does not have to be left out."), correction: answer(strand.truth ?? strand.written, like: new, x), follows: strand.fault)
        }
        // (-\infty, 0) \cup (0, 4)
        guard hasReason, let edges = region.edges(strand.written), gap.missing.allSatisfy({ part in !edges.contains { abs($0 - part.root!.value) < 1e-9 } }) else { return nil }
        advance(new, strand)
        return .silent
    }

    /// `x \leq -5 \text{ or } x \geq 3` below the wrong zeros `x = -5, x = 3` of `x^{2}-2x-15 \geq 0`: right for these zeros.
    private mutating func builtOnValues(_ new: Claim, _ x: String) -> Finding? {
        // x_{1} = 5 and x_{2} = -5 on two lines
        let others = others(x).map { number($0) }, listed: (Claim) -> Claim = { if case .all(let all) = $0 { return .any(all) } else { return $0 } }
        guard let current = state.claim, let fault = current.fault, !current.written.isBound, new.isAnswer, let asked = state.bounds.question, hasSameEnds(asked.written, asked.written, x), let ends = region(x).edges(new)?.sorted(), ends.count == 2,
              case let last = region(x).spans(listed(current.written))?.compactMap(\.from?.value) ?? [], case let values = (last + (last.count == 1 ? others.filter { abs($0 - last[0]) > 1e-9 } : [])).sorted(), values.count == 2, zip(ends, values).allSatisfy({ abs($0 - $1) < 1e-9 }), let old = region(x).edges(asked.written), old.count == 2 else { return nil }
        let region = region(x), low = min(ends[0], old.min()!) - 1, high = max(ends[1], old.max()!) + 1
        guard [low, high].allSatisfy({ region.holds(new, at: $0) == region.holds(asked.written, at: $0) }), region.holds(new, at: ends[0]) == region.holds(asked.written, at: old[0]), region.holds(new, at: ends[1]) == region.holds(asked.written, at: old[1]) else { return nil }
        advance(new, Strand(written: asked.written, fault: fault, line: line))
        return .correct(follows: fault)
    }

    /// `x < -3` below `x = -3, x = 5`: the first part in which the sign is looked at.
    private mutating func isPartOfTable(_ new: Claim, _ x: String) -> Bool {
        guard let current = state.claim, !current.written.isBound, let asked = state.bounds.question, !state.bounds.table.contains(new), let values = region(x).spans(current.written), values.count > 1, values.allSatisfy(\.isPoint),
              let part = region(x).spans(new), part.count == 1, !part[0].isLeftClosed, !part[0].isRightClosed, part[0].from == nil || !state.bounds.table.isEmpty else { return false }
        let points = values.compactMap(\.from?.value), ends = [part[0].from, part[0].to].compactMap { $0?.value }
        guard !ends.isEmpty, ends.allSatisfy({ end in points.contains { abs($0 - end) < 1e-9 } }), !points.contains(where: { point in region(x).holds(new, at: point) }) else { return false }
        state.bounds.table.append(new)
        if region(x).compare(asked.written, new)?.extra.isEmpty == true { state.bounds.partial.append(.init(line: line, part: new, whole: asked.written)) }
        return true
    }

    /// Whether one line gives the other without being meant as another way to write it, as `[3, \infty)` for `x > 3` or `x > 2` for `x > \frac{6}{2}` are.
    private func isImplied(_ new: Claim, by old: Claim, _ x: String) -> Bool {
        !isSimplified(old, new) && !(new.isSet && hasSameEnds(old, new, x)) && region(x).compare(old, new).map { $0.missing.isEmpty && !$0.isCoarse } == true
    }

    /// Whether nothing speaks against it wherever both sides have a value.
    private func isAlwaysTrue(_ new: Claim, _ x: String) -> Bool {
        guard let chain = new.chain, chain.exprs.count == 2, chain.sides.count == 2, let other: Relation = [.less: .greaterOrEqual, .lessOrEqual: .greater, .greater: .lessOrEqual, .greaterOrEqual: .less][chain.relations[0]] else { return false }
        return region(x).spans(.chain(Chain(chain.exprs[0], other, chain.exprs[1])))?.isEmpty == true
    }

    /// Goes on from a line that this one agrees with.
    mutating func follows(_ new: Claim, _ strand: Strand<Claim>, _ x: String) -> Finding {
        let origin = state.bounds.origin ?? state.origin
        if strand == state.bounds.question { (state.origin, state.bounds.question, state.bounds.origin, state.bounds.squared) = (origin, nil, nil, nil) }
        if new.isAnswer, let result = afterSquaring(new, strand, x) { return result }
        advance(new, strand)
        _ = completes(new, x, isOnlyWhole: true)
        if new.isAnswer {
            noteAnswer(new)
            if strand.fault == nil, let origin {
                if let need = lacking(new, origin, x) { return outside(new, strand, need, of: origin, x) }
                // (-\infty, 1] \cup [2, \infty) for (x-2)(x-1) \geq 0, but \frac{x-2}{x-1} \geq 0 is what was asked.
                if let need = excluded(new, origin, x) { return closed(new, strand, need, of: origin, x) }
            }
        }
        return .correct(follows: strand.fault)
    }

    /// `\sqrt{x+2} > x \to x+2 > x^{2}`: only the same where both sides are positive, so the first line is still what is asked.
    private mutating func squares(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard !new.isAnswer, let a = current.written.chain, let b = new.chain, a.exprs.count == 2, b.exprs.count == 2, a.exprs.allSatisfy({ !$0.variables.isEmpty }), a.exprs.contains(where: { if case .root = $0 { return true } else { return false } }),
              let ratio = EquationDiagnosis.ratio(.power(a.exprs[0], 2), .power(a.exprs[1], 2), b.exprs[0], b.exprs[1]), b.relations[0] == (ratio > 0 ? a.relations[0] : a.relations[0].flipped) else { return nil }
        if state.bounds.question == nil { (state.bounds.question, state.bounds.origin) = (current, state.origin) }
        let squares = Strand(written: new, fault: current.fault, line: line)
        state.bounds.squared = .init(asked: current.written, squares: squares)
        state.claim = squares
        return .silent
    }

    /// `x < -1` or `x > 2` for `\sqrt{x+2} < x`: right for the squares, but not for the line that was squared.
    private mutating func afterSquaring(_ new: Claim, _ strand: Strand<Claim>, _ x: String) -> Finding? {
        let region = region(x), known = state.bounds.restrictions
        guard strand.fault == nil, let whole = state.bounds.squared?.asked, let gap = region.compare(.all([whole] + known), .all([new] + known)), !gap.isEqual, let part = gap.extra.first ?? gap.missing.first else { return nil }
        advance(new, strand)
        noteAnswer(new)
        state.bounds.partial.append(.init(line: line, part: new, whole: whole))
        let at = "$\(x)=\(Difference.text(InequalityDiagnosis.sample(part)))$", first = whole.chain.map { "$\($0.latex)$" } ?? "the first line"
        let hint = gap.extra.isEmpty ? "\(at) is missing here, although it fits \(first)." : "\(at) fits here, but not in \(first)."
        return .incomplete(Mistake(.squaringAddsSolutions, "Squaring can change the solutions: \(hint)"), correction: answer(whole, like: new, x))
    }

    mutating func noteAnswer(_ new: Claim) {
        guard new.isAnswer, !state.bounds.solved.contains(new) else { return }
        state.bounds.solved = state.bounds.solved.suffix(4) + [new]
    }

    /// The first thing that a line forgets about where the old one has a value, if it is right apart from that.
    private func lacking(_ new: Claim, _ old: Claim, _ x: String) -> Requirement? {
        guard let needs = old.requirements(on: x), !needs.isEmpty else { return nil }
        let region = region(x), known = state.bounds.restrictions.filter { $0.variables.contains(x) }
        guard let gap = region.compare(old, .all([new] + needs.map(\.claim))), gap.isEqual, !gap.shared.isEmpty else { return nil }
        // [0, \infty) for \frac{1}{x} > 0 has the wrong bracket.
        if new.isAnswer, let out = region.compare(old, new)?.extra, out.allSatisfy({ $0.root != nil }), let spans = region.spans(new), spans.contains(where: { span in out.contains { $0.root == span.from || $0.root == span.to } }) { return nil }
        return needs.first { region.compare(.all([new] + known), .all([new, $0.claim] + known))?.isEqual == false }
    }

    /// The denominator that is zero at an end of the solution.
    private func excluded(_ new: Claim, _ old: Claim, _ x: String) -> Requirement? {
        guard let needs = old.requirements(on: x), let out = region(x).compare(old, new)?.extra, !out.isEmpty else { return nil }
        let roots = out.compactMap(\.root), known = state.bounds.restrictions
        guard roots.count == out.count, new.isSet || roots.contains(where: { root in known.allSatisfy { region(x).holds($0, at: root.value) } }) else { return nil }
        return needs.first { need in need.denominator != nil && roots.contains { !region(x).holds(need.claim, at: $0.value) } }
    }

    private mutating func closed(_ new: Claim, _ strand: Strand<Claim>, _ need: Requirement, of whole: Claim, _ x: String) -> Finding {
        state.bounds.partial.append(.init(line: line, part: new, whole: whole))
        let zero = region(x).compare(whole, new)?.extra.compactMap(\.root).first { !region(x).holds(need.claim, at: $0.value) }.map { tidy($0.expr).latex } ?? ""
        return .incomplete(Mistake(.domain, "$\(x)=\(zero)$ still has to be left out: it makes the denominator \(need.part.inline) zero."), correction: answer(whole, like: new, x))
    }

    /// `x-1 < 9` for `\sqrt{x-1} < 3`: right where the root has a value.
    private mutating func outside(_ new: Claim, _ strand: Strand<Claim>, _ need: Requirement, of whole: Claim, _ x: String) -> Finding {
        advance(new, strand)
        state.bounds.partial.append(.init(line: line, part: new, whole: whole))
        guard new.isAnswer else { return .correct(note: "Keep in mind for the end: \(need.text).", follows: strand.fault) }
        let origin = state.bounds.origin ?? state.origin ?? strand.written
        let gap = region(x).compare(.all([new, need.claim]), new)?.extra.first.map(InequalityDiagnosis.sample) ?? 0, at = "$\(x)=\(Difference.text(gap))$"
        let why = need.denominator.map { "\(at) makes the denominator \($0.inline) zero" } ?? "\(need.part.inline) has no value for \(at)"
        return .incomplete(Mistake(.domain, "This is not limited to the domain yet: \(why)."), correction: answer(origin, like: new, x))
    }

    /// Whether this line and an earlier one together give what was asked there: the second half of `|x-3| \leq 4`, or the domain.
    private mutating func completes(_ new: Claim, _ x: String, isOnlyWhole: Bool = false) -> Bool {
        var isDone = false
        for item in state.bounds.partial where item.part != new {
            let isWhole = isSame(item.whole, new, x)
            guard isWhole || !isOnlyWhole && isRest(new, of: item, x) else { continue }
            cleared.accept(item.line)
            state.bounds.partial.removeAll { $0 == item }
            if isWhole, !isOnlyWhole { state.claim = Strand(written: new, line: line) }
            if !isWhole, !isDone {
                (state.bounds.question, state.bounds.isCompleted) = (Strand(written: item.whole, line: item.line), true)
                state.claim = Strand(written: new, line: line)
                state.origin = new
            }
            isDone = true
        }
        return isDone
    }

    /// `x \geq 3` below `x < 7` for `\sqrt{x-3} < 2`, but not `3 \leq x < 8`: every end has to belong to the whole.
    private func isRest(_ new: Claim, of item: Bounds.Partial, _ x: String) -> Bool {
        let region = region(x)
        func has(_ claim: Claim, _ end: Double, isAlike: Bool = true) -> Bool { region.edges(claim)?.contains { abs($0 - end) < 1e-9 } == true && (!isAlike || region.holds(claim, at: end) == region.holds(new, at: end)) }
        guard let ends = region.edges(new) else { return false }
        if isSame(item.whole, .all([item.part, new]), x) { return ends.allSatisfy { has(item.whole, $0) } || isNeeded(new, x) || isDomain(new, x) }
        // [-3, 3) below \{-3, 3\} for x^{2} \leq 9 is no second half.
        guard isSame(item.whole, .any([item.part, new]), x), region.spans(item.part)?.allSatisfy(\.isPoint) != true || !ends.contains(where: { has(item.part, $0, isAlike: false) }) else { return false }
        return ends.allSatisfy { has(item.whole, $0) || has(item.part, $0, isAlike: false) }
    }

    /// Solved inequalities further up that hold together, or are cases of one.
    private func combined(_ new: Claim, _ x: String) -> Finding? {
        let all = state.bounds.solved.filter { single($0) == x }
        guard all.count > 1, state.bounds.part == nil else { return nil }
        for count in 2...all.count {
            let last = Array(all.suffix(count))
            if isSame(.all(last), new, x) || isSame(.any(last), new, x) && !last.contains(where: { isSame($0, new, x) }) { return .correct() }
        }
        return nil
    }

    /// `x > 2` and `x \leq 5`, solved one after the other, if a set such as `(2, 5)` ends at both.
    private func solvedList(_ new: Claim, _ current: Strand<Claim>, _ x: String) -> Strand<Claim>? {
        let all = state.bounds.solved.filter { single($0) == x && !$0.isSet }, region = region(x)
        guard all.count > 1, let spans = region.spans(new), let ends = region.edges(new), ends.count > 1, let known = region.edges(current.written), !isPart(ends, of: known) else { return nil }
        let whole = spans.count > 1 ? Claim.any(all.suffix(2)) : .all(all.suffix(2))
        guard let edges = region.edges(whole), isPart(ends, of: edges), region.spans(whole)?.isEmpty == false else { return nil }
        return Strand(written: whole, line: current.line)
    }

    private func isPart(_ values: [Double], of all: [Double]) -> Bool { values.allSatisfy { value in all.contains { abs($0 - value) < 1e-9 } } }

    /// A line that starts from other numbers, in the same form: the next exercise of a list.
    private func isNext(_ new: Claim, _ old: Claim) -> Bool {
        guard state.origin == old, old.isAnswer || !new.isAnswer, !isFactored(old, new), let a = old.chain, let b = new.chain, a.sides.count == b.sides.count else { return false }
        // -x^{2}+4 > 0 and x^{2}-4 > 0 belong together.
        if a.exprs.count == 2, b.exprs.count == 2, Solver.isMultiple(Chain(a.exprs[0], .equal, a.exprs[1]), Chain(b.exprs[0], .equal, b.exprs[1])) { return false }
        func shape(_ e: Expr) -> Expr {
            switch e {
            case .number, .decimal: return .one
            case .negative(let a): return shape(a)
            default: return e.with(e.children.map(shape))
            }
        }
        return a.exprs.map(shape) == b.exprs.map(shape)
    }

    /// `x > \frac{12}{4}` to `x > 4`: the number is worked out, not a second condition.
    private func isSimplified(_ old: Claim, _ new: Claim) -> Bool {
        guard let a = old.chain, let b = new.chain, a.sides.count == b.sides.count, a.exprs.count == b.exprs.count else { return false }
        let pairs = zip(a.exprs, b.exprs).filter { $0 != $1 }
        guard !pairs.isEmpty, pairs.allSatisfy({ $0.variables.isEmpty && $1.variables.isEmpty }) else { return false }
        return pairs.allSatisfy { p, q in tidy(p) != p || q.hasDecimals && !p.hasDecimals && p.int == nil && abs(number(p) - number(q)) <= 0.1 * abs(number(p)) }
    }

    /// `x > 2` for `x > 2, x > 5`, where the other condition alone says everything
    private func isWeaker(_ new: Claim, _ old: Claim, _ x: String) -> Bool {
        let all: [Claim]
        switch old {
        case .all(let parts), .any(let parts): all = parts
        default: return false
        }
        return all.contains { isSame($0, new, x) } && all.contains { isSame($0, old, x) }
    }

    /// `4 > x` as `x > 4`, or `x < -3 \text{ or } x > 2` as `-3 < x < 2`: the same ends, but not the same numbers.
    private func isTurnedAround(_ old: Claim, _ new: Claim, _ x: String) -> Bool {
        if let a = old.chain, let b = new.chain, a.exprs.count == 2, a.relations == b.relations, a.exprs == b.exprs.reversed() { return true }
        return hasSameEnds(old, new, x) && region(x).edges(old)?.count != 1
    }

    private func hasSameEnds(_ old: Claim, _ new: Claim, _ x: String) -> Bool {
        guard let ends = region(x).edges(old), !ends.isEmpty, let others = region(x).edges(new), others.count == ends.count else { return false }
        return zip(ends, others).allSatisfy { abs($0 - $1) < 1e-9 }
    }

    /// Says what is wrong, if the line is meant to follow.
    mutating func explained(_ new: Claim, _ strands: [Strand<Claim>], _ current: Strand<Claim>, _ step: Step, _ x: String) -> Finding {
        let region = region(x)
        // -1 < x < 2 below x^{2}-x-2 < 0, which was left aside
        if let last = state.bounds.previous, last != current.written, isSame(last, new, x) { return .correct() }
        // 2^{n+1} > 2n^{2} \to 2n^{2} \geq (n+1)^{2} goes on with the estimate.
        if !new.isAnswer, let a = current.written.chain, let b = new.chain, let shared = a.right?.expr, !shared.variables.isEmpty, shared == b.left?.expr, let first = a.relations.last, let next = b.relations.first, first.isInequality, next == first || next == first.otherStrictness { return fresh(new, current) }
        // k < 5, k \neq 0: the slip is in the first part.
        if let bare = new.withoutExclusions, let gap = region.compare(bare, new), strands.contains(where: { strand in gap.extra.isEmpty && gap.missing.allSatisfy { $0.root.map { region.holds(strand.written, at: $0.value) } == true } && !isSame(strand.written, bare, x) }) { return explained(bare, strands, current, step, x) }
        // [1, 4) for x < 4 in the case x \geq 1
        let known = new.isSet || new.chain?.sides.count == 3 && state.bounds.part != nil ? state.bounds.restrictions.filter { $0.variables == [x] } : [], isInCase = !known.isEmpty && current != state.bounds.question && region.spans(.all(known + [current.written]))?.isEmpty == false && !isSame(.all(known + [current.written]), current.written, x)
        let strands = isInCase ? strands.map { $0 == current ? Strand(written: .all(known + [$0.written]), truth: $0.truth.map { .all(known + [$0]) }, fault: $0.fault, line: $0.line) : $0 } : strands
        // With solutions from the other cases as well, it is the answer to the question.
        if isInCase || new.isSet && !known.isEmpty && state.bounds.part != nil && current != state.bounds.question, let asked = state.bounds.question, let more = region.compare(.all([asked.written, new] + known), .all([asked.written, new]))?.extra, !more.isEmpty { return explained(new, [asked], asked, step, x) }
        let list = new.isSet ? solvedList(new, current, x) : nil
        var best: (found: InequalityDiagnosis.Found, strand: Strand<Claim>)?
        for strand in list.map({ [$0] }) ?? strands {
            guard let gap = region.compare(strand.written, new) else {
                // Too many solutions to list: the two sides can still be compared.
                if let a = strand.written.chain, let b = new.chain, let result = proportional(a, b, new, strand) { return result }
                continue
            }
            if gap.isCoarse { return fresh(new, current) }
            guard let found = InequalityDiagnosis(region: region, equations: equations, old: strand.written, new: new.withoutBuilder(x), gap: gap, given: state.bounds.restrictions, notation: notation).explain(), found.mistake.weight > best?.found.mistake.weight ?? Int.min else { continue }
            best = (found, strand)
        }
        guard case (var found, let strand)? = best else { return fresh(new, current) }
        found.mistake = naming(strand, in: found.mistake)
        let isPartOf = strands.contains { $0 != strands[0] } || !state.bounds.restrictions.isEmpty
        let isMeant = step.isDerived || isOneOff(new, strand.written, x) || new.isSet && step.latex.contains("=") || (new.isAnswer ? !isPartOf || found.mistake.weight >= 5 : found.mistake.weight >= 5 || isNear(strand.written, new))
        guard isMeant else { return isPartOf ? .silent : fresh(new, current) }
        let right = new.isAnswer ? answer(strand.truth ?? strand.written, like: new, x) ?? found.right : found.right
        if found.isPartial {
            // The other part may stand on the next line.
            state.bounds.partial.append(.init(line: line, part: new, whole: strand.written))
            fail(new, strand)
            noteAnswer(new)
            return .incomplete(found.mistake, correction: right)
        }
        fail(new, strand)
        if isHalf(new, strand.written, x) { state.bounds.partial.append(.init(line: line, part: new, whole: strand.written)) }
        // 2x > 6 and x < 10 may be two conditions. 3 < x < 10 will show it.
        else if new.isAnswer, state.origin == strand.written, let gap = region.compare(strand.written, new), !gap.missing.isEmpty, !gap.extra.isEmpty, gap.shared.contains(where: { $0.root == nil }), !strand.written.exprs.contains(where: { !$0.turns(on: x).isEmpty }) { state.bounds.partial.append(.init(line: line, part: new, whole: .all([strand.written, new]))) }
        return .wrong(found.mistake, correction: right, follows: strand.fault)
    }

    /// `L = (-\infty, 10)` below `x < 10` for `\sqrt{x-1} < 3`, or `L = (-\infty, 3)` for the case `x < 2`: right in the last step, but no solution yet.
    private mutating func goesBeyond(_ new: Claim, _ current: Strand<Claim>, _ step: Step, _ x: String) -> Finding? {
        let asked = state.bounds.question?.written ?? state.bounds.origin ?? state.origin ?? current.written, region = region(x)
        guard new.isSet, !state.bounds.restrictions.isEmpty, asked != current.written, isSame(current.written, new, x), !isSame(asked, new, x), case let needs = asked.requirements(on: x) ?? [], state.bounds.part != nil || !needs.isEmpty else { return nil }
        let part = state.bounds.part.map { [$0] } ?? [], whole = Claim.all([new] + part + needs.map(\.claim))
        guard let extra = region.compare(whole, new)?.extra, let out = extra.first(where: { !part.isEmpty && $0.root == nil }) ?? extra.first, isSame(whole, .all([asked] + part), x) else { return nil }
        advance(new, current)
        guard step.latex.contains("=") else { return .silent }
        state.bounds.partial.append(.init(line: line, part: new, whole: whole))
        let value = InequalityDiagnosis.sample(out), at = "$\(x)=\(out.root.map { tidy($0.expr).latex } ?? Difference.text(value))$", right = answer(whole, like: new, x)
        if let need = needs.first(where: { !region.holds($0.claim, at: value) }) {
            return .incomplete(Mistake(.domain, "This is not limited to the domain yet: \(need.denominator.map { "\(at) makes the denominator \($0.inline) zero" } ?? "\(need.part.inline) has no value for \(at)")."), correction: right)
        }
        guard let chain = part.first?.chain else { return .silent }
        return .incomplete(Mistake(.inequalityRegion, "Here only the case $\(chain.latex)$ counts, and \(at) does not belong to it."), correction: right)
    }

    /// Shows the inequality in a hint that speaks of "the line above", if other lines stand in between.
    func naming(_ strand: Strand<Claim>, in mistake: Mistake) -> Mistake {
        guard strand.line + 1 < line, let chain = strand.written.chain, chain.sides.count == 2 else { return mistake }
        var result = mistake
        for name in ["the line above", "The line above"] { result.hint = result.hint.replacingOccurrences(of: name, with: "$\(chain.latex)$") }
        return result
    }

    /// `x \leq -14 \text{ or } x \geq 1` for `|2x+6| \geq 8-x`: every end but one is right, so it is meant as the solution.
    /// `x > 1` and `x < 4`, on one line or on two
    private func bothBounds(_ current: Strand<Claim>, _ x: String) -> Claim? {
        func isBound(_ claim: Claim) -> Bool { claim.chain.map { $0.exprs.count == 2 && $0.relations[0].isInequality } == true && claim.isAnswer && single(claim) == x }
        if case .all(let all) = current.written { return all.count == 2 && all.allSatisfy(isBound) ? current.written : nil }
        let all = state.bounds.solved
        guard current.line >= line - 1, all.count == 2, all[1] == current.written, all.allSatisfy(isBound), state.trail.claims.count < 5, region(x).spans(.all(all))?.isEmpty == false else { return nil }
        return .all(all)
    }

    /// `3x-1 \geq 4` or `-5 < 1-x < 1`: nothing but lines and numbers
    private func isPlainBound(_ claim: Claim, _ x: String) -> Bool {
        guard let chain = claim.chain, chain.exprs.count == chain.sides.count, chain.relations.allSatisfy(\.isInequality) else { return false }
        return zip(chain.exprs, chain.exprs.dropFirst()).allSatisfy { solver.polynomial(Chain($0, .equal, $1), x)?.count == 2 }
    }

    private func isOneOff(_ new: Claim, _ old: Claim, _ x: String) -> Bool {
        guard new.isAnswer, let a = region(x).spans(old), let b = region(x).spans(new), a.count == b.count else { return false }
        let pairs = zip(a, b).flatMap { [($0.from?.value, $1.from?.value), ($0.to?.value, $1.to?.value)] }.filter { $0 != nil || $1 != nil }
        return pairs.count > 1 && pairs.allSatisfy { $0 != nil && $1 != nil } && pairs.filter { abs($0! - $1!) > 1e-9 * max(1, abs($0!)) }.count == 1
    }

    /// `x-3 \leq 4` for `|x-3| \leq 4`: true for all solutions, but not enough. `x < 8` has a wrong end.
    private func isHalf(_ new: Claim, _ old: Claim, _ x: String) -> Bool {
        let region = region(x)
        if case .any = new { return false }
        guard new.isAnswer || old.exprs.count > 2 || old.exprs.contains(where: { !$0.turns(on: x).isEmpty }), let gap = region.compare(old, new), gap.missing.isEmpty, !gap.shared.isEmpty, let ends = region.edges(old), let some = region.edges(new), some.count < ends.count else { return false }
        return some.allSatisfy { end in ends.contains { abs($0 - end) <= 1e-9 * max(1, abs(end)) } && region.holds(old, at: end) == region.holds(new, at: end) }
    }

    func isNear(_ old: Claim, _ new: Claim) -> Bool { isFactored(old, new) || zip(old.chains, new.chains).contains { isNear($0, $1) || isCollected($0, $1) || hasNearTops($0, $1) } || isOneSided(old, new) }

    /// `\frac{(x+1)^{2}}{x+3} < 0` below `\frac{x^{2}-1}{x+3} < 0`
    private func hasNearTops(_ old: Chain, _ new: Chain) -> Bool {
        guard old.exprs.count == 2, new.exprs.count == 2, old.relations == new.relations, old.exprs[1].isZero, new.exprs[1].isZero, case let (p, q) = InequalityDiagnosis.tops(old.exprs[0], new.exprs[0]), p != old.exprs[0] else { return false }
        return isNear(Chain(p, old.relations[0], .zero), Chain(q, new.relations[0], .zero))
    }

    /// `3x > 5` below `5x-3 > 2x+1`: the terms with the unknown are put together rightly, so the line is meant as the next step.
    private func isOneSided(_ old: Claim, _ new: Claim) -> Bool {
        guard let x = single(new), let a = old.chain, let b = new.chain, a.exprs.count == 2, b.exprs.count == 2, a.relations[0].isInequality, b.relations[0].isInequality, b.exprs.contains(where: { !$0.depends(on: x) }) else { return false }
        let isOpen = a.exprs.allSatisfy { $0.depends(on: x) } || a.exprs.contains { side in side.terms.count > 2 || side.factors.count > 1 && side.factors.contains { $0.terms.count > 1 } }
        guard isOpen, let p = solver.polynomial(Chain(a.exprs[0], .equal, a.exprs[1]), x), let q = solver.polynomial(Chain(b.exprs[0], .equal, b.exprs[1]), x), p.count == 2, q.count == 2 else { return false }
        let ratio = q[1] / p[1]
        guard abs(abs(ratio) - 1) < 1e-9 else { return false }
        func isGreater(_ chain: Chain) -> Bool { chain.relations[0] == .greater || chain.relations[0] == .greaterOrEqual }
        return (ratio > 0) == (isGreater(a) == isGreater(b))
    }

    /// `5x+3 \leq 9` for `4x+3-x \leq 9`: only like terms were put together.
    private func isCollected(_ old: Chain, _ new: Chain) -> Bool {
        guard old.exprs.count == 2, new.exprs.count == 2, old.relations == new.relations, let i = [0, 1].first(where: { tidy(old.exprs[1 - $0]) == tidy(new.exprs[1 - $0]) }) else { return false }
        var (p, q) = (old.exprs[i], new.exprs[i])
        if case .quotient(let top, let bottom) = p, case .quotient(let other, bottom) = q { (p, q) = (top, other) }
        let (a, b) = (p.terms, q.terms)
        return a.count > 2 && b.count < a.count && tidy(p).terms.count < a.count && b.allSatisfy { $0.factors.count < 3 }
    }

    private func isFactored(_ old: Claim, _ new: Claim) -> Bool {
        guard let x = single(new) else { return false }
        return InequalityDiagnosis.isFactored(old, new, x, algebra)
    }

    /// Inequalities with several letters: `2x+3y \leq 6 \to 3y \leq 6-2x \to y \leq 2-\frac{2}{3}x`
    mutating func lettered(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let a = current.written.chain, let b = new.chain, a.exprs.count == 2, b.exprs.count == 2, a.relations[0].isInequality, b.relations[0].isInequality else { return nil }
        if let result = proportional(a, b, new, current) { return result }
        // Solved for a letter, with a slip that explains itself. The first line may as well be followed by the next condition.
        guard state.origin != current.written, a.variables == b.variables, b.exprs.contains(where: { $0.name != nil }), !isSolved(current.written),
              let found = equations.explain(Chain(a.exprs[0], .equal, a.exprs[1]), .relation(Chain(b.exprs[0], .equal, b.exprs[1]))), found.mistake.weight >= 5 else { return nil }
        let right = found.right.flatMap { right in
            EquationDiagnosis.ratio(a.exprs[0], a.exprs[1], right.exprs[0], right.exprs[1]).map { Chain(right.sides, [$0 > 0 ? a.relations[0] : a.relations[0].flipped]) }
        }
        fail(new, current)
        return .wrong(found.mistake, correction: right?.latex, follows: current.fault)
    }

    /// `2\sin x > 1 \to \sin x > \frac{1}{2}`
    private mutating func proportional(_ a: Chain, _ b: Chain, _ new: Claim, _ strand: Strand<Claim>) -> Finding? {
        guard a.exprs.count == 2, b.exprs.count == 2, b.relations[0].isInequality, a.relations[0].isInequality, let ratio = EquationDiagnosis.ratio(a.exprs[0], a.exprs[1], b.exprs[0], b.exprs[1]) else { return nil }
        let right = ratio > 0 ? a.relations[0] : a.relations[0].flipped
        if right == b.relations[0] {
            advance(new, strand)
            return .correct(follows: strand.fault)
        }
        let isTurned = right.isStrict == b.relations[0].isStrict
        // a > b, then a < b: with several letters both can be cases, and a \neq b makes \geq strict.
        if new.variables.count > 1, a.exprs == b.exprs || a.exprs == b.exprs.reversed() || !isTurned && !b.exprs.contains(where: { $0.name != nil }) { return nil }
        fail(new, strand)
        return .wrong(isTurned ? Mistake(.inequalityFlip, ratio < 0 ? "Turn the sign around when you multiply or divide by a negative number." : "The inequality sign points the wrong way. Nothing negative was multiplied or divided here.")
            : Mistake(.inequalityStrictness, "The sign was $\(a.relations[0].rawValue)$ before. This step does not change whether both sides may be equal."), correction: Chain(b.sides, [right]).latex, follows: strand.fault)
    }

    /// `[2, \infty]`
    private func closedInfinity(_ claim: Claim) -> Mistake? {
        func isClosed(_ set: SetExpr) -> Bool {
            switch set {
            case .interval(let a, let b, let left, let right): return left && a.isInfinite || right && b.isInfinite
            case .union(let all), .intersection(let all): return all.contains(where: isClosed)
            case .without(let a, let b): return isClosed(a) || isClosed(b)
            default: return false
            }
        }
        switch claim {
        case .member(_, let set, _), .solutionSet(let set): return isClosed(set) ? Mistake(.inequalityStrictness, "Infinity is not a number that can be reached, so \(notation.isOutward ? "the bracket always turns away from it" : "it always gets a round bracket").", weight: 8) : nil
        case .any(let all), .all(let all): return all.lazyCompactMap { closedInfinity($0) }.first
        default: return nil
        }
    }

    // MARK: Whole numbers

    func isNatural(_ x: String) -> Bool { x == "n" || x == "N" || hasKind(.naturals, x) }

    /// `n \geq 7` or `n = 7` for `n > 6.64`
    private mutating func counted(_ new: Claim, _ current: Strand<Claim>, _ x: String) -> Finding? {
        guard current.written.isBound, new.isAnswer || new.isAnswerOfEquation, !(new.listed.map { areZeros($0, current.written, x) } ?? false) else { return nil }
        let isCounter = ["n", "k", "m", "N", "i", "j"].contains(x) || hasKind(.integers, x) || hasKind(.naturals, x)
        if isCounter, let all = new.listed, all.allSatisfy({ $0.rational?.isInteger == true }) { return listed(all, current, x, isSet: new.isSet) }
        let region = region(x), isWhole = { (value: Double) in value == value.rounded() }
        guard current.written.isAnswer else {
            // n^{2} > 50 \to n \geq 8
            // Whoever writes -3 \leq n \leq 3 thinks of negative numbers as well.
            let ends = region.edges(new) ?? [], all = (region.edges(current.written) ?? []) + ends, isNatural = isNatural(x) && ends.allSatisfy { $0 >= 0 }
            guard isNatural || self.isNatural(x) || hasKind(.integers, x), new.isAnswer, let top = all.max(), let bottom = all.min(), !isNatural || top > 1, top < 500, bottom > -500 else { return nil }
            let range = stride(from: isNatural ? 1 : bottom.rounded(.down) - 2, through: top.rounded(.up) + 2, by: 1).map { $0 }
            let right = range.filter { region.holds(current.written, at: $0) }, wrong = range.filter { region.holds(current.written, at: $0) != region.holds(new, at: $0) }
            guard let off = wrong.first else {
                advance(new, current)
                state.bounds.partial.filter { $0.whole == current.written }.forEach { cleared.accept($0.line) }
                return .correct(follows: current.fault)
            }
            // n \geq 7
            guard new.isBound, wrong.count == 1, let first = right.first, let last = right.last, right.count == Int(clamped: last - first) + 1, first == range.first || last == range.last else { return nil }
            fail(new, current)
            return .wrong(Mistake(.inequalityRegion, "$\(x)=\(Difference.text(off))$ \(right.contains(off) ? "fits the line above as well" : "does not fit the line above").", weight: 5), correction: last == range.last ? "\(x)\\geq \(Difference.text(first))" : "\(x)\\leq \(Difference.text(last))", follows: current.fault)
        }
        guard let old = region.edges(current.written), let ends = region.edges(new), let low = old.min(), let high = old.max(), !ends.isEmpty, ends.allSatisfy(isWhole), high - low < 100 else { return nil }
        // n \geq 10^{25}+1 for n > 10^{25}
        if isCounter, max(-low, high) > Double(Int.small), ends.allSatisfy({ abs($0 - low) <= 100 + 1e-9 * abs(low) }) { return .silent }
        guard ends.allSatisfy({ $0 > low - 100 && $0 < high + 100 }), max(-low, high) <= Double(Int.small) else { return nil }
        guard isCounter || !old.allSatisfy(isWhole) && !leavesCase(new, x) else { return nil }
        let range = Array(stride(from: min(low, ends[0]).rounded(.down) - 2, through: max(high, ends[ends.count - 1]).rounded(.up) + 2, by: 1))
        let numbers = range.filter { region.holds(current.written, at: $0) }, others = range.filter { region.holds(new, at: $0) }
        let isUp = region.holds(current.written, at: high + 1000), isDown = region.holds(current.written, at: low - 1000)
        // n = 7 is the first one that fits.
        let isFirst = others.count == 1 && isUp != isDown && others.first == (isUp ? numbers.first : numbers.last)
        if isFirst || others == numbers && !numbers.isEmpty {
            advance(new, current)
            return isCounter ? .correct(follows: current.fault) : .silent
        }
        // n \geq 6 for n > 6.64, while n = 6 further down may just be tried
        guard isCounter, new.isAnswer || current.line == line - 1, isUp != isDown, old.count == 1, ends.count == 1, let first = isUp ? numbers.first : numbers.last, let start = isUp ? others.first : others.last, abs(start - first) == 1 else { return nil }
        // x \geq -2 for x > -3.5
        if region.holds(current.written, at: start) {
            guard !isWhole(old[0]) else { return nil }
            fail(new, current)
            return .wrong(Mistake(.inequalityRegion, "$\(x)=\(Difference.text(first))$ fits the line above as well.", weight: 5))
        }
        guard start == ends[0] else { return nil }
        // n \geq 8.00 for n \geq 8.004: rounded, and not yet the answer
        if let end = new.chain?.exprs.last.flatMap(WrittenNumber.init), end.hasPoint, abs(old[0] - end.value) <= 0.5 * end.unit * (1 + 1e-9) {
            advance(new, current)
            return .correct(follows: current.fault)
        }
        fail(new, current)
        return .wrong(Mistake(.inequalityRegion, "$\(x)=\(Difference.text(ends[0]))$ does not fit the line above. Round \(isUp ? "up" : "down") to the next whole number that does.", weight: 5))
    }

    /// `x \in \{1, 2, 3\}` for `x < 4` and natural numbers, which may start at 0 or 1.
    private mutating func listed(_ all: [Expr], _ current: Strand<Claim>, _ x: String, isSet: Bool) -> Finding? {
        let region = region(x), values = all.map(number).sorted(), isNatural = !hasKind(.integers, x)
        guard let edges = region.edges(current.written), let low = edges.min(), let high = edges.max(), let first = values.first, let last = values.last else { return nil }
        // n = 3, n = -2 for n^{2}-n-6 < 0 are the boundary values.
        if !isSet, values.allSatisfy({ value in edges.contains { abs($0 - value) < 1e-9 } }) { return nil }
        if let i = all.firstIndex(where: { !region.holds(current.written, at: number($0)) }) {
            fail(.any([current.written, .chain(Chain(.variable(x), .equal, all[i]))]), current)
            return .wrong(Mistake(.inequalityRegion, "$\(x)=\(all[i].latex)$ does not fit the line above.", weight: 5), follows: current.fault)
        }
        let isOpen = region.holds(current.written, at: low - 1000)
        let start = isNatural ? (isOpen ? 0 : max(0, low.rounded(.down))) : low.rounded(.down), bottom = min(start, first), top = max(high, last)
        // \{1, 2, 3, \dots\} for x < 10^{20} is not looked through.
        guard !region.holds(current.written, at: high + 1000), top - bottom < 2000, isNatural || !isOpen else { return nil }
        let numbers = stride(from: bottom, through: top, by: 1).filter { region.holds(current.written, at: $0) }
        guard let lost = numbers.first(where: { !values.contains($0) && !(isNatural && $0 == 0) }) else {
            advance(current.written, current)
            return .correct(follows: current.fault)
        }
        return .incomplete(Mistake(.inequalityRegion, "$\(x)=\(Difference.text(lost))$ fits the line above as well."))
    }

    // MARK: The boundary

    /// `x = 2, x = 3` for `x^{2}-5x+6 > 0`: values between which the sign can change.
    private mutating func boundary(_ new: Claim, _ current: Strand<Claim>, _ asked: Strand<Claim>, _ x: String) -> Finding? {
        let region = region(x), isAside = !current.written.isBound
        if !isAside, isSame(current.written, new, x) { return follows(new, current, x) }
        if isAside, [.same, .narrower([])].contains(where: { $0 == fit(current.written, new) }) || { if case .narrower = fit(current.written, new) { return true } else { return false } }() { return nil }
        // x-1 = 0, x+2 = 0 are two values, not a system.
        var values = new
        if case .all(let all) = new, region.spans(new)?.isEmpty == true { values = .any(all) }
        guard let edges = region.edges(state.bounds.squared?.squares.written ?? asked.written), let spans = region.spans(values), spans.allSatisfy(\.isPoint) else { return isAside ? nil : fresh(new, current) }
        let found = spans.compactMap(\.from?.value), isAtEdge = found.allSatisfy { value in edges.contains { abs($0 - value) <= 1e-6 * max(1, abs(value)) } }
        // (x-5)(x+2) = 0 below (x-5)(x-2) > 0 goes on from what should stand there.
        if !isAside, !isAtEdge, let truth = asked.truth, let right = region.edges(truth), right.count == found.count, zip(right.sorted(), found.sorted()).allSatisfy({ abs($0 - $1) <= 1e-6 * max(1, abs($1)) }) {
            aside(values, Strand(written: truth, line: asked.line))
            return new.isAnswerOfEquation && found.count > 1 ? .correct() : .silent
        }
        if !found.isEmpty, isAtEdge {
            // x_{1} = 3, x_{2} = 3 for (x-3)(x-4) > 0
            if isAside, edges.count > 1, others(x).count > 1, Set(others(x)).count == 1 { return .silent }
            // x_{2} = -2 below x_{1} = 4, which is wrong: both are the ends further down.
            if isAside, let fault = faultyZero(current, edges, x), let chain = asked.written.chain, chain.exprs.count == 2 {
                let both = Claim.any(others(x).map { .chain(Chain(.variable(x), .equal, $0)) })
                aside(both, asked)
                state.claim = Strand(written: both, truth: .chain(InequalityDiagnosis.boundary(of: chain)), fault: fault, line: line)
                return .silent
            }
            let count = cleared.count
            settle(values)
            let pending = state.pending
            aside(values, asked)
            // x_{3} is still to come.
            if isAside { state.pending = pending }
            // The set \{-3, 5\} would be the answer to the equation.
            return !new.isSet && new.isAnswerOfEquation && found.count == edges.count && found.count > 1 || cleared.count > count ? .correct() : .silent
        }
        if found.isEmpty {
            // x^{2}+1 = 0 for x^{2}+1 > 0
            guard !isAside, let a = asked.written.chain, let b = new.chain, a.exprs.count == 2, b.exprs.count == 2, Solver.isMultiple(Chain(a.exprs[0], .equal, a.exprs[1]), b) else { return isAside ? nil : fresh(new, current) }
            aside(new, asked)
            return .silent
        }
        if isAside {
            if others(x).count > 1, others(x).last == new.chain?.right?.expr, let result = secondValue(new, current) { return result }
            if let result = otherZero(new, current, asked, x) { return result }
            // x = 0 is tried after x = 5, x = -2.
            guard new.chain?.solvedName == x, let value = new.chain?.right?.expr, !value.hasPlusMinus, hasZeros(current.written, edges, x) else { return nil }
            state.bounds.tried = Strand(written: value, line: line)
            // x = 5, then x = -5: what is wrong shows further down.
            if let last = state.pending.last, last.line == current.line, last.line == line - 1, !last.isExtra { cleared.insert(state.pending.removeLast().line) }
            return .silent
        }
        guard new.isAnswerOfEquation else { return fresh(new, current) }
        // Wrong solutions of the equation; a single value may just be tried.
        var goal = target(values)
        if case .values(let name, let all) = goal, case let open = all.filter({ $0.hasPlusMinus || !InequalityDiagnosis.isExcluded(number($0), asked.written, region) }), !open.isEmpty { goal = .values(name, open) }
        if found.count > 1, let chain = asked.written.chain, chain.exprs.count == 2, let slip = equations.explain(InequalityDiagnosis.boundary(of: chain), goal), slip.mistake.weight >= 3 {
            let equation = Claim.chain(Chain(chain.exprs[0], .equal, chain.exprs[1]))
            aside(values, asked)
            state.claim = Strand(written: values, truth: equation, fault: line, line: line)
            return .wrong(slip.mistake, correction: solutions(equation, x))
        }
        // x = 5, x = -5 for x^{2}-3x-10 \geq 0: one is right, so these are meant as the zeros.
        if found.count == 2, edges.count == 2, !new.isSet, let chain = asked.written.chain, chain.exprs.count == 2, case .any(let all) = values, all.count == 2, let wrong = all.first(where: { claim in !edges.contains { abs($0 - number(claim.chain?.right?.expr ?? .zero)) <= 1e-6 * max(1, abs($0)) } })?.chain?.right?.expr, found.contains(where: { value in edges.contains { abs($0 - value) <= 1e-6 * max(1, abs(value)) } }) {
            aside(values, asked)
            return wrongZeros(values, wrong, chain, nil, x) ?? .silent
        }
        return .silent
    }

    /// `x_{2} = -5` below `x_{1} = 5` for `x^{2}-3x-10 \geq 0`
    private mutating func otherZero(_ new: Claim, _ current: Strand<Claim>, _ asked: Strand<Claim>, _ x: String) -> Finding? {
        guard let old = current.written.chain, old.solvedName == x, let first = old.right?.expr, new.chain?.solvedName == x, let value = new.chain?.right?.expr, !value.hasPlusMinus, current.fault == nil, others(x).last == value,
              let known = first.hasPlusMinus ? others(x).dropLast().last : first, let chain = asked.written.chain, chain.exprs.count == 2, region(x).edges(asked.written)?.count == 2 else { return nil }
        let both = Claim.any([.chain(Chain(.variable(x), .equal, known)), new])
        let slip = first.hasPlusMinus ? equations.explain(old, target(both)).flatMap { $0.mistake.weight >= 3 ? $0.mistake : nil } : nil
        return wrongZeros(both, value, chain, slip, x)
    }

    /// Whether the zeros stand on the page already, or the first of them.
    private func hasZeros(_ old: Claim, _ edges: [Double], _ x: String) -> Bool {
        if old.chain?.solvedName == x, old.chain?.right?.expr.hasPlusMinus == false { return true }
        return ([old] + state.trail.claims.map(\.written)).contains { claim in
            guard claim.isSet || claim.isAnswerOfEquation, !claim.exprs.contains(where: \.hasPlusMinus) else { return false }
            let values = claim.isSet ? region(x).spans(claim)?.compactMap(\.from?.value) ?? [] : claim.chains.compactMap { $0.right.map { number($0.expr) } }
            return values.count > 1 && edges.allSatisfy { edge in values.contains { abs($0 - edge) <= 1e-6 * max(1, abs(edge)) } }
        }
    }

    /// The line `x_{1} = 4` above `x_{2} = -2`, if it is no zero and was marked
    private func faultyZero(_ current: Strand<Claim>, _ edges: [Double], _ x: String) -> Int? {
        guard edges.count == 2, others(x).count == 2, let first = others(x).first, !edges.contains(where: { abs($0 - number(first)) <= 1e-6 * max(1, abs($0)) }) else { return nil }
        let isMarked = state.trail.claims.contains { $0.line < current.line && $0.written.chain?.isEquation == true && !isSolved($0.written) }
        return current.fault ?? (isMarked ? current.line : nil)
    }

    /// `n \in \{-2, 5\}` for `n^{2}-3n-10 > 0`
    private func areZeros(_ values: [Expr], _ old: Claim, _ x: String) -> Bool {
        guard !old.isAnswer, let edges = region(x).edges(old)?.sorted(), edges.count > 1 else { return false }
        func areSame(_ a: Double, _ b: Double) -> Bool { abs(a - b) <= 1e-6 * max(1, abs(b)) }
        return values.count == edges.count && zip(values.map { number($0) }.sorted(), edges).allSatisfy(areSame)
    }

    /// The values of `x_{1}`, `x_{2}` so far
    private func others(_ x: String) -> [Expr] { state.trail.values.sorted { $0.key < $1.key }.filter { $0.key.hasPrefix(x + "_") && $0.value.variables.isEmpty && !$0.value.hasPlusMinus }.map(\.value) }

    /// `x = 5, x = -5`, of which only the first is a zero
    private mutating func wrongZeros(_ values: Claim, _ wrong: Expr, _ chain: Chain, _ slip: Mistake?, _ x: String) -> Finding? {
        let boundary = InequalityDiagnosis.boundary(of: chain), sides = chain.exprs.map { region(x).value($0, at: number(wrong)) }
        guard sides.allSatisfy(\.isFinite), Difference.text(sides[0]) != Difference.text(sides[1]) else { return nil }
        let slip = slip ?? equations.explain(boundary, target(values)).flatMap { $0.mistake.weight >= 3 ? $0.mistake : nil }
        let check = "Put $\(x)=\(wrong.latex)$ into \(EquationDiagnosis.equation(chain.exprs[0], chain.exprs[1])) to check: the left side is $\(Difference.text(sides[0]))$ and the right side $\(Difference.text(sides[1]))$."
        state.claim = Strand(written: values, truth: .chain(boundary), fault: line, line: line)
        return .wrong(slip ?? Mistake(.differentSolution, check, weight: 5), correction: solutions(.chain(boundary), x))
    }

    /// Works on an equation while the inequality waits.
    private mutating func aside(_ new: Claim, _ asked: Strand<Claim>) {
        if state.bounds.question == nil { (state.bounds.question, state.bounds.origin) = (asked, state.origin) }
        // It is the question and no limit for x: the zeros need not fit it.
        state.limits.removeAll { $0 == asked.written || $0 == state.bounds.origin }
        state.claim = Strand(written: new, line: line)
        state.origin = new
        state.pending = []
    }

    // MARK: All or nothing

    private mutating func nothing(_ new: Claim, _ current: Strand<Claim>, _ asked: Strand<Claim>, _ x: String) -> Finding? {
        if current.written == .noSolution { return .correct(follows: current.fault) }
        // The equation for the boundary has no solution. That says nothing about the inequality yet.
        if !current.written.isBound, asked.written.isBound { return region(x).spans(current.written)?.isEmpty == true ? .correct() : nil }
        let region = region(x), known = state.bounds.restrictions.filter { $0.variables.contains(x) }
        if state.bounds.question != nil, state.bounds.question != current || !known.isEmpty, region.spans(.all([current.written] + known))?.isEmpty == true {
            state.claim = state.bounds.question
            return .correct(follows: current.fault)
        }
        if !asked.written.isBound, let origin = state.bounds.origin ?? state.origin, region.spans(origin)?.isEmpty == true {
            // Everything that came in on the way is thrown out.
            for item in state.pending where item.x == x && item.isExtra { cleared.insert(item.line) }
            state.pending.removeAll { $0.x == x && $0.isExtra }
            return accepted(new, Strand(written: origin, line: line))
        }
        // The whole question has no solution, whatever the last case has left.
        if let question = state.bounds.question, region.spans(question.written)?.isEmpty == true { return accepted(new, question) }
        if isDomain(.noSolution, x) { return .correct() }
        // 2x = 3 with x \in \mathbb{Z}
        if hasNoneOfThisKind(asked.written, x) { return accepted(new, asked) }
        // The discriminant was negative, although it should not have been.
        if let known = state.trail.helpers["D"], let fault = known.fault, number(known.written) < 0 { return accepted(new, Strand(written: asked.written, fault: fault, line: line)) }
        guard let spans = region.spans(asked.written) else { return nil }
        if spans.isEmpty, asked.written.isBound { return accepted(new, asked) }
        guard let first = spans.first, first.isEverything || asked.written.isBound else { return nil }
        fail(new, asked)
        let name = Expr.variable(x).inline, value = InequalityDiagnosis.sample(first)
        return .wrong(Mistake(.noSolution, first.isEverything ? "The line above is true for every \(name)." : "There are solutions: \(first.isPoint ? "try" : "for example") $\(x)=\(Difference.text(value))$.", weight: 5), correction: answer(asked.written, like: new, x))
    }

    private mutating func everything(_ new: Claim, _ asked: Strand<Claim>, _ x: String, isAnswer: Bool) -> Finding? {
        let region = region(x)
        guard let spans = region.spans(asked.written) else { return new == .allReals ? nil : .silent }
        if spans.first?.isEverything == true { return accepted(new, asked) }
        // x \in \mathbb{R} may only say what kind of number x is, L = \mathbb{R} is an answer.
        if !isAnswer {
            let isGap = asked.written.isBound && region.compare(asked.written, .allReals)?.extra.allSatisfy { $0.root != nil } == true
            guard isGap || spans.isEmpty && (asked.written.isBound || isContradiction(asked.written)) else { return .silent }
        } else if new == .allReals, !asked.written.isBound, !spans.isEmpty { return nil }
        guard let out = region.compare(asked.written, .allReals)?.extra.first else { return nil }
        fail(new, asked)
        let at = "$\(x)=\({ if case .point(let root) = out { return tidy(root.expr).latex } else { return Difference.text(InequalityDiagnosis.sample(out)) } }())$"
        if isContradiction(asked.written) { return .wrong(Mistake(.noSolution, "The line above is never true, so no value of \(Expr.variable(x).inline) is a solution.", weight: 5), correction: "\\text{no solution}") }
        return .wrong(naming(asked, in: Mistake(.noSolution, spans.isEmpty ? "No value of \(Expr.variable(x).inline) fits the line above. Try \(at)." : "Not every value fits the line above: try \(at).", weight: 5)), correction: spans.isEmpty ? "\\text{no solution}" : answer(asked.written, like: new, x))
    }

    private mutating func accepted(_ new: Claim, _ asked: Strand<Claim>) -> Finding {
        advance(new, asked)
        return .correct(follows: asked.fault)
    }

    private func isContradiction(_ claim: Claim) -> Bool {
        guard let chain = claim.chain, chain.exprs.count == 2, let f = algebra.form(chain.exprs[0] - chain.exprs[1]) else { return false }
        return f.constant != nil && !f.isZero
    }

    /// `6 < 5` for `2x+6 < 2x+5`
    private func remainder(_ claim: Claim) -> Chain? {
        guard let chain = claim.chain, chain.exprs.count == 2, isContradiction(claim), let a = algebra.form(chain.exprs[0]), let b = algebra.form(chain.exprs[1]), a.isPolynomial, b.isPolynomial, let c = a.top.terms[.one], let d = b.top.terms[.one] else { return nil }
        return Chain(algebra.number(c), chain.relations[0], algebra.number(d))
    }

    /// `3 < 5`: what is left of an inequality, or a value that was tried.
    private mutating func statement(_ new: Claim, _ asked: Strand<Claim>, _ step: Step, _ x: String) -> Finding? {
        let region = region(x)
        guard new.chain?.exprs.count == new.chain?.sides.count, let spans = region.spans(asked.written) else { return nil }
        let isTrue = region.holds(new, at: 1), isAlways = spans.first?.isEverything == true
        // -4x-8 < -4x-9 \to -8 < -11
        if let left = remainder(asked.written), let line = new.chain, line.relations == left.relations, zip(left.exprs, line.exprs).filter({ $0 == $1 }).count == 1, line.exprs.allSatisfy({ $0.rational != nil }) {
            return .wrong(Mistake(.arithmetic, "The terms with \(Expr.variable(x).inline) cancel, and $\(left.latex)$ is left.", weight: 3), correction: left.latex, follows: asked.fault)
        }
        if isTrue, !isAlways, let result = tried(new, asked.written, step, x) { return result }
        if isTrue ? !spans.isEmpty : spans.isEmpty { return .correct(note: isTrue ? nil : "This can never be true, so there is no solution.", follows: asked.fault) }
        guard isAlways || spans.isEmpty, let left = remainder(asked.written) else { return .silent }
        return .wrong(Mistake(.arithmetic, "The terms with \(Expr.variable(x).inline) cancel, and $\(left.latex)$ is left.", weight: 3), correction: left.latex, follows: asked.fault)
    }

    // MARK: Writing solutions

    /// The solution in the notation that the student chose.
    func answer(_ claim: Claim, like new: Claim, _ x: String) -> String? {
        guard new.isSet, case let spans? = region(x).spans(claim), !spans.isEmpty, spans.count <= 4 || spans.count < 9 && spans.allSatisfy(\.isPoint) else { return solutions(claim, x, like: new) }
        if case .member(_, .builder, _) = new { return solutions(claim, x, like: new).map { "\\{\(x)\\mid \($0)\\}" } }
        func written(_ root: Root?, _ sign: String) -> String { root.map { shown($0, like: new).text } ?? sign + "\\infty" }
        let isAlmostAll = spans[0].from == nil && spans[spans.count - 1].to == nil && zip(spans, spans.dropFirst()).allSatisfy { $0.to == $1.from }
        if isAlmostAll { return "\(x)\\in\\mathbb{R}" + (spans.count > 1 ? "\\setminus\\{" + spans.dropLast().map { written($0.to, "") }.joined(separator: ",") + "\\}" : "") }
        // (-\infty, 0)\cup\{1, 2\}
        let points = spans.filter(\.isPoint).map { written($0.from, "") }, first = spans.first(where: \.isPoint)
        return "\(x)\\in" + spans.filter { !$0.isPoint || $0 == first }.map { span in
            span.isPoint ? "\\{" + points.joined(separator: notation.separator) + "\\}" : notation.written(written(span.from, "-"), written(span.to, ""), isLeftClosed: span.isLeftClosed, isRightClosed: span.isRightClosed)
        }.joined(separator: "\\cup")
    }

    /// A bound as the student wrote it, if it is right: `\\log_{3}20` and not `2\\log_{3}2+\\log_{3}5`. Not exact if it was found by trying numbers.
    func shown(_ root: Root, like claim: Claim? = nil) -> (text: String, isExact: Bool) {
        let written = claim?.exprs.lazy.map { $0.withSign(1) }.first { $0.hasDecimals && WrittenNumber($0) != nil }
        // \frac{\ln 0.05}{\ln 0.7} was right, only the sign was not.
        if let own = claim?.exprs.first(where: { $0.variables.isEmpty && !$0.hasPlusMinus && $0.fractionValue == nil && abs(number($0) - root.value) <= 1e-9 * max(1, abs(root.value)) }) { return (own.latex, true) }
        let hasFunction = root.expr.contains { if case .function = $0 { return true } else { return false } }
        // -0.2\sqrt{305} next to 3.49
        if root.expr.hasDecimals, !hasFunction || written != nil, algebra.form(root.expr)?.constant == nil, let short = short(root.value, like: written ?? root.expr) { return (short.latex, false) }
        if root.expr.hasDecimals {
            let isExact = abs((root.expr.rational?.double ?? root.value) - root.value) <= 1e-9
            if !isExact, let written, let short = short(root.value, like: written) { return (short.latex, false) }
            if isExact, !hasFunction, let shown = algebra.shown(root.expr) { return (shown.expr.latex, shown.isExact) }
            return (root.expr.latex, isExact)
        }
        let plain = algebra.neat(root.expr).withRootsOutsideLogarithms
        // 12\sin 40^{\circ}\sqrt{6}-12\sin 40^{\circ}\sqrt{2} for \frac{12\sin 40^{\circ}}{\sin 75^{\circ}}
        if plain.hasAngleFunction, plain.terms.count > 1, let short = short(root.value, like: written ?? plain) { return (short.latex, false) }
        // \frac{1000000\ln 3}{121} from e^{-0.000121t} = 0.3 says little.
        if hasFunction, plain.contains(where: { $0.rational.map { $0.magnitude >= 100_000 } ?? false }) { return (written.flatMap { short(root.value, like: $0)?.latex } ?? Difference.text(root.value), false) }
        guard plain.rational == nil, let claim else { return algebra.shown(root.expr).map { ($0.expr.withRootsOutsideLogarithms.latex, $0.isExact) } ?? (plain.latex, true) }
        // \sqrt{2} next to 1.41
        if let written, let short = short(root.value, like: written) { return (short.latex, false) }
        if claim.exprs.contains(where: \.hasDecimals), hasFunction || plain.contains(where: { $0.rational.map { $0.top.magnitude >= 100 || $0.bottom >= 100 } ?? false }) { return (Difference.text(root.value), false) }
        // \frac{\sqrt{314\pi}}{2\pi} next to r \approx 5
        if plain.size(limit: 20) > 6, claim.chains.contains(where: { $0.relations.contains(.approximately) }) { return (Difference.text(root.value), false) }
        return (algebra.underOneLogarithm(plain).latex, true)
    }

    /// A value with as many places as a decimal of the student, or with as many digits as a number in a calculation.
    private func short(_ value: Double, like written: Expr) -> Expr? {
        if let near = Rounding.rounded(abs(value), like: written.unsigned.1), !near.isZero { return value < 0 ? near.negated : near }
        return Style.rounded(value, digits: max(3, written.significantDigits), isStandardForm: false)
    }

    /// `\frac{\ln 100}{\ln 5}` or `\log_{5}100` for `5^{x} = 100`, not `2+2\log_{5}2`.
    private func isolatedLogarithm(_ claim: Claim, _ x: String, _ root: Root, like new: Claim?) -> Expr? {
        guard root.expr.hasLogarithm, !root.expr.hasDecimals, new?.hasDecimals != true, let chain = claim.chain, chain.isEquation, let right = Isolation(chain.exprs[0], chain.exprs[1], for: x, algebra)?.rights.last, right.hasLogarithm, !right.hasPlusMinus, abs(number(right) - root.value) <= 1e-9 * max(1, abs(root.value)) else { return nil }
        let isQuotient = new?.exprs.contains { e in e.contains { if case .quotient(_, let q) = $0 { return q.hasLogarithm } else { return false } } } == true
        guard isQuotient || algebra.neat(root.expr).terms.count > right.terms.count else { return nil }
        return !isQuotient ? right : right.map { node in if case .log(let base, let v) = node { return .quotient(.function(.ln, v), .function(.ln, base)) } else { return node } }
    }

    /// All solutions, written out.
    func solutions(_ claim: Claim, _ x: String, like new: Claim? = nil) -> String? {
        guard !claim.exprs.contains(where: \.isComplex), let spans = region(x).spans(claim)?.filter({ !$0.isPoint || !isBeyondPole($0.from!.value, x) }) else { return nil }
        if spans.isEmpty { return complexPair(claim, x) ?? "\\text{no solution}" }
        func written(_ root: Root) -> String { shown(root, like: new).text }
        // a = \frac{5\sin 40^{\circ}}{\sin 60^{\circ}} and not \frac{10\sin 40^{\circ}\sqrt{3}}{3}
        if spans.count == 1, spans[0].isPoint, let root = spans[0].from, root.expr.hasAngleFunction, new?.hasDecimals != true, let chain = claim.chain, chain.isEquation, let right = Isolation(chain.exprs[0], chain.exprs[1], for: x, algebra)?.rights.last?.asOneFraction, right.hasAngleFunction, !right.hasPlusMinus, abs(number(right) - root.value) <= 1e-9 * abs(root.value) {
            return "\(x)=\(right.latex)"
        }
        if spans.count == 1, spans[0].isPoint, let root = spans[0].from, let right = isolatedLogarithm(claim, x, root, like: new) { return "\(x)=\(right.latex)" }
        if spans.allSatisfy(\.isPoint) {
            return spans.count > 4 ? nil : spans.map { span in
                let value = shown(span.from!, like: new)
                return Printer.join(x + (value.isExact ? "=" : Relation.approximately.rawValue + " "), value.text)
            }.joined(separator: "\\text{ or }")
        }
        // All numbers but some
        if spans[0].from == nil, spans[spans.count - 1].to == nil, zip(spans, spans.dropFirst()).allSatisfy({ $0.to == $1.from }) {
            return spans.count == 1 ? "\(x)\\in\\mathbb{R}" : spans.count > 5 ? nil : spans.dropLast().map { "\(x)\\neq \(written($0.to!))" }.joined(separator: ",\\ ")
        }
        guard spans.count <= 3 else { return nil }
        return spans.map { span in
            let left = span.isLeftClosed ? "\\geq " : ">", right = span.isRightClosed ? "\\leq " : "<"
            if let low = span.from, let high = span.to { return span.isPoint ? "\(x)=\(written(low))" : written(low) + (span.isLeftClosed ? "\\leq " : "<") + x + right + written(high) }
            return span.from.map { x + left + written($0) } ?? x + right + written(span.to!)
        }.joined(separator: "\\text{ or }")
    }
}

extension Claim {
    /// `x = 2`, `x = \pm 2`, `x = 1, x = 3`
    var isAnswerOfEquation: Bool {
        switch self {
        case .chain(let chain): return chain.solvedName != nil && chain.right?.expr.variables.isEmpty == true
        case .any(let all), .all(let all): return all.allSatisfy(\.isAnswerOfEquation)
        case .member(_, .finite, false), .solutionSet(.finite): return true
        default: return false
        }
    }
}
