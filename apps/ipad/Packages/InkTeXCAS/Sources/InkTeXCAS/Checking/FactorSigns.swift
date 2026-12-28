import Foundation

/// The factors of `(x-1)(x+3) > 0` whose signs were looked at for one case.
struct FactorSigns: Equatable {
    struct Part: Equatable {
        var claim: Claim
        var factor: Int
        /// `x > 1` for `x-1 > 0`, once it is on the page
        var solution: Claim?
    }

    var parts: [Part] = []
    /// The case is done: its conditions were put together.
    var isClosed: Bool { result != nil }
    /// What was written for all its conditions together
    var result: Strand<Claim>?
    /// Where the last condition stands
    var line = 0
    /// `x-9 \geq 0`, which is about no factor, and its line
    var aside: Strand<Claim>?
    /// The solutions of the cases that are done, and the line of a wrong one
    var solutions: [Claim] = [], fault: Int?

    var whole: Claim { parts.count == 1 ? parts[0].claim : .all(parts.map(\.claim)) }
}

/// The signs of single factors: `x-1 > 0` and `x+3 > 0` for `(x-1)(x+3) > 0`, on one line or one below the other.
extension Judge {
    /// Whether a line gives the sign of every factor so that the whole has the right one: `x-1 > 0` and `x+3 < 0` for `(x-1)(x+3) < 0`.
    func isCaseOfSigns(_ new: Claim, _ old: Claim, _ x: String) -> Bool {
        guard case .all(let all) = new, let whole = old.chain, whole.exprs.count == 2, whole.exprs[1].isZero, whole.relations[0].isInequality else { return false }
        func isBelow(_ chain: Chain) -> Bool { chain.relations[0] == .less || chain.relations[0] == .lessOrEqual }
        let factors = factorParts(whole.exprs[0].unsigned.1)
        var open = factors.filter { $0.depends(on: x) }, sign = whole.exprs[0].unsigned.0 ? -1.0 : 1
        for e in factors where !e.depends(on: x) { sign *= number(e) }
        guard open.count > 1, open.count == all.count else { return false }
        for part in all {
            guard let chain = part.chain, chain.exprs.count == 2, chain.relations[0].isInequality, let i = index(of: chain, in: open), let ratio = EquationDiagnosis.ratio(open[i], .zero, chain.exprs[0], chain.exprs[1]) else { return false }
            sign *= ratio * (isBelow(chain) ? -1 : 1)
            open.remove(at: i)
        }
        return isBelow(whole) == (sign < 0)
    }

    /// The factors of a product, or of numerator and denominator
    private func factorParts(_ e: Expr) -> [Expr] {
        if case .quotient(let top, let bottom) = e { return top.factors + bottom.factors }
        return e.factors
    }

    private func index(of chain: Chain, in factors: [Expr]) -> Int? {
        factors.firstIndex { EquationDiagnosis.ratio($0, .zero, chain.exprs[0], chain.exprs[1]) != nil }
    }

    /// The factors with the unknown, if a product or a fraction is compared with 0.
    private func openFactors(_ claim: Claim, _ x: String) -> [Expr]? {
        guard let chain = claim.chain, chain.exprs.count == 2, chain.relations[0].isInequality, chain.exprs[1].isZero else { return nil }
        let open = factorParts(chain.exprs[0].unsigned.1).filter { $0.depends(on: x) }
        return open.count > 1 ? open : nil
    }

    /// Lines that split `(x-1)(x+3) > 0` up into the signs of its factors, and the lines that put them together again.
    mutating func factorSigns(_ new: Claim, _ current: Strand<Claim>, _ asked: Strand<Claim>, _ step: Step, _ x: String) -> Finding? {
        guard new.isBound || new == .noSolution, let whole = [current, asked].first(where: { openFactors($0.written, x) != nil }), let open = openFactors(whole.written, x) else { return divided(new, current, step, x) }
        // -5 \leq x < 8 may be the solution of the first case and of everything.
        let group = state.bounds.signs, isDone = !group.parts.isEmpty && !new.isSet && isSame(group.whole, new, x)
        // x > 1, x < -5 below x-1 > 0, x+5 < 0, which should be x+3 < 0
        if let fault = current.fault, group.line == current.line, isSame(current.written, new, x) {
            state.bounds.signs.parts = []
            advance(new, current)
            return .correct(follows: fault)
        }
        // x \geq 3 for x \geq 3, which was wrong, and x \geq -2
        if let fault = group.fault, !group.isClosed, group.parts.count == open.count, case let solutions = group.parts.compactMap(\.solution), solutions.count == open.count, isSame(.all(solutions), new, x) {
            state.bounds.signs.solutions.append(new)
            _ = closed(whole, new)
            return .correct(follows: fault)
        }
        // x < 1 or x > 1 for x > 1, which was wrong, and x < 1
        if let fault = group.fault, isSame(.any(group.solutions), new, x) { return .correct(follows: fault) }
        guard isDone || !isSame(whole.written, new, x) || isCaseOfSigns(new, whole.written, x) else { return nil }
        return looks(new, whole, open, step, x) ?? misses(new, whole, open, x) ?? puts(new, whole, open, step, x)
    }

    /// `x-1 > 0`, or a list with a condition for every factor
    private mutating func looks(_ new: Claim, _ whole: Strand<Claim>, _ open: [Expr], _ step: Step, _ x: String) -> Finding? {
        let all: [Claim] = { if case .all(let all) = new { return all } else { return [new] } }()
        var parts: [FactorSigns.Part] = []
        for claim in all {
            guard let chain = claim.chain, chain.exprs.count == 2, chain.relations[0].isInequality, chain.exprs.contains(where: \.isZero), let i = index(of: chain, in: open), !parts.contains(where: { $0.factor == i }) else { return nil }
            parts.append(.init(claim: claim, factor: i))
        }
        var group = state.bounds.signs
        if all.count > 1 {
            guard isCaseOfSigns(new, whole.written, x) else { return nil }
        } else {
            guard !step.isDerived else { return nil }
            // For x(x-4) > 0 the line x-4 > 0 comes from dividing, and x < 0 is a part of the solution.
            let i = parts[0].factor
            guard !group.parts.isEmpty || open.indices.allSatisfy({ $0 == i || open[$0].terms.count > 1 }) && (!new.isAnswer || region(x).compare(whole.written, new)?.extra.isEmpty == false) else { return nil }
        }
        if group.isClosed || step.isNamedCase || all.count > 1 || group.parts.contains(where: { $0.factor == parts[0].factor }) { group = FactorSigns(solutions: group.solutions, fault: group.fault) }
        group.parts += parts
        group.line = line
        if state.bounds.question == nil { (state.bounds.question, state.bounds.origin) = (whole, state.origin) }
        self.open(group.whole, x)
        state.bounds.condition = nil
        for i in group.parts.indices where group.parts[i].claim.isAnswer { group.parts[i].solution = group.parts[i].claim }
        state.bounds.signs = group
        return isCaseOfSigns(group.whole, whole.written, x) ? .correct(follows: whole.fault) : .silent
    }

    /// `x-1 > 0, x+5 < 0` for `(x-1)(x+3) < 0`: a slip in one of the factors. The question stays the same.
    private mutating func misses(_ new: Claim, _ whole: Strand<Claim>, _ open: [Expr], _ x: String) -> Finding? {
        guard case .all(var all) = new, all.count == open.count, !all.contains(where: \.isAnswer) else { return nil }
        let found = all.map { claim in claim.chain.flatMap { $0.exprs.count == 2 && $0.relations[0].isInequality ? index(of: $0, in: open) : nil } }
        guard Set(found.compactMap { $0 }).count == all.count - 1, let i = found.firstIndex(of: nil), let chain = all[i].chain, chain.exprs.count == 2, chain.relations[0].isInequality, chain.exprs[1].isZero,
              let place = open.indices.first(where: { !found.contains($0) }), case let factor = open[place],
              let was = solver.polynomial(Chain(factor, .equal, Expr.zero), x), let now = solver.polynomial(Chain(chain.exprs[0], .equal, Expr.zero), x), was.count == now.count, zip(was, now).filter({ $0 != $1 }).count == 1 else { return nil }
        let right = [chain.relations[0], chain.relations[0].flipped].map { Chain(factor, $0, Expr.zero) }.first { part in
            all[i] = .chain(part)
            return isCaseOfSigns(.all(all), whole.written, x)
        }
        guard let right else { return nil }
        if state.bounds.question == nil { (state.bounds.question, state.bounds.origin) = (whole, state.origin) }
        (state.bounds.restrictions, state.bounds.part, state.bounds.condition) = ([], nil, nil)
        // The next line may go on with the right factor.
        let parts = zip(all, found).map { FactorSigns.Part(claim: $0, factor: $1 ?? place) }, before = state.bounds.signs, isAgain = before.fault != nil && before.solutions.contains { $0.exprs.contains(chain.exprs[0]) }
        state.bounds.signs = FactorSigns(parts: parts, line: line, solutions: before.solutions + [new], fault: before.fault ?? line)
        fail(new, Strand(written: .all(all), line: line))
        if isAgain { return .correct(follows: before.fault) }
        return .wrong(Mistake(.coefficient, "The other factor above is \(factor.inline), not \(chain.exprs[0].inline).", weight: 7), correction: right.latex)
    }

    /// `x > 1` for `x-1 > 0`, and what holds for all signs of the case
    private mutating func puts(_ new: Claim, _ whole: Strand<Claim>, _ open: [Expr], _ step: Step, _ x: String) -> Finding? {
        let group = state.bounds.signs, region = region(x), isFull = group.parts.count == open.count
        guard !group.parts.isEmpty else { return nil }
        if new == .noSolution {
            guard isFull, region.spans(group.whole)?.isEmpty == true else { return nil }
            return closed(whole)
        }
        // x \geq 8, x \leq -4 reads like two solutions.
        let isList = step.latex.contains(",") && !Words.or.contains(where: step.latex.contains)
        let all: [Claim] = { if case .all(let all) = new { return all } else if isList, case .any(let all) = new { return all } else { return [new] } }()
        let left = group.parts.indices.filter { all.count > 1 || group.parts[$0].solution == nil }
        // x < \frac{5}{3} or x \leq 7 is not meant as x \leq 7.
        if !isList, case .any(let parts) = new, region.spans(new)?.count != parts.count { return leaves() }
        var found: [Int: Claim] = [:], other: [Claim] = []
        for claim in all {
            if !new.isSet, let i = left.first(where: { found[$0] == nil && isSame(group.parts[$0].claim, claim, x) }) { found[i] = claim } else { other.append(claim) }
        }
        // x-9 \geq 0 \Rightarrow x \geq 8 is wrong by itself.
        if new.isAnswer, let aside = group.aside, aside.line >= line - 1, !isSame(aside.written, new, x), let result = slip(new, [aside.written], step, x) { return result }
        if other.isEmpty {
            for (i, claim) in found where claim.isAnswer { state.bounds.signs.parts[i].solution = claim }
            // x > 1 for x-1 > 0 also is what holds for x-1 > 0, x+3 > 0.
            let isWhole = isFull && new.isAnswer && region.spans(new)?.isEmpty == false && isSame(group.whole, new, x) && isCaseOfSigns(group.whole, whole.written, x)
            // x \geq 1 for x-1 \geq 0, x+3 \geq 0, though x-1 is a denominator
            if isWhole, state.bounds.exclusions.isEmpty, region.compare(whole.written, new)?.extra.isEmpty == false { return leaves() }
            return isWhole ? closed(whole, new) : .correct(follows: whole.fault)
        }
        if new.isSet { return solves(new, whole, isFull, step, x) }
        // x \geq 5, x \leq -8 for 5-x \geq 0, x+8 \leq 0
        if other.count == 1, all.count == left.count, all.count > 1, !group.isClosed, group.parts.contains(where: { $0.solution == nil }), let i = left.first(where: { found[$0] == nil }) { return slip(other[0], [group.parts[i].claim], step, x) ?? .silent }
        if region.spans(new)?.isEmpty == false, isSame(group.whole, new, x) { return isCaseOfSigns(group.whole, whole.written, x) ? closed(whole, new) : isFull ? leaves() : .silent }
        return alone(new, whole, open, step, x) ?? leaves()
    }

    private mutating func closed(_ whole: Strand<Claim>, _ new: Claim? = nil) -> Finding {
        state.bounds.signs.result = Strand(written: new ?? .noSolution, line: line)
        if let new { state.bounds.signs.solutions.append(new) }
        (state.bounds.restrictions, state.bounds.part) = ([], nil)
        return .correct(follows: whole.fault)
    }

    /// What comes now is about the whole question again.
    private mutating func leaves() -> Finding? {
        (state.bounds.restrictions, state.bounds.part, state.bounds.previous) = ([], nil, nil)
        return nil
    }

    /// `L = (1, \infty)`: only one factor was looked at, or only one case.
    private mutating func solves(_ new: Claim, _ whole: Strand<Claim>, _ isFull: Bool, _ step: Step, _ x: String) -> Finding? {
        if step.latex.contains("_") { return nil }
        if isFull, isSame(state.bounds.signs.whole, new, x), isCaseOfSigns(state.bounds.signs.whole, whole.written, x) { return .silent }
        _ = leaves()
        return isFull || !step.latex.contains("=") ? nil : explained(new, [whole], whole, step, x)
    }

    /// One condition: `x > -1` for `x-1 > 0`, or `x > -3` without `x+3 > 0`
    private mutating func alone(_ new: Claim, _ whole: Strand<Claim>, _ open: [Expr], _ step: Step, _ x: String) -> Finding? {
        guard let chain = new.chain, chain.exprs.count == 2, chain.relations[0].isInequality, let gap = region(x).compare(whole.written, new) else { return nil }
        let group = state.bounds.signs, region = region(x), left = group.parts.indices.filter { group.parts[$0].solution == nil }, isPart = gap.extra.isEmpty && !gap.shared.isEmpty
        let isNext = left.last == group.parts.count - 1 && state.bounds.signs.line >= line - 1, ends = region.edges(new) ?? []
        guard new.isAnswer else {
            // 2x > 1 below 2x+1 > 0. Other lines of this kind are left aside.
            if isNext, !chain.exprs.contains(where: \.isZero) { return slip(new, [group.parts[left.last!].claim], step, x) ?? .silent }
            state.bounds.signs.aside = Strand(written: new, line: line)
            return .silent
        }
        // x > -1 below x+1 < 0. As a part of the solution x < -1 may stand below x > 1, which is the solution of the case.
        let isOpen = isNext || state.bounds.signs.line == line - 1 || left.count == 1 && !group.parts.contains { $0.solution.map { isSame($0, group.whole, x) } == true }
        if let i = left.first(where: { (!isPart || isOpen && ($0 == left.first || $0 == left.last)) && region.edges(group.parts[$0].claim) == ends }) { return slip(new, [group.parts[i].claim], step, x) ?? .silent }
        // x < -3 may as well be the solution of the other case.
        if isPart {
            let solutions = state.bounds.signs.solutions + [new]
            guard solutions.count > 1, !isSame(.any(group.solutions), whole.written, x), let spans = region.spans(whole.written), region.spans(new)?.allSatisfy(spans.contains) == true else { return nil }
            state.bounds.signs.solutions = solutions
            return isSame(.any(solutions), whole.written, x) ? .correct(follows: whole.fault) : .silent
        }
        if !group.isClosed, let i = index(of: chain, in: open), !group.parts.contains(where: { $0.factor == i }) {
            state.bounds.signs.parts.append(.init(claim: new, factor: i, solution: new))
            self.open(state.bounds.signs.whole, x)
            state.bounds.condition = nil
            return .silent
        }
        if !left.isEmpty { return slip(new, left.map { group.parts[$0].claim }, step, x) ?? .silent }
        // x < 4 below x < 1, x < 4
        if let result = group.result, result.line == line - 1, case .all(let all) = result.written, all.contains(where: { isSame($0, new, x) }), let wrong = slip(new, [.all(all)], step, x) {
            state.bounds.signs.result = Strand(written: new, fault: line, line: line)
            state.bounds.signs.solutions.append(new)
            state.bounds.signs.fault = line
            return wrong
        }
        guard !group.isClosed, group.fault == nil, isCaseOfSigns(group.whole, whole.written, x) else { return nil }
        return slip(new, [.all(group.parts.compactMap(\.solution))], step, x)
    }

    private mutating func slip(_ new: Claim, _ old: [Claim], _ step: Step, _ x: String) -> Finding? {
        let strands = old.map { Strand(written: $0, line: line) }, before = state
        (state.bounds.previous, state.bounds.restrictions) = (nil, [])
        let result = explained(new, strands, strands[0], step, x)
        state = before
        guard case .wrong = result else { return nil }
        if new.isAnswer, let i = state.bounds.signs.parts.firstIndex(where: { $0.solution == nil && old.contains($0.claim) }) { (state.bounds.signs.parts[i].solution, state.bounds.signs.fault) = (new, line) }
        return result
    }

    /// `x-4 > 0`, `x > 0` for `x(x-4) > 0`: nothing was divided.
    private mutating func divided(_ new: Claim, _ current: Strand<Claim>, _ step: Step, _ x: String) -> Finding? {
        guard !step.isDerived, new.isAnswer, current.fault == current.line, let whole = state.bounds.origin ?? state.origin, isCaseOfSigns(.all([current.written, new]), whole, x), let open = openFactors(whole, x) else { return nil }
        cleared.accept(current.line)
        state.claim = Strand(written: whole, line: line)
        state.bounds.question = nil
        let parts = [current.written, new].compactMap { claim in claim.chain.flatMap { index(of: $0, in: open) }.map { FactorSigns.Part(claim: claim, factor: $0, solution: claim.isAnswer ? claim : nil) } }
        self.open(.all([current.written, new]), x)
        state.bounds.condition = nil
        state.bounds.signs = FactorSigns(parts: parts)
        return .correct()
    }
}
