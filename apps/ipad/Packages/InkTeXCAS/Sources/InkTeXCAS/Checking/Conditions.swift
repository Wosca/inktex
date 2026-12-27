import Foundation

/// Conditions that go with a line and do not take its place: `x \neq 2`, `x-1 \geq 0`, `D = \mathbb{R}\setminus\{2\}`.
extension Judge {
    /// Keeps a condition in mind, and strikes solutions off that break it.
    mutating func restrict(_ new: Claim, _ x: String) {
        state.limits.append(new)
        let region = region(x)
        // x < 0 after x > 0 is the next case.
        state.bounds.restrictions.removeAll { region.compare($0, new)?.shared.isEmpty == true }
        state.bounds.restrictions.append(new)
        dismiss()
    }

    // MARK: Excluded values

    /// `x \neq 2` goes with the line above. After `x^{2}-4 \neq 0` it also has to be right.
    mutating func exclusion(_ raw: Claim, _ step: Step) -> Finding {
        // "or" is often written where both have to hold.
        let new: Claim = { if case .any(let all) = raw { return .all(all) } else { return raw } }()
        guard let x = single(new), !new.exprs.contains(where: { $0.hasMatrix || $0.isComplex || $0.hasOpenPart }) else { return .silent }
        let region = region(x), before = state.bounds.exclusions.filter { single($0.written) == x }
        if let current = state.claim, current.written.isBound, single(current.written) == x, let gap = region.compare(current.written, new) {
            // (x-2)^{2} > 0 \to x \neq 2 is the solution.
            if gap.isEqual { return follows(new, current, x) }
            if new.isAnswer, let result = excludesOther(new, current, gap, x) { return result }
        }
        defer {
            restrict(new, x)
            state.bounds.exclusions.append(Strand(written: new, line: line))
        }
        // x^{2}-4 \neq 0 \to x \neq \pm 2
        func isSame(_ a: Strand<Claim>, _ b: Strand<Claim>) -> Bool { region.compare(a.written, b.written)?.isEqual == true }
        // x^{2}-4 \neq 0 and x^{2} \neq 4 are one condition, and x-1 \neq 0 is done with x \neq 1.
        let open = before.enumerated().filter { i, item in !item.written.isAnswer && !before[(i + 1)...].contains { isSame($0, item) } }.map(\.element)
        if open.contains(where: { region.compare($0.written, new)?.isEqual == true }) || open.count > 1 && region.compare(.all(open.map(\.written)), new)?.isEqual == true {
            for item in state.bounds.partial where item.whole.isExclusion { cleared.insert(item.line) }
            state.bounds.partial.removeAll { $0.whole.isExclusion }
            return .correct()
        }
        if let last = open.last, open.count == 1, before.last?.written == last.written, last.line + 1 >= line, !isAnotherCondition(new, below: last.written, x), let gap = region.compare(last.written, new), !gap.extra.isEmpty { return misplaced(new, last.written, gap, x) }
        if let item = state.bounds.partial.last(where: { $0.whole.isExclusion && region.compare($0.whole, .all([$0.part, new]))?.isEqual == true }) {
            cleared.insert(item.line)
            state.bounds.partial.removeAll { $0 == item }
            return .correct()
        }
        // x \neq -4, then x \neq \pm 2, and x \neq 5 is still to come.
        if let i = state.bounds.partial.lastIndex(where: { $0.whole.isExclusion && region.compare($0.whole, .all([$0.part, new]))?.missing.isEmpty == true }) {
            state.bounds.partial[i].part = .all([state.bounds.partial[i].part, new])
            return .correct()
        }
        return open.isEmpty ? opposite(new, x) ?? .silent : .silent
    }

    /// `x \neq 3` for `(x+3)^{2} > 0`: only the value is wrong.
    private mutating func excludesOther(_ new: Claim, _ current: Strand<Claim>, _ gap: Disagreement, _ x: String) -> Finding? {
        let values = gap.missing.compactMap(\.root), region = region(x)
        guard let first = values.first, values.count == gap.missing.count, !gap.extra.isEmpty, gap.extra.allSatisfy({ $0.root != nil }), current.fault == nil,
              [state.bounds.origin, state.origin, state.bounds.question?.written].compactMap({ $0 }).filter({ $0.isBound && single($0) == x }).allSatisfy({ region.holds($0, at: first.value) }) else { return nil }
        let right = answer(current.written, like: new, x)
        fail(new, current)
        return .wrong(Mistake(.excludedValue, "Try $\(x)=\(tidy(first.expr).latex)$ in the line above: it fits, so it does not have to be left out."), correction: right)
    }

    /// `x+2 \neq 0` below `x-1 \neq 0`, if there is \frac{1}{(x-1)(x+2)} further up.
    private func isAnotherCondition(_ new: Claim, below old: Claim, _ x: String) -> Bool {
        let region = region(x), all = sources(x, "").compactMap { $0.requirements(on: x) }.joined()
        if !new.isAnswer, all.contains(where: { region.compare($0.claim, new)?.isEqual == true }) { return true }
        guard let values = region.compare(new, .allReals)?.extra.map(\.root), !values.isEmpty else { return false }
        // x \neq 0 for \ln x is about the end of its domain. x = -4 is far away from the one of \ln(x-2).
        return values.allSatisfy { root in root.map { root in region.holds(old, at: root.value) && all.contains { need in !region.holds(need.claim, at: root.value) && region.edges(need.claim)?.contains { abs($0 - root.value) < 1e-9 } != false } } == true }
    }

    /// Values that do not come out of the condition above.
    private mutating func misplaced(_ new: Claim, _ old: Claim, _ gap: Disagreement, _ x: String) -> Finding {
        func equation(_ claim: Claim) -> Claim {
            switch claim {
            case .chain(let chain): return .chain(Chain(chain.sides, chain.relations.map { _ in .equal }))
            case .all(let all): return .any(all.map(equation))
            default: return claim
            }
        }
        let right = solutions(old, x), extra = gap.extra.compactMap(\.root)
        guard let first = extra.first, extra.count == gap.extra.count else { return .silent }
        if gap.missing.isEmpty {
            state.bounds.partial.append(.init(line: line, part: new, whole: old))
            return .incomplete(Mistake(.excludedValue, "$\(x)=\(tidy(first.expr).latex)$ has to be excluded as well."), correction: right)
        }
        if let chain = equation(old).chain, let found = equations.explain(chain, target(equation(new))), found.mistake.weight >= (new.isAnswer || found.mistake.kind == .factoring ? 3 : 5) { return .wrong(found.mistake, correction: right) }
        guard new.isAnswer, let chain = old.chain, chain.exprs.count == 2, let wrong = gap.missing.first?.root else { return .silent }
        let sides = chain.exprs.map { region(x).value($0, at: wrong.value) }
        guard sides.allSatisfy(\.isFinite), Difference.text(sides[0]) != Difference.text(sides[1]) else { return .silent }
        return .wrong(Mistake(.excludedValue, "For $\(x)=\(tidy(wrong.expr).latex)$ the left side is $\(Difference.text(sides[0]))$ and not $\(Difference.text(sides[1]))$, so this value is allowed."), correction: right)
    }

    /// `x \neq -2` for `\frac{1}{x-2}`: the value with the other sign.
    private func opposite(_ new: Claim, _ x: String) -> Finding? {
        guard new.isAnswer, let source = source(x), let needs = source.requirements(on: x), !needs.isEmpty else { return nil }
        let region = region(x), values = (region.compare(new, .allReals)?.extra ?? []).compactMap(\.root)
        let bottoms = needs.compactMap(\.denominator)
        // x \neq \pm 1 for \frac{x}{x^{2}+1}
        if state.claim == nil || isAboutFormula(x), !values.isEmpty, state.scope.functions.count == 1, let bottom = bottoms.first, bottoms.count == needs.count, region.compare(.allReals, .all(needs.map(\.claim)))?.isEqual == true, !values.contains(where: { root in source.contains { (e: Expr) in e.depends(on: x) && abs(region.value(e, at: root.value)) < 1e-9 } }) {
            return .wrong(Mistake(.excludedValue, "The denominator \(bottom.inline) is never zero, so no number has to be left out."), correction: "\(x)\\in\\mathbb{R}")
        }
        // Another function on the page needs it.
        let others = state.scope.functions.values.filter { $0.parameters == [x] }.compactMap { $0.body.requirements(on: x) }.joined()
        if values.contains(where: { root in others.contains { !region.holds($0.claim, at: root.value) } }) { return nil }
        for root in values where root.value != 0 && needs.allSatisfy({ region.holds($0.claim, at: root.value) }) {
            guard let bottom = bottoms.first(where: { abs(region.value($0, at: -root.value)) < 1e-9 }), !source.contains(where: { (e: Expr) in e.depends(on: x) && abs(region.value(e, at: root.value)) < 1e-9 }) else { continue }
            let zero = tidy(root.expr.negated).latex
            return .wrong(Mistake(.excludedValue, "The denominator \(bottom.inline) is zero for $\(x)=\(zero)$, not for $\(x)=\(tidy(root.expr).latex)$."), correction: "\(x)\\neq \(zero)")
        }
        return nil
    }

    /// `x = 2 \text{ is undefined}` below `f(x) = \frac{1}{x-2}`
    mutating func leftOut(_ all: [Claim]) -> Finding? {
        guard let x = single(.any(all)), problem(x)?.chain?.isEquation != true || isAboutFormula(x), let needs = source(x)?.requirements(on: x), !needs.isEmpty, let shared = region(x).compare(.all(needs.map(\.claim)), .any(all))?.shared else { return nil }
        let values = all.compactMap { $0.chain?.solvedName == x ? $0.chain?.right?.expr : nil }, new = Claim.all(values.map { .chain(Chain(.variable(x), .unequal, $0)) })
        guard shared.isEmpty else { return values.count == all.count ? opposite(new, x) ?? .silent : .silent }
        if values.count == all.count { restrict(new, x) }
        return .correct()
    }

    /// Whether the page is about `f(x) = \frac{1}{x-2}` or `y = \frac{1}{x-2}`, and not about an equation for `x`.
    func isAboutFormula(_ x: String) -> Bool {
        guard let left = problem(x)?.chain?.left?.expr else { return false }
        if case .apply = left { return true }
        return left.name != nil && left.name != x
    }

    // MARK: Values that come in on the way

    /// Why a step brought in values that do not solve the line above, such as `x = 3` when a denominator `x-3` is multiplied away.
    func broughtIn(_ extra: [Root], _ x: String, _ old: Claim, _ new: Claim) -> String {
        let region = region(x), at = extra.map { "$\(x)=\($0.expr.latex)$" }.joined(separator: " and "), isOne = extra.count == 1
        let check = "so check the solutions at the end."
        if let first = extra.first, let need = old.requirements(on: x)?.first(where: { !region.holds($0.claim, at: first.value) }) {
            if let zero = need.denominator { return "$\(x)=\(first.expr.latex)$ makes the denominator \(zero.inline) zero. Multiplying by it can bring in such a value, \(check)" }
            switch need.part {
            case .function, .log: return "\(need.part.inline) has no value for $\(x)=\(first.expr.latex)$. Without the logarithm this is no longer visible, \(check)"
            default: break
            }
        }
        if let a = old.chain, let b = new.chain, a.isEquation, b.isEquation {
            if case .root = a.exprs[0], region.spans(old)?.isEmpty == true, a.exprs[1].variables.isEmpty { return "A root is never negative, so the line above has no solution. After squaring this is no longer visible." }
            if Solver.isMultiple(Chain(.raise(a.exprs[0], 2), .equal, .raise(a.exprs[1], 2)), b) { return "\(at) \(isOne ? "does" : "do") not solve the line above. Squaring can bring in such values, \(check)" }
        }
        return "\(at) \(isOne ? "solves" : "solve") this line, but not the line above. Leave \(isOne ? "it" : "them") out at the end."
    }

    /// `|x+4| = -2` and `(x-1)^{2} = -4` cannot be solved by taking `\pm`.
    func impossible(_ old: Claim, _ new: Claim, _ x: String) -> Mistake? {
        func isSize(_ e: Expr) -> Bool {
            if case .function(.abs, let u) = e { return u.depends(on: x) }
            if case .power(let u, let n) = e { return u.depends(on: x) && n.int.map { $0 > 0 && $0 % 2 == 0 } == true }
            return false
        }
        guard let chain = old.chain, chain.isEquation, !new.contains(where: isSize) else { return nil }
        for (l, r) in [(chain.exprs[0], chain.exprs[1]), (chain.exprs[1], chain.exprs[0])] where isSize(l) && r.variables.isEmpty && number(r) < 0 {
            if case .power = l { return Mistake(.noSolution, "A square is never negative, so the line above has no real solution.", weight: 8) }
            return Mistake(.noSolution, "An absolute value is never negative, so the line above has no solution.", weight: 8)
        }
        return nil
    }

    // MARK: Domains

    /// Whether `x \in \mathbb{R}` only says what kind of number `x` is.
    func isKind(_ side: Side, _ set: SetExpr) -> Bool {
        guard let name = side.expr.name, [.reals, .integers, .naturals, .rationals, .complexes].contains(set), set != .reals || recent.flatMap({ single($0.written) }) != name else { return false }
        return DomainNames.function(of: name) == nil || state.claim?.written.variables.contains(name) == true
    }

    /// What a condition or domain is about: the function with this name, the line above, or the only function on the page.
    private func source(_ x: String, _ name: String = "") -> Claim? {
        let all = sources(x, name)
        return all.first { $0.requirements(on: x)?.isEmpty == false } ?? all.first
    }

    private func sources(_ x: String, _ name: String) -> [Claim] {
        func alone(_ e: Expr) -> Claim { .chain(Chain([Side(e)], [])) }
        if let f = state.scope.functions[name], f.parameters == [x] { return [alone(f.body)] }
        var all = [state.bounds.origin ?? state.origin ?? state.claim?.written, state.expression.map { alone($0.written) }].compactMap { $0 }
        let functions = state.scope.functions.values.filter { $0.parameters == [x] }
        if functions.count == 1 { all.append(alone(functions[0].body)) }
        if functions.isEmpty, let formula = state.bounds.formula { all.append(alone(formula)) }
        all.removeAll { !$0.exprs.contains { $0.depends(on: x) } }
        return all
    }

    /// Whether these are all the numbers for which something on the page has a value.
    func isDomain(_ new: Claim, _ x: String) -> Bool {
        sources(x, "").contains { source in
            guard !source.exprs.contains(where: { $0.usesCalculus }), let needs = source.requirements(on: x), !needs.isEmpty else { return false }
            let whole = Claim.all(needs.map(\.claim))
            return new == .noSolution ? region(x).spans(whole)?.isEmpty == true : region(x).compare(whole, new)?.isEqual == true
        }
    }

    /// Whether this is one of the conditions for a function further up: `x \geq 1` for `\sqrt{x-1}+\ln(5-x)`.
    func isNeeded(_ new: Claim, _ x: String) -> Bool {
        sources(x, "").contains { source in
            guard let needs = source.requirements(on: x) else { return false }
            // x \geq 1 is not enough for \frac{1}{\sqrt{x-1}}.
            return needs.contains { need in isSame(need.claim, new, x) && !needs.contains { $0.denominator?.contains { (e: Expr) in e == need.part } == true && region(x).compare(.all([need.claim, $0.claim]), need.claim)?.isEqual == false } }
        }
    }

    /// `-2x+6 > 0` below `\sqrt{-2x+6} \leq 2`: the root of 0 exists as well, and here it fits.
    mutating func forgetsZero(_ new: Claim, _ lines: [Claim], _ x: String) -> Finding? {
        let region = region(x)
        for old in lines {
            for need in old.requirements(on: x) ?? [] where need.claim.chain?.relations == [.greaterOrEqual] {
                guard let gap = region.compare(need.claim, new), gap.extra.isEmpty, gap.missing.count == 1, let zero = gap.missing[0].root, !gap.shared.isEmpty else { continue }
                restrict(need.claim, x)
                guard region.holds(old, at: zero.value) else { return .silent }
                return .wrong(Mistake(.inequalityStrictness, "For $\(x)=\(tidy(zero.expr).latex)$ the root is $\\sqrt{0}=0$. That is allowed, so $=$ belongs to the sign.", weight: 6), correction: need.claim.chain?.latex)
            }
        }
        return nil
    }

    /// `0 < x < 10` for `-10 \leq x \leq 10`: a length is not negative.
    func isPositivePart(_ new: Claim, of whole: Claim, _ x: String) -> Bool {
        let region = region(x)
        guard let gap = region.compare(whole, new), gap.extra.isEmpty, gap.missing.contains(where: { $0.root == nil }), let ends = region.edges(new), ends.contains(where: { abs($0) < 1e-9 }), region.edges(whole)?.contains(where: { abs($0) < 1e-9 }) == false else { return false }
        return gap.missing.allSatisfy { $0.root != nil || InequalityDiagnosis.sample($0) <= 0 }
    }

    /// Everything that a function needs, if it is known what that is.
    private func needs(_ x: String, _ name: String = "") -> Claim? {
        source(x, name).flatMap { $0.exprs.contains { $0.usesCalculus } ? nil : $0.requirements(on: x) }.map { $0.isEmpty ? Claim.allReals : .all($0.map(\.claim)) }
    }

    /// Whether every condition of a function was worked out in the lines above.
    private func isWorkedOut(_ whole: Claim, _ x: String) -> Bool {
        let known = state.bounds.restrictions + state.bounds.solved + [state.claim?.written, state.bounds.previous].compactMap { $0 }.filter { $0.isBound && single($0) == x }
        return !known.isEmpty && region(x).compare(whole, .all(known))?.isEqual == true
    }

    /// `x \in [1, 5]` below `x \geq 1` and `x \leq 5` is the domain as well.
    private func concludes(_ new: Claim) -> Bool {
        // L = \{-3\} answers the question.
        if case .values(_, let all) = target(new).asValues, !all.isEmpty { return false }
        guard new.isSet, let x = single(new), let source = source(x), let count = source.requirements(on: x)?.count, count > 1, let whole = needs(x), !isNeeded(new, x), state.claim.map({ isSame($0.written, new, x) || isSame($0.written, whole, x) }) != true else { return false }
        return isWorkedOut(whole, x)
    }

    /// `[1, \infty)` for `\frac{\sqrt{x-1}}{x-5}`, although `x \neq 5` stands further up: the denominator, and the right domain.
    func keepsExcluded(_ new: Claim, _ x: String) -> (Requirement, Claim)? {
        let known = state.bounds.exclusions.map(\.written).filter { single($0) == x }, region = region(x), whole = Claim.all([new] + known)
        guard new.isSet, !known.isEmpty, let root = region.compare(whole, new)?.extra.first?.root, isDomain(whole, x) else { return nil }
        return sources(x, "").compactMap { $0.requirements(on: x) }.joined().first { $0.denominator != nil && !region.holds($0.claim, at: root.value) }.map { ($0, whole) }
    }

    /// Whether a line only says where the lines above make sense: `x-1 \geq 0` for `\sqrt{x-1}`, or `x \geq 0` for `\sqrt{x+6} = x`.
    func requires(_ lines: [Claim], _ new: Claim, _ x: String) -> Bool {
        let region = region(x)
        for old in lines {
            var needs = (old.requirements(on: x) ?? []).map(\.claim)
            if let all = needs.isEmpty ? nil : Optional(Claim.all(needs)), region.compare(all, new)?.isEqual == true { return true }
            // A root or an absolute value is not negative, so the other side is not either.
            for chain in old.chains where chain.exprs.count == 2 {
                if !chain.isEquation, let small = [chain.relations[0], chain.relations[0].flipped].firstIndex(where: { $0 == .less || $0 == .lessOrEqual }) {
                    if case .root = chain.exprs[small], chain.exprs[1 - small].depends(on: x) { needs += [.greater, .greaterOrEqual].map { .chain(Chain(chain.exprs[1 - small], $0, .zero)) } }
                    continue
                }
                guard chain.isEquation else { continue }
                for (l, r) in [(chain.exprs[0], chain.exprs[1]), (chain.exprs[1], chain.exprs[0])] where r.depends(on: x) {
                    switch l {
                    case .root, .function(.abs, _): needs.append(.chain(Chain(r, .greaterOrEqual, .zero)))
                    default: break
                    }
                }
            }
            if needs.contains(where: { region.compare($0, new)?.isEqual == true }) { return true }
        }
        return false
    }

    /// `x+3 \geq 0` for `\ln(x+3)`, which has no value for zero.
    mutating func isTooWide(_ new: Claim, _ x: String) -> Finding? {
        guard state.claim?.fault == nil, let chain = new.chain, chain.exprs.count == 2, chain.relations[0].isInequality, !chain.relations[0].isStrict, let source = source(x), let needs = source.requirements(on: x),
              let need = needs.first(where: { need in need.claim.chain.map { $0.relations == [.greater] && EquationDiagnosis.ratio($0.exprs[0], .zero, chain.exprs[0], chain.exprs[1]) != nil } ?? false }) else { return nil }
        let region = region(x), wide = Claim.chain(Chain(need.claim.chain!.exprs[0], .greaterOrEqual, .zero))
        guard region.compare(wide, new)?.isEqual == true, !needs.contains(where: { region.compare($0.claim, wide)?.isEqual == true }) else { return nil }
        // Below an equation it stands on the side, below a function it is worked out.
        let left = state.claim?.written.chain?.left?.expr
        if state.claim == nil || left != .variable(x) && (left?.name != nil || { if case .apply? = left { return true } else { return false } }()) { (state.claim, state.origin) = (Strand(written: new, truth: need.claim, fault: line, line: line), need.claim) }
        return .wrong(Mistake(.domain, "\(need.part.inline) needs $\(need.claim.chain!.latex)$. There is no logarithm of $0$."), correction: Chain(chain.sides, [chain.relations[0].otherStrictness]).latex)
    }

    /// `x \geq -3` below `f(x) = \sqrt{x-3}`
    func hasOtherSign(_ new: Claim, _ x: String) -> Finding? {
        guard state.claim == nil || isAboutFormula(x), let chain = new.chain, chain.exprs.count == 2, chain.relations[0].isInequality, let i = chain.exprs.firstIndex(of: .variable(x)), chain.exprs[1 - i].variables.isEmpty, number(chain.exprs[1 - i]) != 0,
              case let all = sources(x, "").compactMap({ $0.requirements(on: x) }).filter({ !$0.isEmpty }), let need = all.first?.first, all.allSatisfy({ $0.count == 1 && $0[0].claim == need.claim }), let inside = need.claim.chain?.exprs.first else { return nil }
        let end = chain.exprs[1 - i], right = chain.replacing([:]).sides.enumerated().map { $0.offset == i ? $0.element : Side(tidy(end.negated)) }, turned = Claim.chain(Chain(right, chain.relations))
        guard region(x).compare(need.claim, turned)?.isEqual == true else { return nil }
        return .wrong(Mistake(.domain, "\(inside.inline) is zero for $\(x)=\(tidy(end.negated).latex)$, not for $\(x)=\(tidy(end).latex)$."), correction: turned.chain?.latex)
    }

    /// `D = \mathbb{R}\setminus\{2\}`, `\text{Domain: } x \geq 1`
    mutating func domain(_ new: Claim, _ step: Step) -> Finding? {
        var name = step.isDomain ? "" : nil, set = new
        if case .member(let side, let inner, false) = new, let left = side.expr.name, let f = DomainNames.function(of: left), state.claim?.written.variables.contains(left) != true { (name, set) = (f, .solutionSet(inner)) }
        let isConclusion = name == nil && concludes(new)
        if isConclusion { name = "" }
        guard let name else { return nil }
        if case .solutionSet(let numbers) = set, new.isKindOfNumber, numbers != .reals {
            state.limits.append(new)
            return .silent
        }
        let names = state.claim.map { $0.written.variables } ?? []
        guard let x = single(set) ?? state.scope.functions[name]?.parameter ?? (names.count == 1 ? names.first : nil) ?? state.expression.flatMap({ $0.written.variables.count == 1 ? $0.written.variables.first : nil }) ?? state.scope.functions.values.first(where: { $0.parameters.count == 1 })?.parameter ?? state.bounds.formula?.variables.first else { return .silent }
        if set == .noSolution, isDomain(set, x) { return .correct() }
        let region = region(x), claim = set.about(x)
        // \{1, 2, 3, \ldots\}
        if case .solutionSet(.builder) = set, !kinds(of: x).isEmpty { return .silent }
        // D_{1} = [1, \infty) for one of the roots
        if name.first?.isNumber == true, state.scope.functions[name] == nil {
            restrict(claim, x)
            return .silent
        }
        let whole = name.contains("'") ? nil : needs(x, name)
        if let whole, isPositivePart(claim, of: whole, x) {
            restrict(claim, x)
            return .silent
        }
        func isWhole(_ other: Claim) -> Bool { whole.flatMap { region.compare($0, other)?.isEqual } == true }
        // [0, 5) below x < 5 and x \geq 0
        if isWhole(claim), let current = state.claim, current.written.isBound, region.compare(current.written, claim)?.isEqual == false {
            restrict(claim, x)
            return .correct()
        }
        // Worked out in the lines above. The domain of f' is not the one of f.
        if !isConclusion, let current = state.claim, current.written.isBound, single(current.written) == x, current.written.isAnswer || isWhole(current.written), state.bounds.question == nil, region.compare(current.written, claim) != nil, current.fault != nil || whole == nil || isWhole(current.written) || state.scope.functions.count > 1 && region.compare(current.written, claim)?.isEqual == true {
            var step = step
            step.isDomain = false
            let before = state, result = follow(claim, step)
            if whole == nil || isWhole(claim) || result.rank > 1 || current.fault != nil || name.isEmpty && state.scope.functions.count > 1 { return result }
            state = before
        }
        if name.contains("'"), state.scope.functions[name] == nil { return .silent }
        defer { restrict(claim, x) }
        let conditions = state.bounds.exclusions.filter { single($0.written) == x }.map(\.written)
        if !conditions.isEmpty, whole == nil || isWhole(claim), region.compare(.all(conditions), claim)?.isEqual == true { return .correct() }
        guard let source = source(x, name), let needs = source.requirements(on: x), !source.exprs.contains(where: { $0.usesCalculus }), let gap = region.compare(needs.isEmpty ? .allReals : .all(needs.map(\.claim)), claim) else { return .silent }
        if gap.isEqual { return .correct() }
        // \sqrt{x} and then \frac{1}{2\sqrt{x}}, or f(g(x))
        if name.isEmpty {
            let others = sources(x, name).filter { other in other != source && !(source.chain?.isEquation == true && other.exprs.allSatisfy(source.exprs.contains)) }.compactMap { $0.requirements(on: x) }
            if others.contains(where: { needs in !needs.isEmpty && region.compare(.all(needs.map(\.claim)), claim)?.isEqual == true }) { return .correct() }
            if state.scope.functions.count > 1 { return .silent }
        }
        let right = needs.isEmpty ? "\(x)\\in\\mathbb{R}" : answer(.all(needs.map(\.claim)), like: claim, x)
        // Allowed here, although something has no value there
        if let out = gap.extra.first {
            let value = InequalityDiagnosis.sample(out), at = "$\(x)=\({ if case .point(let root) = out { return tidy(root.expr).latex } else { return Difference.text(value) } }())$"
            guard let need = needs.first(where: { !region.holds($0.claim, at: value) }) else { return .silent }
            return .wrong(Mistake(.domain, need.denominator.map { "\(at) does not belong to the domain: it makes the denominator \($0.inline) zero." } ?? "\(at) does not belong to the domain: \(need.text)."), correction: right)
        }
        // (3, \infty) for \ln(x+3)
        if needs.count == 1, let inside = needs[0].claim.chain?.exprs.first, let ends = region.edges(claim), ends.count == 1, ends[0] != 0, abs(region.value(inside, at: -ends[0])) < 1e-9, abs(region.value(inside, at: ends[0])) > 1e-9 {
            return .wrong(Mistake(.domain, "\(inside.inline) is zero for $\(x)=\(Difference.text(-ends[0]))$, not for $\(x)=\(Difference.text(ends[0]))$."), correction: right)
        }
        // \mathbb{R}\setminus\{-3, 3, -1\} for \frac{x+1}{x^{2}-9}
        for root in gap.missing.compactMap(\.root) {
            let top = source.exprs.lazyCompactMap { e -> Expr? in
                guard case .quotient(let top, let bottom) = e.unsigned.1, top.depends(on: x), abs(region.value(top, at: root.value)) < 1e-9, abs(region.value(bottom, at: root.value)) > 1e-9 else { return nil }
                return top
            }.first
            if let top { return .wrong(Mistake(.domain, "The numerator \(top.inline) may be zero, only the denominator may not. So $\(x)=\(tidy(root.expr).latex)$ belongs to the domain."), correction: right) }
        }
        // \mathbb{R}\setminus\{1\} for \frac{x}{x^{2}+1}
        if gap.missing.allSatisfy({ $0.root != nil }), let bottom = needs.lazyCompactMap(\.denominator).first, whole.flatMap({ region.compare(.allReals, $0)?.isEqual }) == true { return .wrong(Mistake(.domain, "The denominator \(bottom.inline) is never zero, so no number has to be left out."), correction: right) }
        // x > 1 for \sqrt{x-1}, and (1, 5) for \sqrt{x-1}+\sqrt{5-x}
        func need(at root: Root) -> Requirement? { needs.first { $0.claim.chain?.relations == [.greaterOrEqual] && abs(region.value($0.claim.chain!.exprs[0], at: root.value)) < 1e-9 } }
        guard let root = gap.missing.first?.root, gap.missing.allSatisfy({ $0.root.flatMap(need) != nil }), let need = need(at: root) else {
            // (-2, \infty) for \ln(x+3). A smaller domain that is given ends in 0 or on both sides.
            let isShifted = whole.map { whole in
                guard let ends = region.edges(claim), let own = region.edges(whole), ends.count == 1, own.count == 1, ends[0] != 0, needs.count == 1 else { return false }
                return region.holds(claim, at: ends[0]) == region.holds(whole, at: own[0]) && ends[0] == ends[0].rounded()
            } ?? false
            guard let part = gap.missing.first(where: { $0.root == nil }), let whole, isShifted || isWorkedOut(whole, x) else { return .silent }
            return .wrong(Mistake(.domain, "$\(x)=\(Difference.text(InequalityDiagnosis.sample(part)))$ belongs to the domain as well: it fits every condition."), correction: right)
        }
        return .wrong(Mistake(.domain, "$\(x)=\(tidy(root.expr).latex)$ belongs to the domain as well: \(need.part.inline) is $0$ there."), correction: right)
    }

    /// `x > 0` or `x+6 \geq 0` below an equation. One of its solutions is meant, or it says where the equation makes sense.
    mutating func limit(_ new: Claim, _ current: Strand<Claim>, _ step: Step, _ x: String) -> Finding? {
        // |x-1| = x-1 has a whole range of solutions.
        if let gap = region(x).compare(current.written, new), gap.isEqual { return accept(new, current) }
        // The first case may already have given x = 1, the only solution of |x+2| = 2x+1.
        let asked = state.bounds.question?.written ?? (current.written.isAnswerOfEquation ? state.origin : nil) ?? current.written
        if !step.isDerived, isCase(new, step, [asked], x) {
            if state.bounds.question == nil, asked != current.written { state.claim = Strand(written: asked, line: line) }
            open(new, x)
            return .silent
        }
        let isRequired = requires([current.written, state.origin ?? current.written], new, x)
        if !isRequired, let result = wrongLimit(new, x) { return result }
        guard isRequired || new.isAnswer && !step.isDerived else { return nil }
        restrict(new, x)
        return .silent
    }
}
