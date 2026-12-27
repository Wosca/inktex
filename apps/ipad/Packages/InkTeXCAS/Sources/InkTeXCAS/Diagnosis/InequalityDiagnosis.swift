import Foundation

/// Explains why an inequality or a solution set does not follow from the one above. Both have one unknown.
struct InequalityDiagnosis {
    let region: Region
    let equations: EquationDiagnosis
    let old: Claim, new: Claim
    /// Where the two disagree.
    let gap: Disagreement
    /// The case that is looked at.
    var given: [Claim] = []
    var notation = IntervalNotation()

    struct Found {
        var mistake: Mistake
        /// Everything that is there is right, but a part is missing.
        var isPartial = false
        /// The line as it should be; the solution if that is not known better.
        var right: String?
    }

    private var x: String { region.x }
    private var algebra: Algebra { region.solver.algebra }
    private func tidy(_ e: Expr) -> Expr { algebra.form(e).map(algebra.expr) ?? e }
    private func compare(_ a: Claim, _ b: Claim) -> Bool { region.compare(a, b)?.isEqual == true }
    private func at(_ root: Root) -> String { "$\(x)=\(tidy(root.expr).latex)$" }
    /// The old line, if it is a single inequality `l < r`.
    private var chain: Chain? {
        guard let chain = old.chain, chain.sides.count == 2, chain.exprs.count == 2, chain.relations[0].isInequality else { return nil }
        return chain
    }

    func explain() -> Found? {
        let rules: [() -> Found?] = [joined, hollow, overOne, mirrored, unordered, ends, together, sizes, turned, factorwise, unknownFactor, insideOut, reflected, factored, { slip().flatMap { $0.mistake.weight > 3 ? $0 : collected() ?? $0 } ?? collected() ?? divided() }, part, copied, arithmetic, boundary, example]
        for rule in [inPart] + rules { if let found = rule() { return found } }
        return nil
    }

    /// `5x-9 < -8` below `5x+9 < -8, 2x-1 < 7`: only the first condition is meant.
    private func inPart() -> Found? {
        guard case .all(let all) = old, all.count > 1, let line = new.chain, line.exprs.count == 2, line.solvedName == nil else { return nil }
        func open(_ e: Expr) -> [Expr] { e.terms.filter { $0.depends(on: x) }.map(tidy) }
        let near = all.filter { part in part.chain.map { $0.sides.count == 2 && $0.exprs.count == 2 && open($0.exprs[0]) == open(line.exprs[0]) && open($0.exprs[1]) == open(line.exprs[1]) } == true }
        guard near.count == 1, let gap = region.compare(near[0], new), !gap.isEqual else { return nil }
        return InequalityDiagnosis(region: region, equations: equations, old: near[0], new: new, gap: gap, given: given, notation: notation).explain()
    }

    // MARK: The right numbers, put together wrongly

    /// `x < -3` and `x > 3` with the wrong word between them, or as `3 < x < -3`.
    private func joined() -> Found? {
        switch new {
        case .all(let all) where all.count > 1 && gap.shared.isEmpty && compare(old, .any(all)):
            return Found(mistake: Mistake(.inequalityRegion, "No number is in both parts at once: write \"or\" between them, not \"and\".", weight: 8), isPartial: true)
        case .any(let all) where all.count > 1 && compare(old, .all(all)):
            return Found(mistake: Mistake(.inequalityRegion, "Both conditions have to hold at the same time: write \"and\" between them, not \"or\".", weight: 8))
        case .member(_, .intersection(let all), false) where compare(old, .solutionSet(.union(all))):
            return Found(mistake: Mistake(.inequalityRegion, "Join the two parts with $\\cup$. With $\\cap$ only the numbers that are in both would count.", weight: 8))
        case .member(_, .interval(let a, let b, let left, let right), false) where gap.shared.isEmpty && compare(old, .solutionSet(.interval(b, a, isLeftClosed: right, isRightClosed: left))):
            return Found(mistake: Mistake(.inequalityRegion, "The smaller end of an interval comes first.", weight: 8))
        case .chain(let chain) where chain.sides.count == 3 && chain.exprs.count == 3 && gap.shared.isEmpty && chain.relations.allSatisfy(\.isInequality):
            let parts = [Chain([chain.sides[0], chain.sides[1]], [chain.relations[0]]), Chain([chain.sides[1], chain.sides[2]], [chain.relations[1]])]
            guard compare(old, .any(parts.map(Claim.chain))), region.spans(new)?.isEmpty == true else { return nil }
            return Found(mistake: Mistake(.inequalityRegion, "No number fits both signs at once. These are two separate parts: write them with \"or\" between them.", weight: 8), right: parts.map(\.latex).joined(separator: "\\text{ or }"))
        default: return nil
        }
    }

    /// `x < -2 \text{ or } 3 < x < 1`, `(-\infty, -3) \cup (3, 3)`: one part holds no number.
    private func hollow() -> Found? {
        let ends: [(from: Expr, to: Expr)]
        switch new {
        case .member(_, .interval(let a, let b, _, _), false):
            guard a == b, region.spans(new)?.isEmpty == true else { return nil }
            return Found(mistake: Mistake(.inequalityRegion, "No number lies between \(a.inline) and \(b.inline). Check the ends.", weight: 8))
        case .any(let all):
            ends = all.filter { region.spans($0)?.isEmpty == true }.compactMap(\.chain).filter { $0.exprs.count == 3 && $0.relations.allSatisfy(\.isInequality) }.map { ($0.exprs[0], $0.exprs[2]) }
        case .member(_, .union(let all), false):
            ends = all.compactMap { part in
                guard case .interval(let a, let b, _, _) = part, region.spans(.solutionSet(part))?.isEmpty == true else { return nil }
                return (a, b)
            }
        default: return nil
        }
        guard let (from, to) = ends.first else { return nil }
        return Found(mistake: Mistake(.inequalityRegion, from == to ? "No number lies between \(from.inline) and \(to.inline). Check the ends of this part." : "The part from \(from.inline) to \(to.inline) holds no number: the smaller end comes first.", weight: 8))
    }

    /// `2 < x < 5` for `x > 2, x > 5`
    private func together() -> Found? {
        guard case .all(let all) = old, all.count == 2, isSolved, let first = all[0].chain, let second = all[1].chain, [first, second].allSatisfy({ $0.exprs.count == 2 && $0.solvedName == x || $0.exprs.count == 2 && $0.exprs.contains(.variable(x)) && $0.exprs.contains(where: \.variables.isEmpty) }) else { return nil }
        guard region.spans(old)?.isEmpty == false else { return Found(mistake: Mistake(.inequalityRegion, "No number fits both $\(first.latex)$ and $\(second.latex)$.", weight: 8)) }
        let known = all.flatMap { region.edges($0) ?? [] }
        guard let ends = region.edges(new), ends.allSatisfy({ end in known.contains { abs($0 - end) < 1e-9 } }), let out = gap.extra.first(where: { $0.root == nil }), case let value = Self.sample(out), let failed = [first, second].first(where: { !holds(.chain($0), value) }) else { return nil }
        return Found(mistake: Mistake(.inequalityRegion, "Both conditions have to hold: $\(x)=\(Difference.text(value))$ does not fit $\(failed.latex)$.", weight: 8))
    }

    /// The same line with every sign turned around.
    static func turned(_ claim: Claim) -> Claim {
        switch claim {
        case .chain(let chain): return .chain(Chain(chain.sides, chain.relations.map(\.flipped)))
        case .any(let all): return .all(all.map(turned))
        case .all(let all): return .any(all.map(turned))
        default: return claim
        }
    }

    /// The sign was forgotten, or turned without a reason, in a step that is right apart from that.
    private func mirrored() -> Found? {
        let right = Self.turned(new)
        guard right != new, compare(old, right), let new = new.chain, let old = old.chain, new.exprs.count > 1, old.exprs.count == new.exprs.count else { return nil }
        let correction = right.chain?.latex, (a, b) = (old.exprs, new.exprs)
        if a.count == 2, a[0] == b[1], a[1] == b[0] {
            return Found(mistake: Mistake(.inequalityFlip, "The sides changed places, so the sign has to turn around as well.", weight: 8), right: correction)
        }
        let around = "urn the sign\(a.count > 2 ? "s" : "") around when you "
        func found(_ hint: String) -> Found { Found(mistake: Mistake(.inequalityFlip, hint, weight: 8), right: correction) }
        // x\ln 0.8 < 1 \to x < \frac{1}{\ln 0.8}
        if a.count == 2, b.contains(.variable(x)), let term = a.first(where: { $0.depends(on: x) }), a.contains(where: \.variables.isEmpty), let factor = factor(of: term) {
            let value = number(factor)
            guard value < 0 else { return found("The inequality sign points the wrong way. Nothing negative was multiplied or divided here.") }
            if value == -1 { return found("T\(around)multiply by $-1$.") }
            return found(factor.rational == nil && !factor.unsigned.isNegative ? "\(factor.inline) is negative, so t\(around)divide by it." : abs(value) < 1 && factor.rational?.isInteger == false ? "T\(around)multiply or divide by a negative number." : "T\(around)divide by \(tidy(factor).inline).")
        }
        guard let ratio = EquationDiagnosis.ratio(a[0], a[1], b[0], b[1]) else { return nil }
        guard ratio < 0 else { return found("The inequality sign points the wrong way. Nothing negative was multiplied or divided here.") }
        let by = [(1 / ratio, "divide"), (ratio, "multiply")].first { $0.0 == $0.0.rounded() }.map { "\($0.1) by $\(Difference.text($0.0))$" }
        return found("T\(around)\(by ?? "multiply or divide by a negative number").")
    }

    /// The `-2` of `-2x`
    private func factor(of e: Expr) -> Expr? {
        let factor = tidy(e / .variable(x))
        guard !factor.depends(on: x), factor.variables.isEmpty else { return nil }
        let (isNegative, plain) = e.unsigned, rest = plain.factors.filter { !$0.depends(on: x) }
        // In the form that stands there, if it is a plain product
        return plain.factors.contains(.variable(x)) ? (isNegative ? Expr.times(rest).negated : Expr.times(rest)) : factor
    }

    private func number(_ e: Expr) -> Double {
        var env = Env()
        return e.lanes(&env).v[0]
    }

    /// `2^{x} < 8 \to x > 3`
    private func turned() -> Found? {
        let right = Self.turned(new)
        guard right != new, compare(old, .all([right] + (old.requirements(on: x) ?? []).map(\.claim))), let base = (old.exprs.lazy.compactMap { exponentialBase($0) }.first) else { return nil }
        var env = Env()
        let isGrowing = base.lanes(&env).v[0] > 1, isLog = old.contains { (e: Expr) in if case .power(base, _) = e { return false } else { return exponentialBase(e) == base && e.children.allSatisfy { exponentialBase($0) == nil } } }
        let name = base == .e ? "$e$" : base.inline
        let hint = isLog ? (isGrowing ? "The sign stays as it is: larger numbers have larger logarithms if the base is larger than $1$." : "The base \(name) is smaller than $1$, so larger numbers have smaller logarithms: the sign has to turn around.")
            : isGrowing ? "The sign stays as it is: the base \(name) is larger than $1$, so larger exponents give larger values." : "The base \(name) is smaller than $1$, so larger exponents give smaller values: the sign has to turn around."
        return Found(mistake: Mistake(.inequalityFlip, hint, weight: 8), right: compare(old, right) ? right.chain?.latex : nil)
    }

    /// The `2` of `2^{x}`, or of `\log_{2}x`.
    private func exponentialBase(_ e: Expr) -> Expr? {
        switch e {
        case .power(let base, let n) where !base.depends(on: x) && n.depends(on: x): return base
        case .log(let base, let u) where u.depends(on: x) && base.variables.isEmpty: return base
        case .function(.ln, let u) where u.depends(on: x): return .e
        case .function(.log, let u) where u.depends(on: x): return 10
        default: return e.children.lazy.compactMap { exponentialBase($0) }.first
        }
    }

    // MARK: Ends

    /// Whether the line speaks in brackets.
    private var isInterval: Bool {
        switch new {
        case .member(_, let set, _), .solutionSet(let set):
            switch set {
            case .builder, .without: return false
            default: return true
            }
        default: return false
        }
    }

    /// Both sides are still the same, or both were multiplied by a number.
    private var isSameDifference: Bool {
        guard let a = chain, let b = new.chain, b.exprs.count == 2 else { return false }
        return EquationDiagnosis.ratio(a.exprs[0], a.exprs[1], b.exprs[0], b.exprs[1]) != nil
    }

    /// Only single values differ: `<` for `\leq` and the like.
    private func ends() -> Found? {
        let missing = gap.missing.compactMap(\.root), extra = gap.extra.compactMap(\.root)
        guard missing.count + extra.count > 0, missing.count == gap.missing.count, extra.count == gap.extra.count, !gap.shared.isEmpty || !missing.isEmpty && !extra.isEmpty else { return nil }
        func found(_ hint: String) -> Found { Found(mistake: Mistake(.inequalityStrictness, hint, weight: 8), right: strict(extra.isEmpty)) }
        // x = -2 makes the denominator zero.
        if let root = extra.first(where: { root in old.requirements(on: x)?.contains { !holds($0.claim, root.value) } == true }), let need = old.requirements(on: x)?.first(where: { !holds($0.claim, root.value) }) {
            return found(need.denominator.map { "\(at(root)) makes the denominator \($0.inline) zero, so it can never belong to the solution." } ?? "\(at(root)) is outside the domain, for \(need.text).")
        }
        let isEnd = { (root: Root) in region.spans(new)?.contains { $0.from?.value == root.value || $0.to?.value == root.value } == true }
        if let out = extra.first, let lost = missing.first {
            return found("The ends are the wrong way round: \(at(lost)) belongs to the solution and \(at(out)) does not.")
        }
        if let out = extra.first {
            if !isEnd(out) || new.isSet && !isInterval { return found("\(at(out)) has to be left out: it does not fit the line above.") }
            if isInterval { return found("\(at(out)) does not belong to the solution, so \(notation.open).") }
            return found("\(at(out)) does not belong to the solution: the sign has to stay strict, without \"or equal\".")
        }
        guard let lost = missing.first, new.isAnswer || region.spans(old)?.first?.isEverything != true || isSameDifference else { return nil }
        // x \geq 3 for \sqrt{x}(x-3) \geq 0
        if !isEnd(lost), !region.holds(new, at: lost.value) { return Found(mistake: Mistake(.lostSolution, "\(at(lost)) also fits the line above.", weight: 8), isPartial: true) }
        if isInterval { return found("\(at(lost)) belongs to the solution, so \(notation.closed).") }
        return found("\(at(lost)) belongs to the solution: use $\\leq$ or $\\geq$.")
    }

    /// The same line with the other kind of signs: all of them, or only those that are strict or not strict.
    private static func withOtherEnds(_ claim: Claim, onlyStrict isStrict: Bool? = nil) -> Claim {
        switch claim {
        case .chain(let chain): return .chain(Chain(chain.sides, chain.relations.map { $0.isInequality && (isStrict == nil || $0.isStrict == isStrict) ? $0.otherStrictness : $0 }))
        case .any(let all): return .any(all.map { withOtherEnds($0, onlyStrict: isStrict) })
        case .all(let all): return .all(all.map { withOtherEnds($0, onlyStrict: isStrict) })
        default: return claim
        }
    }

    /// The new line with the right kind of signs.
    private func strict(_ isClosed: Bool) -> String? {
        let right = Self.withOtherEnds(new, onlyStrict: isClosed)
        guard right != new, compare(old, right) else { return nil }
        if let chain = right.chain { return chain.latex }
        guard case .any(let all) = right else { return nil }
        let chains = all.compactMap(\.chain?.latex)
        return chains.count == all.count ? chains.joined(separator: "\\text{ or }") : nil
    }

    private func holds(_ claim: Claim, _ value: Double) -> Bool { region.holds(claim, at: value) }

    // MARK: Absolute values and squares

    /// `|u| < c` and `u^{2} < c^{2}`, which both say something about the size of `u`.
    private struct Size {
        var u: Expr
        var bound: Expr
        var relation: Relation
        var kind = Kind.square

        enum Kind: String { case square = "A square", absolute = "An absolute value", root = "A root" }
        var isSquare: Bool { kind == .square }
    }

    private var size: Size? {
        guard let chain else { return nil }
        for (left, right, sign) in [(chain.exprs[0], chain.exprs[1], chain.relations[0]), (chain.exprs[1], chain.exprs[0], chain.relations[0].flipped)] {
            let (l, r, relation) = isolated(left, right, sign)
            if case .function(.abs, let u) = l { return Size(u: u, bound: r, relation: relation, kind: .absolute) }
            if case .root(let u, let n) = l, n.int.map({ $0 % 2 == 0 }) == true { return Size(u: u, bound: r, relation: relation, kind: .root) }
            if case .power(let u, let n) = l, let n = n.int, n > 0, n % 2 == 0, r.variables.isEmpty {
                var env = Env()
                let value = r.lanes(&env).v[0]
                return Size(u: u, bound: value < 0 ? r : tidy(.root(r, index: Expr(n))), relation: relation)
            }
        }
        return nil
    }

    /// `x^{2} > 9` for `2x^{2}-18 > 0`
    private func isolated(_ left: Expr, _ right: Expr, _ relation: Relation) -> (Expr, Expr, Relation) {
        let terms = left.terms, open = terms.filter { $0.depends(on: x) }
        guard right.variables.isEmpty, open.count == 1, let term = open.first else { return (left, right, relation) }
        let (isNegative, plain) = term.unsigned, inner = plain.factors.filter { $0.depends(on: x) }, factor = Expr.times(plain.factors.filter { !$0.depends(on: x) })
        guard inner.count == 1, factor.variables.isEmpty, terms.count > 1 || factor != .one || isNegative else { return (left, right, relation) }
        var env = Env()
        let isTurned = isNegative != (factor.lanes(&env).v[0] < 0)
        let bound = tidy((right - Expr.total(terms.filter { !$0.depends(on: x) })) / (isNegative ? factor.negated : factor))
        return (inner[0], bound, isTurned ? relation.flipped : relation)
    }

    private func sizes() -> Found? {
        guard let size else { return nil }
        let (u, c, sign) = (size.u, size.bound, size.relation), isInside = sign == .less || sign == .lessOrEqual, low = tidy(c.negated)
        var env = Env()
        if c.variables.isEmpty, c.lanes(&env).v[0] < 0 {
            guard gap.missing.isEmpty != gap.extra.isEmpty else { return nil }
            // x^{2} > 9 for x^{2}+9 > 0
            if !isSolved, let found = slip() { return found }
            let what = size.kind.rawValue + " is never negative, so ", name = Expr.variable(x).inline
            return Found(mistake: Mistake(size.kind == .absolute ? .absoluteValue : .inequalityRegion, what + (isInside ? "nothing can fit the line above." : size.kind == .root ? "every \(name) for which the root exists fits the line above." : "every \(name) fits the line above."), weight: 8))
        }
        if size.kind == .root { return nil }
        // (x-3)^{2} \leq 0
        if c.isZero, isInside {
            return Found(mistake: Mistake(size.kind == .absolute ? .absoluteValue : .inequalityRegion, size.kind.rawValue + " is never negative, so " + (sign == .less ? "nothing can fit the line above." : "it can only be $0$ here."), weight: 8), right: isSolved || sign == .less ? nil : Chain(u, .equal, .zero).latex)
        }
        let upper = Claim.chain(Chain(u, sign, c)), lower = Claim.chain(Chain(u, sign.flipped, low))
        let kind: MistakeKind = size.isSquare ? .missingPlusMinus : .absoluteValue, (a, b) = (size.isSquare ? "a^{2}" : "|a|", size.isSquare ? "c^{2}" : "c"), s = sign.rawValue, t = sign.flipped.rawValue
        let rule = isInside ? "$\(a)\(s) \(b)$ means $-c\(s) a\(s) c$" : "$\(a)\(s) \(b)$ means $a\(s) c$ or $a\(t) -c$"
        let right = isSolved ? nil : isInside ? Chain([Side(low), Side(u), Side(c)], [sign, sign]).latex : [Chain(u, sign, c), Chain(u, sign.flipped, low)].map(\.latex).joined(separator: "\\text{ or }")
        func found(_ hint: String, _ kind: MistakeKind, isPartial: Bool = false) -> Found { Found(mistake: Mistake(kind, hint, weight: 8), isPartial: isPartial, right: right) }
        if isInside, let ends = new.chain, ends.exprs.count == 3, compare(old, .chain(Chain(ends.sides.reversed(), ends.relations.reversed()))) {
            return found("\(rule). The smaller number comes first.", .inequalityRegion)
        }
        /// Also with `\leq` for `<`.
        func isLike(_ claim: Claim) -> Bool { compare(new, claim) || compare(new, Self.withOtherEnds(claim)) }
        if isInside {
            if isLike(upper) || compare(new, .chain(Chain(u, sign, .product([.plusMinus, c])))) { return found("\(rule). The lower bound is missing here.", kind) }
            if isLike(lower) { return found("\(rule). The upper bound is missing here.", kind) }
            if isLike(.any([.chain(Chain(u, sign.flipped, c)), .chain(Chain(u, sign, low))])) {
                return found("\(rule): the values in between, not those outside.", .inequalityRegion)
            }
            return nil
        }
        if !gap.shared.isEmpty, compare(new, upper) || compare(new, lower) { return found("\(rule). The second part is missing here.", kind, isPartial: true) }
        if compare(new, .chain(Chain(u, sign, low))) || compare(new, .any([upper, .chain(Chain(u, sign, low))])) { return found("\(rule): for the negative value the sign turns around.", kind) }
        if isLike(.any([upper, .chain(Chain(u, sign.flipped, c))])) { return found("\(rule): the second bound has a minus sign.", kind) }
        if isLike(.chain(Chain([Side(low), Side(u), Side(c)], [sign.flipped, sign.flipped]))) {
            return found("\(rule): the values outside, not those in between.", .inequalityRegion)
        }
        return nil
    }

    // MARK: Slips in the step

    /// `(x-2)(x-3) > 0 \to x > 2 \text{ or } x > 3`: each factor on its own.
    private func factorwise() -> Found? {
        guard let chain else { return nil }
        guard chain.exprs[1].isZero || chain.exprs[0].isZero else {
            // x(x+6) < -5 \to x < -5 \text{ or } x+6 < -5
            let factors = chain.exprs[0].factors, right = chain.exprs[1], sign = chain.relations[0]
            guard factors.count == 2, factors.allSatisfy({ $0.depends(on: x) }), right.variables.isEmpty else { return nil }
            let parts = factors.map { Claim.chain(Chain($0, sign, right)) }
            guard (parts + [.any(parts), .all(parts)]).contains(where: { compare(new, $0) }) else { return nil }
            return Found(mistake: Mistake(.zeroProduct, "Looking at each factor on its own only works if the other side is $0$. Bring \(right.inline) to the left side first.", weight: 8))
        }
        // x-4 > 0 for x(x-4) > 0 was divided, not split up.
        if new.chain != nil, !isSolved, let divided = unknownFactor() { return divided }
        let isLeft = chain.exprs[1].isZero, whole = isLeft ? chain.exprs[0] : chain.exprs[1], sign = isLeft ? chain.relations[0] : chain.relations[0].flipped
        func parts(_ e: Expr) -> [Expr] {
            if case .quotient(let a, let b) = e { return parts(a) + parts(b) }
            return e.factors.filter { $0.depends(on: x) }
        }
        var product = whole, factors = parts(whole)
        if factors.count == 1, let e = algebra.form(whole).flatMap(algebra.factored) { (product, factors) = (e, parts(e)) }
        guard factors.count == 2, !product.unsigned.isNegative else { return nil }
        let signs = factors.map { Claim.chain(Chain($0, sign, .zero)) }, isPositive = sign == .greater || sign == .greaterOrEqual
        let isFraction: Bool = { if case .quotient = product { return true } else { return false } }(), (both, what) = isFraction ? ("the numerator and the denominator", "the fraction") : ("both factors", "the product \(product.inline)")
        func found(_ hint: String, isPartial: Bool = false) -> Found { Found(mistake: Mistake(.inequalityRegion, hint, weight: 8), isPartial: isPartial) }
        if !gap.shared.isEmpty || !gap.extra.isEmpty, compare(new, .all(signs)) {
            return isPositive ? found("This is only the case where \(both) are positive. If both are negative, \(what) is positive as well.", isPartial: true) : found("If \(both) are negative, \(what) is positive. One has to be positive and the other negative.")
        }
        if isPositive, compare(new, .all(factors.map { .chain(Chain($0, sign.flipped, .zero)) })) { return found("This is only the case where \(both) are negative. If both are positive, \(what) is positive as well.", isPartial: true) }
        guard compare(new, .any(signs)) else { return nil }
        return found(isPositive ? "\(what.prefix(1).uppercased() + what.dropFirst()) is positive only if \(both) have the same sign. One positive \(isFraction ? "part" : "factor") is not enough." : "\(what.prefix(1).uppercased() + what.dropFirst()) is negative only if \(both) have different signs. One negative \(isFraction ? "part" : "factor") is not enough.")
    }

    /// `\frac{1}{x} > 2 \to 1 > 2x`, `x^{2} > 3x \to x > 3`
    private func unknownFactor() -> Found? {
        guard let chain else { return nil }
        let (l, r, relation) = (chain.exprs[0], chain.exprs[1], chain.relations[0])
        func isSame(_ a: Expr, _ b: Expr) -> Bool { compare(new, .chain(Chain(a, relation, b))) || compare(new, .chain(Chain(a, relation.flipped, b))) }
        // The student has said which sign it has.
        func known(_ d: Expr, _ what: String) -> Found? {
            guard let part = given.first?.chain else { return nil }
            func holds(_ relation: Relation) -> Bool { region.compare(.chain(part), .all([.chain(part), .chain(Chain(d, relation, .zero))]))?.isEqual == true }
            guard let isPositive = holds(.greater) ? true : holds(.less) ? false : nil else { return nil }
            return Found(mistake: Mistake(.inequalityFlip, "For $\(part.latex)$ you \(what) \(d.inline), which is \(isPositive ? "positive: the sign stays as it is" : "negative: the sign has to turn around").", weight: 8))
        }
        let warning = "is only allowed if you know its sign. Where it is negative, the inequality sign turns around, so look at both cases."
        let bottoms = (old.requirements(on: x) ?? []).compactMap(\.denominator)
        for d in bottoms.prefix(3) where isSame(tidy(l * d), tidy(r * d)) { return known(d, "multiply by") ?? Found(mistake: Mistake(.inequalityFlip, "Multiplying by \(d.inline) \(warning)", weight: 7)) }
        if bottoms.count == 2, isSame(tidy(l * bottoms[0] * bottoms[1]), tidy(r * bottoms[0] * bottoms[1])) { return Found(mistake: Mistake(.inequalityFlip, "Multiplying by a term with \(Expr.variable(x).inline) \(warning)", weight: 7)) }
        for f in ([.variable(x)] + l.factors.filter { $0.terms.count > 1 && $0.depends(on: x) }).prefix(3) where l.depends(on: x) && (r.depends(on: x) || r.isZero) {
            let (a, b) = (tidy(l / f), tidy(r / f))
            if a.depends(on: x) || b.depends(on: x), !a.contains(where: { if case .quotient(_, let d) = $0 { return d.depends(on: x) } else { return false } }), !b.contains(where: { if case .quotient(_, let d) = $0 { return d.depends(on: x) } else { return false } }), isSame(a, b) {
                return known(f, "divide by") ?? Found(mistake: Mistake(.inequalityFlip, "Dividing by \(f.inline) \(warning)", weight: 7))
            }
        }
        return nil
    }

    private var isSolved: Bool {
        switch new {
        case .member, .solutionSet: return true
        default: return !new.chains.isEmpty && new.chains.allSatisfy { $0.exprs.allSatisfy { $0.name != nil || $0.variables.isEmpty } }
        }
    }

    /// `x^{2}+2x-3 < 0 \to (x+1)^{2}+4 < 0`
    private func square(_ a: Chain, _ b: Chain) -> Found? {
        func hasSquare(_ chain: Chain) -> Bool { chain.exprs.contains { $0.squareTerm?.base.depends(on: x) == true } }
        guard a.relations == b.relations, hasSquare(b), !hasSquare(a), let found = equations.explain(Chain(a.exprs[0], .equal, a.exprs[1]), .relation(Chain(b.exprs[0], .equal, b.exprs[1]))), found.mistake.kind == .completingSquare else { return nil }
        return Found(mistake: found.mistake, right: found.right.map { Chain($0.sides, a.relations).latex })
    }

    /// `2x < 3-8 \to 2x < 5`: nothing moved, one side was only worked out.
    private func workedOut(_ a: Chain, _ b: Chain) -> Found? {
        guard a.relations == b.relations, case let (was, now) = (a.exprs[1], b.exprs[1]), was.variables.isEmpty, let left = algebra.form(a.exprs[0]), left == algebra.form(b.exprs[0]) else { return nil }
        let isCopy = was.unsigned.1.children.isEmpty && was.negated == now
        guard let mistake = isCopy ? Mistake(.wrongSign, "The line above has \(was.inline) here, not \(now.inline).", weight: 6) : was.children.isEmpty ? nil : equations.worked(was, now)?.mistake else { return nil }
        return Found(mistake: mistake, right: Chain(b.exprs[0], b.relations[0], tidy(was)).latex)
    }

    /// `\frac{2x-1}{x+3} < 1 \to \frac{2x-1}{x+3}-2 < 0`
    private func broughtOver(_ a: Chain, _ b: Chain) -> Found? {
        let terms = b.exprs[0].terms, was = tidy(a.exprs[1])
        guard a.relations == b.relations, b.exprs[1].isZero, !was.isZero, was.variables.isEmpty, terms.count > 1, let last = terms.last, last.variables.isEmpty, algebra.form(.sum(terms.dropLast())) == algebra.form(a.exprs[0]), case let now = tidy(last.negated), now != was, now != tidy(was.negated) else { return nil }
        return Found(mistake: Mistake(.coefficient, "The line above has \(a.exprs[1].inline) on the right side, not \(now.inline).", weight: 7), right: Chain(.sum(terms.dropLast() + [was.negated]), b.relations[0], .zero).latex)
    }

    /// Slips that are the same as in an equation, such as a term that changed sides with its sign.
    private func slip(_ least: Int = 3) -> Found? {
        func explained(_ a: Chain, _ target: EquationDiagnosis.Target) -> Found? {
            guard let found = equations.explain(a, target), found.mistake.weight >= least, !isFarFetched(found, a) else { return nil }
            // -3x < -15 \to -3x < 15 is not put right by 3x < 15.
            let right = found.right.flatMap { right in [right, Chain(right.sides, right.relations.map(\.flipped))].first { compare(.chain(a), .all([.chain(a), .chain($0)])) } }
            return Found(mistake: withSign(found.mistake, (right ?? found.right)?.relations.first), right: found.written ?? right?.latex)
        }
        if let chain {
            if let new = new.chain, new.sides.count == 2, new.exprs.count == 2, let found = square(chain, new) ?? workedOut(chain, new) ?? broughtOver(chain, new) ?? explained(chain, .relation(new)) { return found }
            // The ends as solutions of the equation
            guard isSolved, least > 1, let spans = region.spans(new) else { return nil }
            let ends = spans.flatMap { [$0.from, $0.to].compactMap { $0 } }, edges = region.edges(old) ?? []
            guard !ends.isEmpty, ends.count <= 4, ends.count > 1 || new.chain?.sides.count != 2, !ends.allSatisfy({ end in edges.contains { abs($0 - end.value) < 1e-9 } }) else { return nil }
            // x = -7 belongs to \frac{(x-4)(x+4)}{x+7} < 0 as well: there the denominator is zero.
            let open = ends.filter { end in !Self.isExcluded(end.value, old, region) }
            return open.isEmpty ? nil : explained(Self.boundary(of: chain), .values(x, open.map(\.expr))).map { Found(mistake: $0.mistake) }
        }
        if let found = middle() { return found }
        // -5 < 3-2x < 7: one half of it, or one of two parts
        let a = parts(old)
        var b = parts(new)
        guard a.count == b.count, a.count > 1 else { return nil }
        // 9 < -4x < 20 \to -5 < x < -\frac{9}{4} starts with the other half.
        func wrong(_ b: [Chain]) -> [Int] { a.indices.filter { !compare(.chain(a[$0]), .chain(b[$0])) } }
        if a.count == 2, wrong(b.reversed()).count < wrong(b).count { b.reverse() }
        let wrong = wrong(b)
        let found = wrong.prefix(2).compactMap { explained(a[$0], .relation(b[$0])) }
        // The same slip in both halves
        guard let first = found.first, wrong.count == 1 || wrong.count == 2 && found.count == 2 && found[1].mistake.kind == first.mistake.kind else { return nil }
        return Found(mistake: first.mistake)
    }

    /// `-4 < -3x-1 < 1 \to -3 < 3x < 2`: the middle lost its minus sign.
    private func middle() -> Found? {
        guard let a = old.chain, let b = new.chain, a.exprs.count == 3, b.exprs.count == 3, b.sides.count == 3, case let term = b.exprs[1], term.terms.count == 1, a.exprs[1].terms.contains(where: { algebra.form($0) == algebra.form(term.negated) }) else { return nil }
        let right = Chain([b.sides[0], Side(term.negated), b.sides[2]], b.relations)
        return compare(old, .chain(right)) ? Found(mistake: Mistake(.wrongSign, "The line above has \(term.negated.inline), not \(term.inline).", weight: 7), right: right.latex) : nil
    }

    /// The equation for the ends: `\frac{x+3}{x-1} \geq 0` changes its sign at the zeros of `x+3`.
    static func boundary(of chain: Chain) -> Chain {
        if chain.exprs[1].isZero, case .quotient(let top, _) = chain.exprs[0] { return Chain(top, .equal, .zero) }
        return Chain(chain.exprs[0], .equal, chain.exprs[1])
    }

    /// Whether a denominator is zero there.
    static func isExcluded(_ value: Double, _ claim: Claim, _ region: Region) -> Bool {
        claim.requirements(on: region.x)?.contains { $0.denominator.map { abs(region.value($0, at: value)) < 1e-9 } == true } == true
    }

    /// Quotes the right line with its own sign: "here $x > e^{2}$".
    private func withSign(_ mistake: Mistake, _ sign: Relation?) -> Mistake {
        guard let sign, sign.isInequality, let start = mistake.hint.range(of: ", here $"), let end = mistake.hint[start.upperBound...].firstIndex(of: "$"), let equals = mistake.hint[start.upperBound..<end].range(of: "=") else { return mistake }
        var result = mistake
        result.hint.replaceSubrange(equals, with: sign.rawValue.hasPrefix("\\") ? sign.rawValue + " " : sign.rawValue)
        return result
    }

    /// Single inequalities that make up a line.
    private func parts(_ claim: Claim) -> [Chain] {
        claim.chains.flatMap { chain in zip(chain.sides, zip(chain.sides.dropFirst(), chain.relations)).compactMap { a, rest in a == nil || rest.0 == nil || !rest.1.isInequality ? nil : Chain([a, rest.0], [rest.1]) } }
    }

    private func arithmetic() -> Found? { slip(1) }

    /// Whether a reason only fits by chance: "divide every term by 2" for `2x-6 \geq -x+6 \to x \geq 6`, or a fraction that is cancelled where there is none.
    private func isFarFetched(_ found: EquationDiagnosis.Found, _ old: Chain) -> Bool {
        switch found.mistake.kind {
        case .partOfSideDivided:
            guard let line = new.chain, line.exprs.count == 2 else { return false }
            let terms = [old, line].map { $0.exprs.flatMap(\.terms).compactMap(algebra.form).filter { !$0.isZero } }
            return terms[0].count != terms[1].count || !terms[1].contains { part in
                !terms[0].contains(part) && terms[0].contains { (try? algebra.divide($0, part))?.constant.map { abs($0.double) > 1 } == true }
            }
        case .illegalCancel where !old.exprs.allSatisfy({ $0.depends(on: x) }): return false
        case .illegalCancel, .fractionScaling: return !old.exprs.contains { $0.contains { (e: Expr) in if case .quotient = e { return true } else { return false } } }
        default: return false
        }
    }

    /// `x \geq \frac{7}{5}` for `-3x \leq -7`, and `1 \leq x \leq \frac{7}{3}` for `-7 \leq -3x \leq -4`
    private func divided() -> Found? {
        guard let a = old.chain, let b = new.chain, a.exprs.count == b.exprs.count, a.sides.count == a.exprs.count, b.sides.count == a.sides.count, let i = a.exprs.firstIndex(where: { $0.depends(on: x) }), let j = b.exprs.firstIndex(where: { $0.name == x }),
              let f = algebra.form(a.exprs[i]), f.isPolynomial, case let all = f.top.coefficients(in: algebra.atom(.variable(x))), all.count == 2, all[0].isZero, let c = all[1].constant, !c.isOne else { return nil }
        var tops = a.exprs.enumerated().filter { $0.offset != i }.map(\.element), ends = b.exprs.enumerated().filter { $0.offset != j }.map(\.element)
        guard (tops + ends).allSatisfy({ $0.variables.isEmpty }) else { return nil }
        if tops.count > 1, c.isNegative { tops.reverse() }
        let values = tops.map { Expr.quotient($0, algebra.number(c)) }, wrong = ends.indices.filter { !Compare.values(values[$0], ends[$0]).isEqual }
        ends = values.map(tidy)
        var fixed = b.sides
        for (k, end) in zip(b.sides.indices.filter({ $0 != j }), ends) { fixed[k] = Side(end) }
        let right = Chain(fixed, b.relations)
        guard wrong.count == 1, compare(old, .chain(right)) else { return nil }
        // \frac{x}{-2} > 3 is multiplied by -2.
        let turned = c.isInteger || a.exprs.contains(where: \.hasDecimals) ? nil : c.inverse
        let value = turned.map { .product([tops[wrong[0]], algebra.number($0)]) } ?? values[wrong[0]], own = b.exprs.enumerated().filter { $0.offset != j }[wrong[0]].element
        let isSign = Compare.values(value.negated, own).isEqual
        return Found(mistake: Mistake(isSign ? .wrongSign : .arithmetic, isSign ? "Check the sign of \(value.inline)." : "Check \(value.inline): it is not \(own.inline).", weight: 4), right: right.latex)
    }

    /// `2x > 3` for `3x+2 > x-1`: the unknown is collected rightly, the numbers are not.
    private func collected() -> Found? {
        guard let chain, let line = new.chain, line.exprs.count == 2, let i = [0, 1].first(where: { !line.exprs[1 - $0].depends(on: x) }) else { return nil }
        func linear(_ e: Expr) -> (slope: Rational, rest: Rational)? {
            guard let f = algebra.form(e), f.isPolynomial, case let all = f.top.coefficients(in: algebra.atom(.variable(x))), all.count < 3, let rest = all[0].constant, let slope = all.count > 1 ? all[1].constant : .zero else { return nil }
            return (slope, rest)
        }
        guard let near = linear(chain.exprs[i]), let far = linear(chain.exprs[1 - i]), let left = linear(line.exprs[i]), let right = linear(line.exprs[1 - i]),
              left.rest.isZero, near.slope - far.slope == left.slope, !near.rest.isZero, !far.rest.isZero, case let value = far.rest - near.rest, value != right.rest, right.rest != far.rest + near.rest else { return nil }
        let sum = Expr.sum([algebra.number(far.rest), algebra.number(-near.rest)])
        var sides = line.sides
        sides[1 - i] = Side(algebra.number(value))
        let fixed = Chain(sides, line.relations)
        return compare(old, .chain(fixed)) ? Found(mistake: Mistake(.arithmetic, "Check \(sum.inline): it is \(algebra.number(value).inline), not \(line.exprs[1 - i].inline).", weight: 3), right: fixed.latex) : nil
    }

    /// `5 < x < 2` or `2 > x > 5` for `2 < x < 5`
    private func unordered() -> Found? {
        guard let chain = new.chain, chain.exprs.count == 3, gap.shared.isEmpty, region.spans(new)?.isEmpty == true else { return nil }
        let right = Claim.chain(Chain(chain.sides.reversed(), chain.relations.reversed()))
        guard compare(old, right) || compare(old, Self.withOtherEnds(right)) else { return nil }
        let (first, last) = (chain.exprs[0].inline, chain.exprs[2].inline), isFalling = chain.relations.contains { [.greater, .greaterOrEqual].contains($0) }
        if isFalling { return Found(mistake: Mistake(.inequalityRegion, "No number is below \(first) and above \(last) at once. Both signs have to point the other way.", weight: 8), right: Self.turned(new).chain?.latex) }
        return Found(mistake: Mistake(.inequalityRegion, "No number is above \(first) and below \(last) at once. The smaller number comes first.", weight: 8), right: right.chain?.latex)
    }

    /// The values outside instead of those between the ends, or the other way round.
    private func insideOut() -> Found? {
        guard let edges = region.edges(old), edges.count > 1, isSolved, !gap.shared.contains(where: { $0.root == nil }), let rest = region.compare(.any([old, new]), .allReals), rest.extra.allSatisfy({ $0.root != nil }), let found = example() else { return nil }
        return Found(mistake: Mistake(.inequalityRegion, found.mistake.hint, weight: 8))
    }

    /// `(x-3)(x+2) < 0 \to -3 < x < 2`: both ends have the wrong sign.
    private func reflected() -> Found? {
        let other = new.map { $0.replacing(x, with: .negative(.variable(x))) }
        guard isSolved, !new.isSet, other != new, let edges = region.edges(new), edges.contains(where: { $0 != 0 }) else { return nil }
        if compare(old, other), let chain = old.chain, chain.sides.count == 3, let middle = chain.sides[1]?.expr, let factor = factor(of: middle), number(factor) < 0 {
            return Found(mistake: Mistake(.inequalityFlip, "Dividing by \(tidy(factor).inline) changes the sign of both ends as well.", weight: 8))
        }
        guard compare(old, other), let chain, chain.exprs[1].isZero else { return nil }
        let brackets = chain.exprs[0].factors, bracket = brackets.first { bracket in bracket.terms.count > 1 && edges.contains { $0 != 0 && abs(region.value(bracket, at: -$0)) < 1e-9 } }
        guard let bracket, let end = edges.first(where: { $0 != 0 && abs(region.value(bracket, at: -$0)) < 1e-9 }) else { return nil }
        let ends = "is zero for $\(x)=\(Difference.text(-end))$, not for $\(x)=\(Difference.text(end))$."
        if brackets.count == 1 { return Found(mistake: Mistake(.inequalityRegion, "\(bracket.inline) \(ends) Check the signs of both ends.", weight: 8)) }
        return Found(mistake: Mistake(.zeroProduct, "The factor \(bracket.inline) \(ends)", weight: 8))
    }

    /// Whether `2x(x-6) > 0` is meant as the factored form of `2x^{2}-8x > 0`, or `\frac{(x-2)^{2}}{x} > 0` as that of `\frac{x^{2}-4}{x} > 0`: the first term and another one are the same.
    static func isFactored(_ old: Claim, _ new: Claim, _ x: String, _ algebra: Algebra) -> Bool {
        guard let a = old.chain, let b = new.chain, a.relations == b.relations, a.exprs.count == 2, b.exprs.count == 2, a.exprs[1].isZero, b.exprs[1].isZero, case let (before, after) = tops(a.exprs[0], b.exprs[0]), before.terms.count > 1, after.terms.count == 1, after.factors.contains(where: { $0.terms.count > 1 }),
              let p = algebra.form(before), let q = algebra.form(after), p.bottom.isOne, q.bottom.isOne else { return false }
        let atom = algebra.atom(.variable(x)), first = p.top.coefficients(in: atom), second = q.top.coefficients(in: atom)
        return first.count == second.count && first.count > 2 && first.last == second.last && zip(first.dropLast(), second.dropLast()).contains { $0 == $1 }
    }

    /// Without the denominator that both have
    static func tops(_ a: Expr, _ b: Expr) -> (Expr, Expr) {
        if case .quotient(let p, let bottom) = a, case .quotient(let q, bottom) = b { return (p, q) }
        return (a, b)
    }

    /// `\frac{3}{x-2}-1 > 0 \to \frac{3-x-2}{x-2} > 0`: one fraction instead of several terms.
    private func overOne() -> Found? {
        guard let a = chain, let b = new.chain, b.exprs.count == 2, a.relations == b.relations, case .quotient(let top, let bottom) = b.exprs[0].unsigned.1, bottom.depends(on: x) else { return nil }
        // \frac{x+1}{x-2} > 1 \to \frac{x+1-x-2}{x-2} > 0
        let isMoved = b.exprs[1].isZero && !a.exprs[1].isZero, left = isMoved ? a.exprs[0] - a.exprs[1] : a.exprs[0]
        guard isMoved || a.exprs[1] == b.exprs[1], left.terms.count > 1 || left.factors.count == 1 && !tidy(top).depends(on: x), let whole = algebra.form(left), !whole.bottom.isOne, case .different(let found?) = Identity(algebra: algebra, budget: equations.budget).compare(left, b.exprs[0]) else { return nil }
        let isRightBottom = algebra.form(.quotient(bottom, algebra.expr(Fraction(whole.bottom))))?.constant != nil
        guard isRightBottom || found.isExplained && found.mistake.weight >= 5 else { return nil }
        var mistake = found.mistake
        mistake.weight = max(mistake.weight, 6)
        // x+1-x+2 for x+1+(-x+2)
        let right = found.right?.map { if case .sum(let all) = $0 { return .total(all.flatMap(\.terms)) } else { return $0 } }
        return Found(mistake: mistake, right: right.map { Chain($0, a.relations[0], b.exprs[1]).latex })
    }

    private func factored() -> Found? {
        guard Self.isFactored(old, new, x, algebra), let old = old.chain, let new = new.chain, let right = algebra.form(old.exprs[0]).flatMap(algebra.factored) else { return nil }
        if let found = slip(), found.mistake.kind == .factoring { return found }
        let (before, after) = Self.tops(old.exprs[0], new.exprs[0]), place = before == old.exprs[0] ? "this" : "the numerator"
        return Found(mistake: Mistake(.factoring, "Multiply out to check: \(place) gives $\(tidy(after).latex)$, not \(before.inline).", weight: 7), right: Chain(right, old.relations[0], .zero).latex)
    }

    // MARK: Without a slip that fits

    /// Some parts are there, others are not.
    private func part() -> Found? {
        guard gap.extra.isEmpty, let all = region.spans(old), let some = region.spans(new), !some.isEmpty, some.allSatisfy(all.contains), let lost = all.first(where: { !some.contains($0) }) else { return nil }
        let value = Self.sample(lost)
        // \frac{x+4}{x-2} \geq 1 for \frac{x+4}{x-2} \geq 0 is no part of a solution.
        guard isSolved else { return Found(mistake: Mistake(.inequalityRegion, "$\(x)=\(Difference.text(value))$ fits the line above, but not this one.", weight: 4)) }
        return Found(mistake: Mistake(.inequalityRegion, "A part is missing: $\(x)=\(Difference.text(value))$ also fits the line above.", weight: 7), isPartial: true)
    }

    /// `[-1, 2]` for `-1 \leq x \leq 1`: one end is another number.
    private func copied() -> Found? {
        guard old.isAnswer, new.isAnswer, let a = region.spans(old), let b = region.spans(new), a.count == b.count else { return nil }
        let pairs = zip(a, b).flatMap { [($0.from, $1.from), ($0.to, $1.to)] }
        let other = pairs.filter { $0?.value != $1?.value }
        guard pairs.count > 1, other.count == 1, let right = other[0].0, let wrong = other[0].1, abs(right.value - wrong.value) > 1e-9 else { return nil }
        // x > \frac{12}{4} still has to be worked out, and x > 1.6 for x > \frac{5}{3} is rounded.
        guard old.exprs.contains(where: { $0.variables.isEmpty && abs(number($0) - right.value) < 1e-9 && tidy($0).latex == $0.latex }) || old.isSet, !new.exprs.contains(where: \.hasDecimals) else { return nil }
        return Found(mistake: Mistake(.coefficient, "The line above has $\(tidy(right.expr).latex)$ here, not $\(tidy(wrong.expr).latex)$.", weight: 5))
    }

    /// An end where the two sides are not equal.
    private func boundary() -> Found? {
        guard isSolved, let chain, let spans = region.spans(new), let edges = region.edges(old) else { return nil }
        for end in spans.flatMap({ [$0.from, $0.to].compactMap { $0 } }) where !edges.contains(where: { abs($0 - end.value) <= 1e-6 * max(1, abs($0)) }) {
            let (p, q) = (region.value(chain.exprs[0], at: end.value), region.value(chain.exprs[1], at: end.value))
            guard p.isFinite, q.isFinite, Difference.text(p) != Difference.text(q) else { continue }
            return Found(mistake: Mistake(.inequalityRegion, "Check the end \(at(end)): both sides of the line above should be equal there, but they are $\(Difference.text(p))$ and $\(Difference.text(q))$.", weight: 5))
        }
        return nil
    }

    /// A value that one line allows and the other does not.
    private func example() -> Found? {
        // Below a solution, a value from that solution says more.
        let isExtra = !gap.extra.isEmpty && !(old.isAnswer && !gap.missing.isEmpty && !new.isAnswer)
        let all = isExtra ? gap.extra : gap.missing
        guard let stretch = all.first(where: { Self.sample($0).rounded() == Self.sample($0) }) ?? all.first else { return nil }
        let value = Self.sample(stretch), at = "$\(x)=\(stretch.root.map { tidy($0.expr).latex } ?? Difference.text(value))$"
        if let chain {
            let (p, q) = (region.value(chain.exprs[0], at: value), region.value(chain.exprs[1], at: value))
            if p.isFinite, q.isFinite {
                let sides = "$\(Difference.text(p))\(chain.relations[0].rawValue) \(Difference.text(q))$"
                return Found(mistake: Mistake(.inequalityRegion, isExtra ? "Try \(at) in the line above: \(sides) is not true, but this line allows it." : "Try \(at) in the line above: \(sides) is true, but this line leaves it out.", weight: 4))
            }
        }
        return Found(mistake: Mistake(.inequalityRegion, isExtra ? "Try \(at): it is allowed here, but it does not fit the line above." : "Try \(at): it fits the line above, but it is not allowed here.", weight: 4))
    }

    /// A round number from the inside of a stretch, zero if possible.
    static func sample(_ stretch: Stretch) -> Double {
        switch stretch {
        case .point(let root): return root.value
        case .open(let a, let b): return sample(a?.value, b?.value)
        }
    }

    static func sample(_ span: Span) -> Double { span.isPoint ? span.from!.value : sample(span.from?.value, span.to?.value) }

    static func sample(_ low: Double?, _ high: Double?) -> Double {
        func fits(_ value: Double) -> Bool { (low.map { value > $0 + 1e-9 } ?? true) && (high.map { value < $0 - 1e-9 } ?? true) }
        if fits(0) { return 0 }
        guard let near = [low, high].compactMap({ $0 }).min(by: { abs($0) < abs($1) }) else { return 0 }
        let isUp = near == low
        for step in [1.0, 0.5, 0.1, 0.01] {
            let value = isUp ? (near / step + 1e-6).rounded(.down) * step + step : (near / step - 1e-6).rounded(.up) * step - step
            if fits(value) { return (value * 100).rounded() / 100 }
        }
        return ((low ?? near) + (high ?? near)) / 2
    }
}
