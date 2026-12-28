import Foundation

/// All values that an expression in one letter can have, as parts of the number line. Only for what can be followed from the inside out: powers, roots, exponentials, sines and polynomials of degree two.
struct ValueRange {
    /// `nil` is infinity.
    struct Part {
        var from: Expr?, to: Expr?
        var hasFrom = false, hasTo = false

        var low: Double { from?.number() ?? -.infinity }
        var high: Double { to?.number() ?? .infinity }
        var turned: Part { Part(from: to.map(\.negated), to: from.map(\.negated), hasFrom: hasTo, hasTo: hasFrom) }

        func map(_ rule: (Expr) -> Expr) -> Part { Part(from: from.map(rule), to: to.map(rule), hasFrom: hasFrom, hasTo: hasTo) }
    }

    let x: String
    let domain: [Part]
    let algebra: Algebra

    static let everything = Part()

    func values(of e: Expr) -> [Part]? {
        func has(_ e: Expr) -> Bool { e.depends(on: x) }
        guard e.variables == [x], !e.usesCalculus, !e.hasUnknownFunction, !e.hasPlusMinus else { return nil }
        switch e {
        case .variable: return domain
        case .negative(let a): return values(of: a).map { $0.map(\.turned) }
        case .sum(let all):
            guard all.filter(has).count == 1, let part = all.first(where: has) else { return polynomial(e) }
            let rest = Expr.total(all.filter { !has($0) })
            return values(of: part).map { $0.map { $0.map { $0 + rest } } }
        case .product(let all):
            guard all.filter(has).count == 1, let part = all.first(where: has) else { return polynomial(e) }
            return values(of: part).flatMap { times(.times(all.filter { !has($0) }), $0) }
        case .quotient(let a, let b):
            if !has(b) { return values(of: a).flatMap { times(.one / b, $0) } }
            if !has(a) { return values(of: b).map(inverse).flatMap { times(a, $0) } }
            return line(a, over: b)
        case .power(let a, let n):
            if !has(n), let whole = n.int, whole != 0 {
                guard let inner = values(of: a) else { return nil }
                let size = abs(whole), powers = size % 2 == 0 ? merged(inner.flatMap(sizes).map { $0.map { .raise($0, Expr(size)) } }) : inner.map { $0.map { .raise($0, Expr(size)) } }
                return whole > 0 ? powers : inverse(powers)
            }
            if !has(n), let half = n.rational, half == Rational(1, 2) { return values(of: .root(a, index: 2)) }
            guard !has(a), let inner = values(of: n), case let base = a.number(), base > 0, base != 1 else { return nil }
            return (base > 1 ? inner : inner.map(\.turned)).map { part in
                let rise: (Expr) -> Expr = { .power(a, base > 1 ? $0 : $0.negated) }
                return Part(from: part.from.map(rise) ?? .zero, to: part.to.map(rise), hasFrom: part.hasFrom, hasTo: part.hasTo)
            }
        case .root(let a, let n):
            guard let index = n.int, index > 1, let inner = values(of: a) else { return nil }
            return (index % 2 == 0 ? inner.compactMap { above($0, isIncluded: true) } : inner).map { $0.map { .root($0, index: n) } }
        case .function(.ln, let a), .log(_, let a):
            guard let inner = values(of: a) else { return nil }
            if case .log(let base, _) = e, has(base) || base.number() <= 1 { return nil }
            return inner.compactMap { above($0, isIncluded: false) }.map { part in
                let rule: (Expr) -> Expr = { u in if case .log(let base, _) = e { return .log(base: base, u) } else { return .function(.ln, u) } }
                return Part(from: part.low == 0 ? nil : part.from.map(rule), to: part.to.map(rule), hasFrom: part.hasFrom, hasTo: part.hasTo)
            }
        case .function(.sin, let a), .function(.cos, let a):
            guard let inner = values(of: a), inner.contains(where: { $0.low == -.infinity || $0.high == .infinity || $0.high - $0.low > 6.2831853 }) else { return nil }
            return [Part(from: .minusOne, to: .one, hasFrom: true, hasTo: true)]
        case .function(.abs, let a): return values(of: a).map { merged($0.flatMap(sizes)) }
        default: return nil
        }
    }

    /// `-2x^{2}+8x-3 = -2(x-2)^{2}+5`, the same with `x^{2}` for `x`, and `x^{3}-3x`, which has every value
    private func polynomial(_ e: Expr) -> [Part]? {
        guard let form = algebra.form(e), form.isPolynomial else { return nil }
        let atom = algebra.atom(.variable(x)), c = form.top.coefficients(in: atom).map { $0.constant.flatMap { k in form.bottom.constant.flatMap { k.divided(by: $0) } } }, n = c.count - 1
        guard n > 0, !c.contains(where: { $0 == nil }), let top = c[n], !top.isZero else { return nil }
        let isWhole = domain.count == 1 && domain[0].from == nil && domain[0].to == nil
        if n % 2 == 1 { return n == 1 ? values(of: Expr(top) * .variable(x) + Expr(c[0]!)) : isWhole ? [Self.everything] : nil }
        guard c.indices.allSatisfy({ [0, n / 2, n].contains($0) || c[$0]!.isZero }), let p = (-c[n / 2]!).divided(by: Rational(2) * top) else { return nil }
        let u: Expr = n == 2 ? .variable(x) : .raise(.variable(x), Expr(n / 2))
        return values(of: Expr(top) * .raise(u - Expr(p), 2) + Expr(c[0]! - top * p * p))
    }

    /// `\frac{2x+1}{x-3} = 2+\frac{7}{x-3}`
    private func line(_ a: Expr, over b: Expr) -> [Part]? {
        func parts(_ e: Expr) -> (Rational, Rational)? {
            guard let k = algebra.form(e.differentiated(by: x))?.constant, let c = algebra.form(e.replacing(x, with: .zero))?.constant else { return nil }
            return (k, c)
        }
        guard let (k, c) = parts(a), let (m, d) = parts(b), !m.isZero, let whole = k.divided(by: m), case let rest = c - whole * d, !rest.isZero else { return nil }
        return values(of: Expr(whole) + Expr(rest) / b)
    }

    // MARK: Parts of the number line

    private func times(_ k: Expr, _ all: [Part]) -> [Part]? {
        let size = k.number()
        guard size.isFinite, size != 0 else { return nil }
        return all.map { size > 0 ? $0.map { k * $0 } : $0.turned.map { k.negated * $0 } }
    }

    /// The part above zero
    private func above(_ part: Part, isIncluded: Bool) -> Part? {
        if part.low > 0 { return part }
        guard part.high > 0 || part.high == 0 && part.hasTo && isIncluded else { return nil }
        return Part(from: .zero, to: part.to, hasFrom: isIncluded && (part.low < 0 || part.hasFrom), hasTo: part.hasTo)
    }

    /// Without the signs: `[-1, 2]` gives `[0, 1]` and `[0, 2]`.
    private func sizes(_ part: Part) -> [Part] { [above(part, isIncluded: true), above(part.turned, isIncluded: true)].compactMap { $0 } }

    /// `\frac{1}{u}` for all of them but zero
    private func inverse(_ all: [Part]) -> [Part] {
        func turn(_ part: Part) -> Part { Part(from: part.to.map { .one / $0 } ?? .zero, to: part.low == 0 ? nil : part.from.map { .one / $0 }, hasFrom: part.hasTo, hasTo: part.hasFrom && part.low != 0) }
        return all.flatMap { part in [above(part.turned, isIncluded: false).map { turn($0).turned }, above(part, isIncluded: false).map(turn)].compactMap { $0 } }
    }

    private func merged(_ all: [Part]) -> [Part] {
        all.sorted { ($0.low, $0.hasFrom ? 0 : 1) < ($1.low, $1.hasFrom ? 0 : 1) }.reduce(into: []) { result, part in
            guard let last = result.last, part.low < last.high || part.low == last.high && (part.hasFrom || last.hasTo) else { return result.append(part) }
            if part.high > last.high || part.high == last.high && part.hasTo { (result[result.count - 1].to, result[result.count - 1].hasTo) = (part.to, part.hasTo) }
        }
    }

    // MARK: As a claim

    static func claim(_ all: [Part], _ y: String) -> Claim {
        let parts = all.map { part -> Claim in
            let y = Expr.variable(y), low = part.from.map { Claim.chain(Chain(y, part.hasFrom ? .greaterOrEqual : .greater, $0)) }, high = part.to.map { Claim.chain(Chain(y, part.hasTo ? .lessOrEqual : .less, $0)) }
            let both = [low, high].compactMap { $0 }
            return both.isEmpty ? .allReals : both.count == 1 ? both[0] : .all(both)
        }
        return parts.count == 1 ? parts[0] : .any(parts)
    }

    /// The numbers between two values, on the page as `[-1, 2]`, `x \geq 3` or `\mathbb{R}\setminus\{1\}`
    static func parts(_ set: SetExpr) -> [Part]? {
        switch set {
        case .reals: return [everything]
        case .interval(let a, let b, let isLeft, let isRight): return [Part(from: a.number() == -.infinity ? nil : a, to: b.number() == .infinity ? nil : b, hasFrom: isLeft, hasTo: isRight)]
        case .without(.reals, .finite(let all)):
            let gaps = all.sorted { $0.number() < $1.number() }
            return zip([nil] + gaps.map(Optional.some), gaps.map(Optional.some) + [nil]).map { Part(from: $0, to: $1) }
        case .union(let all): return all.compactMap(parts).count == all.count ? all.compactMap(parts).flatMap { $0 } : nil
        default: return nil
        }
    }

    static func parts(_ claim: Claim, _ x: String) -> [Part]? {
        switch claim {
        case .solutionSet(let set), .member(_, let set, false):
            if case .builder(let name, let inner) = set { return parts(inner, name) }
            return parts(set)
        case .chain(let chain):
            guard chain.exprs.count == chain.sides.count, chain.exprs.count < 4, let at = chain.exprs.firstIndex(of: .variable(x)), chain.exprs.allSatisfy({ $0 == .variable(x) || $0.variables.isEmpty }) else { return nil }
            if chain.exprs.count == 2, chain.relations[0] == .unequal { return parts(.without(.reals, .finite([chain.exprs[1 - at]]))) }
            guard chain.relations.allSatisfy(\.isInequality), chain.exprs.count == 2 || at == 1 else { return nil }
            var part = Part()
            for i in chain.exprs.indices where i != at {
                let relation = i < at ? chain.relations[i] : chain.relations[at].flipped
                // a < x, or a > x
                if relation == .less || relation == .lessOrEqual { (part.from, part.hasFrom) = (chain.exprs[i], relation == .lessOrEqual) } else { (part.to, part.hasTo) = (chain.exprs[i], relation == .greaterOrEqual) }
            }
            return [part]
        default: return nil
        }
    }
}

extension Judge {
    /// `W = [1, \infty)` for `f(x) = x^{2}+1`
    func valueRange(_ claim: Claim, _ step: Step) -> Finding? {
        if case .all(let all) = claim, all.count == 2, case .member(let first, let set, false) = all[0], let name = first.expr.name, DomainNames.function(of: name) != nil, let result = valueRange(all[1], step, on: ValueRange.parts(set)) {
            var other = self
            let domain = other.judge(all[0], step)
            return result == .silent || domain.rank > 1 ? domain : result
        }
        return valueRange(claim, step, on: nil)
    }

    private func valueRange(_ claim: Claim, _ step: Step, on given: [ValueRange.Part]?) -> Finding? {
        guard case .member(let side, let set, false) = claim, let title = side.expr.name, let name = RangeNames.function(of: title), state.claim?.written.variables.contains(title) != true, set.variables.isEmpty, let (label, f) = subject(name) else { return nil }
        let x = f.parameter, y = "y", written = Claim.solutionSet(set).about(y), region = region(y)
        // D = [0, 3], or -1 \leq x \leq 2 behind the function
        let bounds = given.map { [$0] } ?? (state.limits + state.range).filter { single($0) == x }.compactMap { ValueRange.parts($0, x) }
        let ranges = ([[ValueRange.everything]] + bounds).compactMap { ValueRange(x: x, domain: $0, algebra: algebra).values(of: f.body) }.map { ValueRange.claim($0, y) }
        guard ranges.count == bounds.count + 1, let whole = ranges.last else { return .silent }
        if ranges.contains(where: { region.compare($0, written)?.isEqual == true }) { return .correct() }
        guard let gap = region.compare(whole, written), !gap.isRounded, !gap.isCoarse, let mistake = notInRange(f, label, whole, written, gap, bounds.last) else { return .silent }
        let right = answer(whole, like: written, y).map { side.latex + "=" + ($0.hasPrefix("y\\in") ? String($0.dropFirst(4)).trimmingCharacters(in: .whitespaces) : $0) }
        return .wrong(mistake, correction: right)
    }

    /// The function that the range is about, and how to write its value
    private func subject(_ name: String) -> (String, Scope.Function)? {
        if let f = state.scope.functions[name] { return f.parameters.count == 1 ? (name + "(\(f.parameter))", f) : nil }
        let all = state.scope.functions.filter { $0.value.parameters.count == 1 }
        if name.isEmpty, all.count == 1, let (name, f) = all.first { return (name + "(\(f.parameter))", f) }
        guard all.isEmpty, name.isEmpty || name == "y" || name == "f", let body = state.slopes.curves["y"] ?? state.scope.values["y"], body.variables.count == 1, let x = body.variables.first else { return nil }
        return ("y", .init(parameters: [x], body: body))
    }

    /// A value that is missing, with the place where the function has it, or one that it never has
    private func notInRange(_ f: Scope.Function, _ label: String, _ whole: Claim, _ written: Claim, _ gap: Disagreement, _ domain: [ValueRange.Part]?) -> Mistake? {
        let x = f.parameter, region = region("y"), isTrigonometric = f.body.contains { if case .function(.sin, _) = $0 { return true } else if case .function(.cos, _) = $0 { return true } else { return false } }
        let places: [Expr] = isTrigonometric ? [.zero, .pi / Expr(2), .pi, (.pi / Expr(2)).negated] : [0, 1, -1, 2, -2, 3, -3, 4, 5, -4, 9, 10, -10].map { Expr($0) }
        func mistake(_ hint: String) -> Mistake { Mistake(.domain, hint, weight: 7) }
        for place in places where domain.map({ $0.contains { part in place.number() > part.low && place.number() < part.high || place.number() == part.low && part.hasFrom || place.number() == part.high && part.hasTo } }) ?? true {
            let value = tidy(f.body.replacing(x, with: place)), size = value.number()
            if size.isFinite, value.latex.count < 14, region.holds(whole, at: size), !region.holds(written, at: size) { return mistake("For $\(x)=\(place.latex)$ the value is $\(value.latex)$, which is not in this set.") }
        }
        if let root = gap.missing.first?.root { return mistake("The function does have the value $\(tidy(root.expr).latex)$, so it belongs to the set.") }
        guard gap.missing.isEmpty, let first = gap.extra.first else { return nil }
        if let root = first.root, gap.extra.count == 1 {
            return mistake("$\(label)$ gets as close to $\(tidy(root.expr).latex)$ as you like, but never has this value.")
        }
        guard let value = [0, -1, 1, 2, -2, 3, 5, -5, 10, -10, 100, -100].first(where: { region.holds(written, at: $0) && !region.holds(whole, at: $0) }) ?? gap.extra.lazyCompactMap(\.root).first?.value else { return nil }
        let ends = region.spans(whole), look = ends?.first?.from != nil && ends?.first?.from.map { $0.value > value } == true ? " Look for the lowest value of the function." : ends?.last?.to.map { $0.value < value } == true ? " Look for the highest value of the function." : ""
        return mistake("$\(label)$ never has the value $\(Difference.text(value))$.\(look)")
    }
}
