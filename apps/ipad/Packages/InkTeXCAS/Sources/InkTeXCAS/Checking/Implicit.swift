import Foundation

/// A line with rates of change. Every rate is a letter, named the way the student writes it: `2x+2y\frac{dy}{dx} = 0` is an equation in
/// x, y and `\frac{dy}{dx}`, which is linear in the last one.
struct RateLine: Equatable {
    enum Notation { case fraction, prime, dot, differential }

    var chain: Chain
    /// What everything changes with. `nil` in `2x\,dx+2y\,dy = 0`.
    var x: String?
    /// The letters that have a rate here.
    var names: Set<String> = []
    /// The letter with a second derivative.
    var second: String?
    var notation = Notation.fraction

    /// - Parameter varying: Letters that change with the others wherever `\frac{d}{dx}` stands in front of them.
    init?(_ chain: Chain, latex: String, varying: Set<String>) {
        guard chain.isEquation else { return nil }
        var by = Set<String>(), rates = Set<String>(), differentials = Set<String>(), isOther = false, second: String?
        for e in chain.exprs {
            e.visit { node in
                switch node {
                case .apply(let name, let n, let arguments) where n > 0:
                    guard n < 3, arguments.count == 1, let x = arguments[0].name, x != name else { return isOther = true }
                    by.insert(x)
                    if n == 1 { rates.insert(name) } else { second = second ?? name; isOther = isOther || second != name }
                case .derivative(let a, let x, 1):
                    by.insert(x)
                    // A in \frac{d}{dt}e^{At} is a fixed number or a matrix.
                    rates.formUnion(a.variables.intersection(varying).subtracting([x]).filter { !a.depends(on: x) || $0.first?.isUppercase != true })
                case .variable(let name): if name.count > 1, name.hasPrefix("d") { differentials.insert(String(name.dropFirst())) }
                case .integral, .limit, .series, .evaluated, .matrix, .derivative: isOther = true
                default: break
                }
            }
        }
        guard !isOther, by.isEmpty != differentials.isEmpty, by.count < 2 else { return nil }
        (self.chain, x, self.second) = (chain, by.first, second)
        names = by.isEmpty ? differentials : rates
        notation = by.isEmpty ? .differential : latex.contains("\\dot") || latex.contains("\\ddot") ? .dot : latex.contains("\\prime") || latex.contains("'") ? .prime : .fraction
        guard !names.isEmpty || second != nil, x.map({ !names.contains($0) }) ?? true else { return nil }
        self.chain = map(chain) { plain($0) }
    }

    private func map(_ chain: Chain, _ change: (Expr) -> Expr) -> Chain { Chain(chain.sides.map { $0.map { Side(change($0.expr), latex: $0.latex) } }, chain.relations) }

    /// The letter for the rate of `name`.
    func rate(_ name: String, order: Int = 1) -> String {
        switch notation {
        case .differential: return "d" + name
        case .prime: return "\(name)^{" + String(repeating: "\\prime", count: order) + "}"
        case .dot: return order == 1 ? "\\dot{\(name)}" : "\\ddot{\(name)}"
        case .fraction: return order == 1 ? "\\frac{d\(name)}{d\(x ?? "x")}" : "\\frac{d^{2}\(name)}{d\(x ?? "x")^{2}}"
        }
    }

    private var by: String { x ?? "\\tau" }

    /// `y(x)` as y, `y'` as the letter for its rate.
    func plain(_ e: Expr) -> Expr {
        e.map { node in
            switch node {
            case .apply(let name, let n, let arguments) where arguments == [.variable(by)] && n < 3: return .variable(n == 0 ? name : rate(name, order: n))
            case .derivative(let a, let x, 1) where x == by: return plain(open(a, names).differentiated(by: x))
            default: return node
            }
        }
    }

    /// With letters, and rates, as functions of what they change with.
    func open(_ e: Expr, _ names: Set<String>) -> Expr {
        var values: [String: Expr] = [:]
        for name in names where name != by {
            values[name] = .apply(name, primes: 0, [.variable(by)])
            values[rate(name)] = .apply(name, primes: 1, [.variable(by)])
        }
        return e.replacing(values)
    }

    /// With the rates as derivatives again, for an expression on the page.
    func closed(_ e: Expr) -> Expr { e.replacing(Dictionary(uniqueKeysWithValues: names.map { (rate($0), Expr.apply($0, primes: 1, [.variable(by)])) })) }

    /// The derivative of an equation in which `names` change.
    func derived(_ chain: Chain, _ names: Set<String>) -> Chain { map(chain) { plain(open($0, names).differentiated(by: by)) } }

    /// A hint about functions of x, in the student's letters.
    func worded(_ hint: String, _ names: Set<String>) -> String {
        names.reduce(hint) { text, name in
            let whole = Expr.apply(name, primes: 0, [.variable(by)]).latex, slope = Expr.apply(name, primes: 1, [.variable(by)]).latex
            return text.replacingOccurrences(of: whole, with: name).replacingOccurrences(of: slope, with: rate(name))
        }
    }
}

/// Derivatives of equations, where a letter depends on another one without a formula for it: implicit differentiation, related rates and differentials.
extension Judge {
    private typealias Row = [Lanes]

    /// Judges a line with rates by the equation that was differentiated, or by the line with rates above it.
    mutating func implicit(_ chain: Chain, _ step: Step) -> Finding? {
        if chain.sides.count > 2 { return implicitRow(chain, step) }
        if chain.isEquation, let left = chain.left?.expr, let right = chain.right?.expr, let result = primed(left, right, chain) { return result }
        guard let new = rates(chain, step), !new.chain.exprs.contains(where: \.hasOpenPart) else { return nil }
        let sources = relations(for: new)
        if new.chain.solvedName != nil, new.chain.right?.expr.isZero == true, let rate = chain.left?.expr, !isKnown(rate: rate), let source = sources.first, restsOnOthers(new, source) { return .silent }
        for source in sources {
            guard new.second == nil ? holds(new, source) : holdsTwice(new, source) else { continue }
            return accept(new, chain, source)
        }
        // A value for a rate: \frac{dr}{dt} = 3
        if let name = new.chain.left?.expr.name, new.rates.contains(name), let given = new.chain.right?.expr, given.variables.isEmpty {
            if let result = value(new, chain, sources) { return result }
            guard new.x != nil, new.x != "x", let letter = new.names.first else { return nil }
            state.slopes.facts["\\dot{\(letter)}"] = .init(value: given, line: line)
            // \dot{p} = 0 below \dot{p} = -\frac{\partial H}{\partial q}
            return sources.isEmpty || state.claim?.written.chain?.left == chain.left ? nil : .silent
        }
        if let result = goesOn(new, chain, step) { return result }
        guard new.second != nil || isLinear(new) else {
            guard holdsWithValues(new) else { return ratesMultiplied(new, chain, sources) }
            state.claim = Strand(written: .chain(chain), line: line)
            state.known.append(chain)
            return .correct()
        }
        guard let source = sources.first, isAbout(chain, source) else { return nil }
        if let result = putIn(new, chain, source) { return result }
        return isDirect(source) ? slipped(new, chain, source, step) : nil
    }

    /// `\dot v = 0` below `m\dot v = 0, mv\dot\theta = \lambda`: one part of the line above says it alone.
    func followsFromPart(_ step: Step) -> Bool {
        func hasRate(_ claim: Claim) -> Bool { claim.chain.map { $0.isEquation && $0.exprs.contains(where: \.usesCalculus) } == true }
        guard case .all(let parts)? = state.claim?.written, state.claim?.fault == nil, hasRate(step.claim) else { return false }
        return parts.filter(hasRate).contains { part in
            guard budget.check() else { return false }
            var other = self
            other.state.claim = nil
            _ = other.judge(Step(claim: part))
            return other.judge(step) == .correct()
        }
    }

    /// `y' = \frac{1}{\cos y} = \frac{1}{\sqrt{1-x^{2}}}` for `\sin y = x`: every side is compared with the equation, because the sides are only equal on its curve.
    private mutating func implicitRow(_ chain: Chain, _ step: Step) -> Finding? {
        guard chain.sides.count == chain.exprs.count, chain.relations.allSatisfy({ $0 == .equal }) else { return nil }
        if isRule(chain) { return implicit(Chain([chain.sides[0]] + chain.sides.dropFirst(2), Array(chain.relations.dropFirst())), step) }
        func line(_ i: Int) -> Chain { Chain([chain.sides[0], chain.sides[i]], [.equal]) }
        guard rates(line(1), step) != nil, var result = implicit(line(1), step) else { return nil }
        for i in 2..<chain.sides.count {
            guard let whole = rates(line(i), step) else { return result.rank < 2 ? .silent : result }
            let old = whole.plain(chain.exprs[i - 1]), new = whole.plain(chain.exprs[i]), names = Set((whole.names.union(["y"])).map { whole.rate($0) })
            if relations(for: whole).contains(where: { whole.second == nil ? holds(whole, $0) : holdsTwice(whole, $0) }) {
                if result.rank < 2 { result = .correct(); take(whole, line(i), nil) }
                continue
            }
            let verdict = identity.compare(old, new)
            if verdict.isEqual || isPlaced(old, new) { continue }
            guard result == .correct(), case .different(let found?) = verdict, found.isExplained, new.variables.isSubset(of: old.variables), old.variables.subtracting(new.variables).isSubset(of: names) else { return result.rank < 2 ? .silent : result }
            take(whole, line(i), nil, truth: line(i - 1), fault: self.line)
            result = .wrong(found.mistake, correction: correction(found, old, new))
        }
        return result
    }

    /// `\frac{dA}{dt} = \frac{dA}{dr}\cdot\frac{dr}{dt} = \ldots`: the first link is only the chain rule.
    private func isRule(_ chain: Chain) -> Bool {
        guard case .apply(let y, 1, let by)? = chain.left?.expr, let t = by.first?.name else { return false }
        return chain.exprs[1].contains {
            if case .apply(y, 1, let inner) = $0, let u = inner.first?.name { return u != t } else { return false }
        }
    }

    /// `2\pi\cdot 5\cdot 2` for `2\pi r\frac{dr}{dt}`: a number for every letter, the one on the page where it is known.
    private func isPlaced(_ old: Expr, _ new: Expr) -> Bool {
        guard let values = old.values(in: new) else { return false }
        let place = state.slopes.place.map { ["x": $0[0], "y": $0[1]] } ?? [:]
        return values.allSatisfy { name, value in (place[name] ?? known(name)).map { Compare.values($0, value).isEqual } ?? true }
    }

    func rates(_ chain: Chain, _ step: Step) -> RateLine? {
        guard chain.isEquation else { return nil }
        var varying: Set<String> = ["y"]
        let above = [state.claim?.written.chain, state.slopes.source].compactMap { $0 }
        for old in above { varying.formUnion(old.variables.filter { !Self.constants.contains($0) }) }
        let line = RateLine(chain, latex: step.latex, varying: varying)
        // y' = 6u^{2} after y = (2x-1)^{3} means an inner u, not that everything changes with u.
        if let line, line.notation == .prime, let by = line.x, !["x", "t"].contains(by), state.scope.values[by] == nil, !above.isEmpty, !(above + state.known).contains(where: { $0.variables.contains(by) }) { return nil }
        return line
    }

    /// `\dot{A} = 0` for `A = \pi r^{2}` is only true if r does not change, and the page does not say so.
    private func restsOnOthers(_ new: RateLine, _ source: Chain) -> Bool {
        let moving = new.names.union(new.second.map { [$0] } ?? [])
        guard moving.count == 1, let x = new.x, !source.variables.contains(x) else { return false }
        return !source.variables.subtracting(moving).isSubset(of: Self.constants)
    }

    /// `m\dot v = 0` stands above `\dot v = 0`.
    private func isKnown(rate: Expr) -> Bool {
        ((state.claim?.written.exprs ?? []) + state.known.flatMap(\.exprs)).contains { $0.contains { $0 == rate } }
    }

    /// Letters that rarely change.
    static let constants: Set<String> = ["a", "b", "c", "C", "g", "k", "K", "m", "n", "G", "R", "\\lambda", "\\mu", "\\rho", "\\omega"]

    /// Equations on the page that contain every letter with a rate, the latest first.
    private func relations(for new: RateLine) -> [Chain] {
        let names = new.names.union(new.second.map { [$0] } ?? [])
        var all = [state.claim?.written.chain, state.slopes.source].compactMap { $0 } + state.known.reversed()
        for name in names.sorted() { if let value = state.scope.values[name] { all.append(Chain(.variable(name), .equal, value)) } }
        var result: [Chain] = []
        // \frac{d}{dt}(m\dot{x}) = -kx is no curve.
        for chain in all where chain.isEquation && result.count < 5 && !chain.exprs.contains(where: { $0.contains(where: \.isRateOfRate) }) {
            let plain = Chain(chain.sides.map { $0.map { Side(new.plain($0.expr), latex: $0.latex) } }, chain.relations)
            let letters = plain.variables
            guard letters.isSuperset(of: names), letters.count > 1, letters.isDisjoint(with: new.rates), !plain.exprs.contains(where: \.usesCalculus), !plain.exprs.contains(where: \.hasOpenPart), !plain.exprs.contains(where: \.hasMatrix), !plain.exprs.contains(where: \.hasPlusMinus), !plain.exprs.contains(where: \.isComplex), !result.contains(plain) else { continue }
            result.append(plain)
        }
        return result
    }

    /// Values on the page: `r = 5`, `\frac{dr}{dt} = 3`.
    private func facts(_ new: RateLine, since first: Int = 0) -> [String: Expr] {
        var result: [String: Expr] = [:]
        if new.x == "x", let place = state.slopes.place { (result["x"], result["y"]) = (place[0], place[1]) }
        for (name, fact) in state.slopes.facts where fact.line >= first {
            if !name.hasPrefix("\\dot{") { result[name] = fact.value } else if new.x != nil { result[new.rate(String(name.dropFirst(5).dropLast()))] = fact.value }
        }
        return result
    }

    // MARK: Whether a line is true

    /// What stands at each rate, and the rest, at eight points. `nil` if the line is not linear in the rates.
    private func row(_ chain: Chain, _ rates: [String], _ env: Env) -> Row? {
        let residual = chain.exprs[0] - chain.exprs[1]
        func value(_ point: (Int) -> Double) -> Lanes {
            var env = env
            for (i, name) in rates.enumerated() { env.set(name, Lanes(point(i))) }
            return residual.lanes(&env)
        }
        // Not at zero, where 1/y' has no value.
        let start = value { _ in 1 }, steps = rates.indices.map { k in value { $0 == k ? 2 : 1 } + -start }
        let far = value { Double($0) + 3 }
        var rest = start, expected = start
        for (i, step) in steps.enumerated() {
            rest = rest + -step
            expected = expected + step * Lanes(Double(i) + 2)
        }
        for i in 0..<8 where far.v[i].isFinite && expected.v[i].isFinite {
            guard abs(far.v[i] - expected.v[i]) <= 1e-7 * (abs(far.v[i]) + abs(start.v[i]) + 1e-3) else { return nil }
        }
        return steps + [rest]
    }

    /// Whether two lines say the same about the rates: their rows are multiples of each other.
    private func isSame(_ a: Row, _ b: Row, needsAll: Bool = true, until end: Int = 8) -> Bool {
        var same = 0
        for i in 0..<end {
            let p = a.map { $0.v[i] }, q = b.map { $0.v[i] }
            guard p.allSatisfy(\.isFinite), q.allSatisfy(\.isFinite) else { continue }
            let (m, n) = (p.map(abs).max()!, q.map(abs).max()!)
            guard m > 1e-9 else { continue }
            guard n > 1e-9 else { return false }
            let isEqual = p.indices.allSatisfy { j in p.indices.allSatisfy { k in k <= j || abs(p[j] * q[k] - p[k] * q[j]) <= 1e-7 * m * n } }
            if isEqual { same += 1 } else if needsAll { return false }
        }
        return same >= (needsAll ? 3 : 1)
    }

    /// Eight points that satisfy an equation. Where it has several solutions, the first four points are on the usual branch.
    private func points(on relation: Chain?, _ names: Set<String>, in regions: [Env.Region] = [.near, .small, .both]) -> Env? {
        guard let relation, !relation.variables.isEmpty else { return Env.sample(names.sorted(), in: .near) }
        let letters = relation.variables, (l, r) = (relation.exprs[0], relation.exprs[1])
        let order = [relation.solvedName].compactMap { $0 } + ["y"].filter(letters.contains) + letters.sorted().reversed()
        for region in regions {
            let start = Env.sample(names.union(letters).sorted(), in: region)
            for name in order.prefix(3) {
                var env = start, values = Eight(repeating: .nan), count = 0
                if name == relation.solvedName { values = r.lanes(&env).v } else {
                    for i in 0..<4 {
                        guard let roots = Solver.numericRoots(l, r, for: name, start.lane(i))?.sorted(by: { (abs($0), -$0) < (abs($1) - 1e-9, -$1) }), let first = roots.first(where: { $0 > 0 }) ?? roots.first, let last = roots.last(where: { $0 != first }) ?? roots.last else { continue }
                        (values[i], values[i + 4]) = (first, last)
                    }
                    // The other letters are the same for both roots.
                    for other in names.union(letters) where other != name {
                        guard var lanes = env[other] else { continue }
                        for i in 0..<4 { lanes.v[i + 4] = lanes.v[i] }
                        env.set(other, lanes)
                    }
                }
                for i in 0..<8 where values[i].isFinite { count += 1 }
                guard count >= 3 else { continue }
                env.set(name, Lanes(v: values, e: .zero))
                return env
            }
        }
        return nil
    }

    /// Whether a line with rates is true wherever the equation is.
    private func holds(_ new: RateLine, _ source: Chain) -> Bool {
        let right = new.derived(source, new.names)
        guard !right.exprs.contains(where: \.isUndefined) else { return false }
        if !restsOnOthers(new, source), says(new.chain, right, new.names.map { new.rate($0) }, on: source) { return true }
        let known = facts(new).filter { source.variables.contains(new.name(of: $0.key) ?? $0.key) }
        guard !known.isEmpty else { return false }
        // With the values put in: 12\cdot 2+16\frac{dy}{dt} = 0
        let left = new.names.map { new.rate($0) }.filter { known[$0] == nil }
        guard !left.isEmpty else { return false }
        func put(_ chain: Chain) -> Chain { chain.replacing(known) }
        let moving = new.names.union(known.keys.compactMap(new.name(of:)))
        // In \dot{P} = 2\dot{x}+2\dot{y} the P moves as well, and nothing says how fast.
        if let above = state.slopes.rates?.written, let line = rates(above, Step(claim: .chain(above))), !line.names.isSubset(of: moving) { return false }
        let whole = new.derived(source, moving)
        return says(put(new.chain), put(whole), left, on: put(source), needsAll: false)
    }

    private func says(_ new: Chain, _ right: Chain, _ rates: [String], on source: Chain?, needsAll: Bool = true) -> Bool {
        let names = new.variables.union(right.variables).subtracting(rates)
        let random = Env.sample(names.sorted(), in: .near)
        guard let q = row(new, rates, random), let p = row(right, rates, random) else { return false }
        if isSame(p, q) { return true }
        guard let source, !source.variables.isEmpty, new.variables.subtracting(rates).isSubset(of: source.variables.union(right.variables)), let env = points(on: source, names) else { return false }
        guard let a = row(right, rates, env), let b = row(new, rates, env) else { return false }
        if isSame(a, b, needsAll: needsAll) { return true }
        // y' = \frac{1}{\sqrt{1-x^{2}}} for \sin y = x holds where the cosine is positive.
        guard !new.variables.isSuperset(of: source.variables) else { return false }
        if isSame(a, b, until: 4) { return true }
        guard let near = points(on: source, names, in: [.small]), let c = row(right, rates, near), let d = row(new, rates, near) else { return false }
        return isSame(c, d, until: 4)
    }

    /// A second derivative such as `y'' = -\frac{25}{y^{3}}`, from the first one.
    private func holdsTwice(_ new: RateLine, _ source: Chain) -> Bool {
        guard !restsOnOthers(new, source), let name = new.second, let below = first(new, name, source) else { return false }
        return twice(new, name, below, on: source)
    }

    /// The first derivative of an equation.
    private func first(_ new: RateLine, _ name: String, _ source: Chain) -> Chain? {
        let right = new.derived(source, [name])
        return right.exprs.contains(where: \.isUndefined) ? nil : right
    }

    private func twice(_ new: RateLine, _ name: String, _ below: Chain, on source: Chain?) -> Bool {
        let right = new.derived(below, [name]), (slope, top) = (new.rate(name), new.rate(name, order: 2))
        let names = new.chain.variables.union(right.variables).union(below.variables).subtracting([slope, top])
        guard !right.exprs.contains(where: \.isUndefined), var env = points(on: source, names), let line = row(below, [slope], env) else { return false }
        env.set(slope, -line[1] / line[0])
        guard let a = row(right, [top], env), let b = row(new.chain, [top], env) else { return false }
        return isSame(a, b)
    }

    // MARK: Taking the line in

    private mutating func accept(_ new: RateLine, _ chain: Chain, _ source: Chain) -> Finding {
        take(new, chain, source)
        return .correct()
    }

    private mutating func take(_ new: RateLine, _ chain: Chain, _ source: Chain?, truth: Chain? = nil, fault: Int? = nil) {
        state.claim = Strand(written: .chain(chain), truth: truth.map(Claim.chain), fault: fault, line: line)
        state.expression = chain.right.map { Strand(written: $0.expr, truth: nil, fault: fault, line: line) }
        state.slopes.rates = Strand(written: chain, truth: truth, fault: fault, line: line)
        state.slopes.source = source ?? state.slopes.source
        if fault == nil, !state.known.contains(chain) { state.known.append(chain) }
    }

    /// `\frac{dy}{dt} = -\frac{3}{2}` where everything else is known by its value.
    private mutating func value(_ new: RateLine, _ chain: Chain, _ sources: [Chain]) -> Finding? {
        guard let first = state.slopes.rates?.line, let source = state.slopes.source, sources.contains(source), new.x != nil else { return nil }
        let known = facts(new, since: first).filter { $0.key != new.chain.left?.expr.name }
        let right = new.derived(source, source.variables.subtracting([new.x!])).replacing(known), rate = new.chain.left!.expr
        let own = state.slopes.rates.flatMap { above in rates(above.written, Step(claim: .chain(above.written))).map { ($0.renamed(as: new).replacing(known), above.fault) } }
        if let own, own.1 != nil, says(new.chain, own.0, [rate.name!], on: nil) {
            take(new, chain, nil, fault: own.1)
            return .correct(follows: own.1)
        }
        // Only if the values settle it.
        guard right.variables == [rate.name!], !known.isEmpty, !known.values.contains(where: \.hasPlusMinus), let found = value(of: rate.name!, in: right) else { return nil }
        take(new, chain, source, truth: Chain(chain.sides[0]!.expr, .equal, found), fault: line)
        // The fraction for y' is made here and not on the page, so nothing is said about it.
        // 2+2+y'+4y' = 0 as it stands on the page
        var above = right
        if let own, own.1 == nil, own.0.variables == right.variables, own.0.exprs.count == 2, let value = value(of: rate.name!, in: own.0), Compare.values(value, found).isEqual { above = own.0 }
        let slip = equations.explain(above, .relation(new.chain)).flatMap { $0.mistake.weight >= 3 && $0.mistake.kind != .fractionScaling ? $0.mistake : nil }
        let isTurned = new.chain.right.map { Compare.values($0.expr.negated, found).isEqual } == true, again = "Put the values into the derivative again and solve for \(rate.inline)."
        return .wrong(slip ?? Mistake(isTurned ? .wrongSign : .substitution, isTurned ? "The number is right, but the sign is not. " + again : again), correction: rate.latex + "=" + found.latex)
    }

    func value(of name: String, in chain: Chain) -> Expr? {
        guard let f = algebra.form(chain.exprs[0] - chain.exprs[1]) else { return nil }
        let c = f.top.coefficients(in: algebra.atom(.variable(name)))
        guard c.count == 2, let value = try? algebra.divide(Fraction(-c[0]), Fraction(c[1])) else { return nil }
        return DerivativeDiagnosis(algebra: algebra, budget: budget).shaped(algebra.expr(value))
    }

    /// Whether this equation is what the line should come from: it stands right above, or was differentiated there.
    private func isDirect(_ source: Chain) -> Bool {
        if state.slopes.source != nil, state.claim?.written.chain == state.slopes.rates?.written { return true }
        return state.claim?.written.chain.map { $0.exprs.count == 2 && $0.variables == source.variables } == true
    }

    // MARK: From the line above

    /// Rewriting a line with rates, such as solving it for `\frac{dy}{dx}`.
    private mutating func goesOn(_ new: RateLine, _ chain: Chain, _ step: Step) -> Finding? {
        guard new.second == nil, let own = state.slopes.rates, state.claim?.written.chain == own.written || own.line == state.claim?.line, let old = rates(own.written, Step(claim: .chain(own.written))) else { return nil }
        let above = old.renamed(as: new), letters = new.names.map { new.rate($0) }
        guard above.variables.isSuperset(of: letters) else { return nil }
        if own.fault != nil, says(new.chain, above, letters, on: nil) {
            take(new, chain, nil, truth: own.truth, fault: own.fault)
            return .correct(follows: own.fault)
        }
        guard state.slopes.source != nil, new.chain.variables.isSubset(of: above.variables), let name = letters.count == 1 ? letters.first : letters.first(where: { $0 == new.chain.solvedName }), let right = value(of: name, in: above) else { return nil }
        // Curves at right angles have the slope -1/m.
        if letters.count == 1, let value = new.chain.solvedName == name ? new.chain.right?.expr : nil, Compare.values(.product([value, right]), .minusOne).isEqual {
            (state.slopes.source, state.slopes.rates) = (nil, nil)
            return fresh(.chain(chain), Strand(written: .chain(chain), line: line))
        }
        // \dot{V} = -3x^{2} after \dot{V} = x\dot{x} rests on a formula for \dot{x} that stands elsewhere.
        let keepsRates = old.names.isSubset(of: new.names)
        var found = invertedRate(new, above, name, right)
        if found == nil, keepsRates, above.solvedName == name, let old = above.right?.expr, let value = new.chain.right?.expr {
            found = DerivativeDiagnosis(algebra: algebra, budget: budget).rewritten(old, value, isRight: own.fault == nil)?.mistake
        }
        found = found ?? equations.explain(rateLast(above, name), .relation(new.chain)).flatMap { $0.mistake.weight >= 3 ? $0.mistake : nil }
        guard found != nil || new.chain.solvedName == name && keepsRates else {
            let isKnown = old.names.subtracting(new.names).allSatisfy { state.slopes.facts["\\dot{\($0)}"] != nil }
            return keepsRates || isKnown || own.fault != nil || new.chain.solvedName != name ? nil : .silent
        }
        let truth = Chain(chain.sides[0]!.expr, .equal, right), rate = Expr.variable(name)
        take(new, chain, nil, truth: own.truth ?? truth, fault: own.fault ?? line)
        let correction = new.chain.solvedName == name ? rate.latex + "=" + right.latex : nil
        return .wrong(found ?? Mistake(.implicitDerivative, "Solve the line above for \(rate.inline) again: bring the terms with \(rate.inline) to one side, then divide by the factor at it."), correction: correction, follows: own.fault)
    }

    /// `(x+2y)y^{\prime}` for `y^{\prime}(x+2y)`: the hints about equations take the last factor for the unknown one.
    private func rateLast(_ chain: Chain, _ name: String) -> Chain {
        let sides = chain.exprs.map { side in
            side.map { node -> Expr in
                guard case .product(let all) = node, all.last?.name != name, let k = all.firstIndex(where: { $0.name == name }) else { return node }
                return .product(all.enumerated().filter { $0.offset != k }.map(\.element) + [all[k]])
            }
        }
        return Chain(sides[0], .equal, sides[1])
    }

    /// `y^{\prime} = -\frac{y}{x}` for `x+yy^{\prime} = 0`
    private func invertedRate(_ new: RateLine, _ above: Chain, _ name: String, _ right: Expr) -> Mistake? {
        guard new.chain.solvedName == name, let value = new.chain.right?.expr, Compare.values(.product([value, right]), .one).isEqual else { return nil }
        let factors = above.exprs.flatMap(\.terms).filter { $0.depends(on: name) }.map { $0.unsigned.1.replacing(name, with: .one).neat }
        guard factors.count == 1, let factor = factors.first, !factor.isOne else { return Mistake(.wrongInverse, "The fraction is upside down: the factor at \(Expr.variable(name).inline) goes below.", weight: 5) }
        return Mistake(.wrongInverse, "The fraction is upside down: divide by the factor at \(Expr.variable(name).inline), which is \(factor.inline).", weight: 5)
    }

    /// `2\cdot 3+2\cdot 4y' = 0` below `2x+2yy' = 0`, without a line that names the point: right if it lies on the curve. Without a match, the numbers may belong to any point.
    private mutating func putIn(_ new: RateLine, _ chain: Chain, _ source: Chain) -> Finding? {
        guard new.second == nil, let own = state.slopes.rates, new.chain.variables.isSubset(of: new.rates), !new.derived(source, new.names).variables.isSubset(of: new.rates) else { return nil }
        // r = 2 may stand between the two lines.
        let isValue = state.claim?.written.chains.allSatisfy { $0.solvedName != nil && $0.right?.expr.variables.isEmpty == true } == true
        guard isDirect(source) || isValue && state.slopes.source == source else { return nil }
        let known = facts(new), isKnown = known.count > 1 && source.variables.isSubset(of: known.keys)
        guard let above = rates(own.written, Step(claim: .chain(own.written)))?.renamed(as: new),
              let values = (above.exprs[0] - above.exprs[1]).values(in: new.chain.exprs[0] - new.chain.exprs[1], open: new.rates) else {
            if isKnown || !isDirect(source) { return nil }
            // 6+8y' = 0 goes on in the next line.
            take(new, chain, source)
            return .silent
        }
        let point = source.replacing(values), isOther = values.contains { name, value in known[name].map { !Compare.values($0, value).isEqual } ?? false }
        if point.variables.isEmpty, !Compare.values(point.exprs[0], point.exprs[1]).isEqual || isOther { return isKnown ? nil : .silent }
        guard !isOther else { return own.fault == nil ? slippedInValues(new, chain, source) ?? .silent : .silent }
        take(new, chain, source, truth: own.truth?.replacing(values), fault: own.fault)
        for (name, value) in values { state.slopes.facts[new.name(of: name).map { "\\dot{\($0)}" } ?? name] = .init(value: value, line: line) }
        if let x = values["x"], let y = values["y"] { state.slopes.place = [x, y] }
        return .correct(follows: own.fault)
    }

    // MARK: Slips in differentiating an equation

    private func isLinear(_ new: RateLine) -> Bool {
        let rates = new.rates.sorted()
        return row(new.chain, rates, Env.sample(new.chain.variables.subtracting(rates).sorted(), in: .near)) != nil
    }

    /// `A' = x'y'` for `A = xy`
    private mutating func ratesMultiplied(_ new: RateLine, _ chain: Chain, _ sources: [Chain]) -> Finding? {
        guard new.second == nil, let x = new.x, let source = sources.first, isDirect(source), let name = source.solvedName, new.chain.solvedName == new.rate(name), let body = source.right?.expr, let written = new.chain.right?.expr else { return nil }
        let letters = body.variables.subtracting(Self.constants).subtracting([x]), open = new.open(body, letters)
        for (wrong, mistake) in open.misdifferentiated(by: x) where mistake.kind == .productRule && budget.check() {
            guard Compare.values(new.plain(wrong), written).isEqual else { continue }
            let right = new.derived(source, letters.union([name]))
            take(new, chain, source, truth: right, fault: line)
            return .wrong(Mistake(.productRule, new.worded(mistake.hint, letters), weight: mistake.weight), correction: right.exprs.map { DerivativeDiagnosis(algebra: algebra, budget: budget).opened($0).latex }.joined(separator: "="))
        }
        return nil
    }

    /// `\dot{z}^{2} = R^{2}\dot{\theta}^{2}\sin^{2}\theta` with `z = R\cos\theta`
    private func holdsWithValues(_ new: RateLine) -> Bool {
        guard new.second == nil, let x = new.x else { return false }
        var values: [String: Expr] = [:]
        for name in new.names {
            guard let value = state.scope.values[name], !value.depends(on: name), !value.usesCalculus, !value.hasMatrix else { continue }
            values[name] = value
            values[new.rate(name)] = new.plain(new.open(value, new.names).differentiated(by: x))
        }
        guard !values.isEmpty, !values.values.contains(where: \.isUndefined) else { return false }
        let sides = new.chain.exprs.map { $0.replacing(values).replacing(values) }
        return Compare.values(sides[0], sides[1]).isEqual
    }

    /// Whether `\frac{d}{dx}(\ldots)` in a line stands in front of parts of the equation. In `\frac{d}{dr}(ru_{r}) = 0` it may be about something else.
    private func isAbout(_ chain: Chain, _ source: Chain) -> Bool {
        func core(_ e: Expr) -> Set<Expr> { Set(e.unsigned.1.factors.filter { !$0.variables.isEmpty }) }
        let parts = source.exprs.flatMap { [$0] + $0.terms }.map(core)
        return !chain.exprs.contains { e in
            e.contains { node in
                guard case .derivative(let a, _, _) = node, a.name == nil, !a.variables.isEmpty else { return false }
                return !parts.contains(core(a)) && !a.terms.allSatisfy { parts.contains(core($0)) }
            }
        }
    }

    private mutating func slipped(_ new: RateLine, _ chain: Chain, _ source: Chain, _ step: Step) -> Finding? {
        // \frac{d|I|}{d\omega} = 0 asks for the highest point.
        if chain.exprs.contains(where: \.isZero), chain.exprs.contains(where: { if case .derivative(.function, _, _) = $0 { return true } else { return false } }) { return nil }
        if let name = new.second { return slippedTwice(new, name, chain, source) }
        if let result = slippedInValues(new, chain, source) { return result }
        // v+xv' = 1+v after y = xv: without y' it is an equation for v, and not the derivative.
        if let name = source.solvedName, !new.names.contains(name), !new.chain.variables.contains(name), source.variables.subtracting(Self.constants).count == 2 || !new.chain.exprs.contains(where: \.isZero) { return nil }
        let all = source.variables.subtracting([new.x ?? ""]), isExplicit = source.solvedName.map { new.chain.left?.expr.name == new.rate($0) } ?? false
        // y' = 2y after y = e^{2x} may be the next equation.
        if new.x != nil, isExplicit, let name = source.solvedName, new.chain.right!.expr.depends(on: name) { return nil }
        guard let (mistake, letters) = slip(new, source, all) ?? (all.isSubset(of: new.names.union(Self.constants)) && new.names.count + (new.x == nil ? 0 : 1) > 1 && new.chain.variables.isSubset(of: source.variables.union(new.rates)) ? (fallback(new, source, new.names), new.names) : nil) else { return nil }
        let right = new.derived(source, letters), diagnosis = DerivativeDiagnosis(algebra: algebra, budget: budget)
        var correction: String?
        if let name = new.chain.solvedName, new.rates.contains(name), !isExplicit { correction = value(of: name, in: right).map { Expr.variable(name).latex + "=" + $0.latex } }
        else { correction = right.exprs.map { diagnosis.opened($0).latex }.joined(separator: "=") }
        take(new, chain, source, truth: right, fault: line)
        return .wrong(mistake, correction: correction)
    }

    /// `2+2+y'+2y' = 0` for `2x+y+xy'+2yy' = 0` at `(1, 2)`
    private mutating func slippedInValues(_ new: RateLine, _ chain: Chain, _ source: Chain) -> Finding? {
        let known = facts(new).filter { source.variables.contains($0.key) }
        guard new.chain.variables.isSubset(of: new.rates), new.chain.solvedName == nil, known.count > 1, known.count == source.variables.count else { return nil }
        let right = new.derived(source, new.names)
        let values = known.sorted { $0.key < $1.key }.map { "$\($0.key)=\($0.value.latex)$" }.joined(separator: " and ")
        take(new, chain, source, truth: right.replacing(known), fault: line)
        return .wrong(Mistake(.substitution, "Put \(values) into the derivative again, term by term.", weight: 4), correction: right.replacing(known).exprs.map(\.neat.latex).joined(separator: "="))
    }

    /// A wrong second derivative, by the first one on the page.
    private mutating func slippedTwice(_ new: RateLine, _ name: String, _ chain: Chain, _ source: Chain) -> Finding? {
        guard let own = state.slopes.rates, own.fault == nil, let above = rates(own.written, Step(claim: .chain(own.written)))?.renamed(as: new), new.chain.solvedName == new.rate(name, order: 2), above.solvedName == new.rate(name), let slope = above.right?.expr else { return nil }
        let open = new.open(slope, [name]), names = new.chain.variables.union(above.variables)
        guard names.isSubset(of: source.variables.union([new.rate(name), new.rate(name, order: 2)])) else { return nil }
        let value = new.chain.right!.expr, x = new.x ?? "x"
        var best: Mistake?
        for (wrong, mistake) in open.misdifferentiated(by: x) where mistake.weight > best?.weight ?? Int.min && budget.check() {
            let wrong = new.plain(wrong)
            guard [wrong, wrong.replacing(new.rate(name), with: slope)].contains(where: { Compare.values($0, value).isEqual }) else { continue }
            best = Mistake(mistake.kind, new.worded(mistake.hint, [name]), weight: mistake.weight)
        }
        let right = DerivativeDiagnosis(algebra: algebra, budget: budget).shaped(new.plain(open.differentiated(by: x)))
        take(new, chain, nil, truth: Chain(chain.sides[0]!.expr, .equal, right), fault: line)
        return .wrong(best ?? Mistake(.implicitDerivative, "Differentiate \(slope.inline) again. Every part with $\(name)$ brings a factor $\(new.rate(name))$."), correction: "\(new.rate(name, order: 2))=\(right.latex)")
    }

    /// The slip that leads from the equation to the line, and which letters change.
    private func slip(_ new: RateLine, _ source: Chain, _ all: Set<String>) -> (Mistake, Set<String>)? {
        let missing = all.subtracting(new.names).subtracting(Self.constants), rates = new.names.map { new.rate($0) }
        let names = new.chain.variables.union(source.variables).union(all.map { new.rate($0) }).subtracting(rates)
        guard let written = row(new.chain, rates, Env.sample(names.sorted(), in: .near)) else { return nil }
        var best: (Mistake, Set<String>)?
        func offer(_ chain: Chain, _ mistake: Mistake, _ letters: Set<String>) {
            guard mistake.weight > best?.0.weight ?? Int.min, budget.check(), !chain.exprs.contains(where: \.isUndefined), chain.variables.isSubset(of: names.union(rates)), let p = row(chain, rates, Env.sample(names.sorted(), in: .near)), isSame(p, written) else { return }
            best = (mistake, letters)
        }
        func forgotten(_ name: String) -> Mistake { self.forgotten(name, new) }
        // A rate left out: once for every term, or in one of them.
        for name in missing.sorted() {
            let letters = new.names.union([name])
            offer(new.derived(source, letters).replacing([new.rate(name): .one]), forgotten(name), letters)
        }
        for letters in [new.names, all] where !letters.isEmpty {
            let right = new.derived(source, letters)
            if letters != new.names, !missing.isEmpty { offer(right.replacing(Dictionary(uniqueKeysWithValues: missing.map { (new.rate($0), Expr.one) })), forgotten(missing.sorted()[0]), letters) }
            for i in 0..<2 {
                let other = right.exprs[1 - i], open = new.open(source.exprs[i], letters)
                func whole(_ e: Expr) -> Chain { i == 0 ? Chain(e, .equal, other) : Chain(other, .equal, e) }
                for (wrong, mistake) in misdifferentiated(open, new, letters) {
                    var mistake = mistake
                    if mistake.kind == .chainRule, let name = letters.sorted().first(where: { mistake.hint.contains("$\(Expr.apply($0, primes: 0, [.variable(new.x ?? "\\tau")]).latex)$") }) { mistake = forgotten(name) } else { mistake.hint = new.worded(mistake.hint, letters) }
                    offer(whole(new.plain(wrong)).replacing(letters == new.names ? [:] : Dictionary(uniqueKeysWithValues: missing.map { (new.rate($0), Expr.one) })), mistake, letters)
                }
                // One rate missing in one term
                let terms = source.exprs[i].terms.map { new.plain(new.open($0, letters).differentiated(by: new.x ?? "\\tau")) }
                for (k, term) in terms.enumerated() {
                    for name in letters.sorted() where term.depends(on: new.rate(name)) {
                        var parts = terms
                        parts[k] = term.replacing(new.rate(name), with: .one)
                        offer(whole(.add(parts)), forgotten(name), letters)
                    }
                    var parts = terms
                    parts[k] = term.negated
                    // mv\dot{v}-mg\dot{h} = 0: it is the minus on the page.
                    let isWritten = new.chain.exprs.flatMap(\.terms).contains { Compare.values($0, term.negated).isEqual }
                    offer(whole(.add(parts)), Mistake(.wrongSign, "Check the sign of the derivative of \(source.exprs[i].terms[k].inline).", weight: isWritten ? 3 : 2), letters)
                }
            }
        }
        return best
    }

    /// `2y` for the derivative of `y^{2}`
    func forgotten(_ name: String, _ line: RateLine) -> Mistake {
        let by = line.x.map { "$\($0)$" }
        let reason = by.map { "$\(name)$ depends on \($0), so the chain rule brings a factor $\(line.rate(name))$ when you differentiate it." } ?? "Differentiating $\(name)$ brings a factor $\(line.rate(name))$."
        return Mistake(.implicitDerivative, reason, weight: 5)
    }

    /// Slips in one side, with the ones that only come up here.
    func misdifferentiated(_ e: Expr, _ new: RateLine, _ letters: Set<String>) -> [(Expr, Mistake)] {
        let x = new.x ?? "\\tau"
        var result = e.misdifferentiated(by: x)
        let terms = e.terms, right = terms.map { $0.differentiated(by: x) }
        for (k, term) in terms.enumerated() where term.unsigned.isNegative && terms.count > 1 {
            // -(y+xy') written as -y+xy'
            let slope = term.unsigned.1.differentiated(by: x)
            guard slope.terms.count == 2 else { continue }
            for i in 0..<2 {
                var parts = right
                parts[k] = .add(slope.terms.enumerated().map { $0.offset == i ? $0.element : $0.element.negated })
                result.append((.add(parts), Mistake(.minusNotDistributed, "The minus in front of \(new.plain(term.unsigned.1).inline) belongs to both parts of the product rule.", weight: 4)))
            }
        }
        return result
    }

    /// Names the term whose derivative does not show up in the line.
    private func fallback(_ new: RateLine, _ source: Chain, _ letters: Set<String>) -> Mistake {
        func pieces(_ e: Expr) -> [Fraction] {
            guard let f = algebra.form(e) else { return [] }
            return f.isPolynomial ? f.top.terms.map { Fraction(Poly($0.key, $0.value)) } : [f]
        }
        let written = new.chain.exprs.flatMap(\.terms).flatMap(pieces)
        if new.chain.solvedName == nil || source.solvedName != nil {
            for term in source.exprs.flatMap(\.terms) where !term.variables.isEmpty {
                let whole = new.derived(Chain(term, .equal, .zero), letters).exprs[0], size = term.unsigned.1.inline
                func isMissing(_ e: Expr) -> Bool { pieces(e).contains { !written.contains($0) && !written.contains(-$0) } }
                guard isMissing(whole) else { continue }
                let rates = letters.sorted().filter(term.depends)
                // Only the part with one of the rates is wrong.
                let wrong = rates.filter { name in isMissing(whole.replacing(Dictionary(uniqueKeysWithValues: rates.filter { $0 != name }.map { (new.rate($0), Expr.zero) }))) }
                if rates.count > 1, wrong.count == 1, let name = wrong.first {
                    return Mistake(.implicitDerivative, "Check the part with $\(new.rate(name))$: differentiate \(size) by $\(name)$ and keep the other letters as they are.", weight: 1)
                }
                return Mistake(.implicitDerivative, "Differentiate \(size) again" + (rates.first.map { ". Every part with $\($0)$ brings a factor $\(new.rate($0))$." } ?? "."), weight: 1)
            }
        }
        let name = letters.sorted()[0]
        return Mistake(.implicitDerivative, "Differentiate both sides again. Every term with $\(name)$ brings a factor $\(new.rate(name))$.")
    }

    // MARK: Without any rate

    /// `2x+2y = 0` after `x^{2}+y^{2} = 25`: the equation was differentiated and the rate forgotten.
    mutating func derivative(_ new: Claim, _ current: Strand<Claim>, _ step: Step) -> Finding? {
        guard case .chain(let chain) = new, chain.isEquation, !chain.exprs.contains(where: \.usesCalculus), chain.variables.isSubset(of: ["x", "y"]), let source = current.written.chain, source.isEquation, source.variables == ["x", "y"], source.solvedName == nil, !source.exprs.contains(where: \.usesCalculus) else { return nil }
        guard let model = RateLine(Chain(.apply("y", primes: 1, [.variable("x")]), .equal, .zero), latex: "", varying: []) else { return nil }
        var best: (mistake: Mistake, right: Chain)?
        let right = model.derived(source, ["y"]), rate = model.rate("y")
        guard right.variables.contains(rate) else { return nil }
        let hint = "$y$ depends on $x$, so the chain rule brings a factor $\(rate)$ when you differentiate it."
        if Solver.isMultiple(right.replacing([rate: .one]), chain) { best = (Mistake(.implicitDerivative, hint), right) }
        for i in 0..<2 where best == nil {
            for (wrong, mistake) in model.open(source.exprs[i], ["y"]).misdifferentiated(by: "x") where mistake.kind == .chainRule && budget.check() {
                let side = model.plain(wrong), other = right.exprs[1 - i]
                guard !side.isUndefined, Solver.isMultiple(i == 0 ? Chain(side, .equal, other) : Chain(other, .equal, side), chain) else { continue }
                best = (Mistake(.implicitDerivative, hint), right)
                break
            }
        }
        guard let best else { return nil }
        state.claim = Strand(written: new, line: line)
        let diagnosis = DerivativeDiagnosis(algebra: algebra, budget: budget)
        return .wrong(best.mistake, correction: best.right.exprs.map { diagnosis.opened($0).latex }.joined(separator: "="))
    }
}

extension RateLine {
    /// The letters for all rates of the line.
    var rates: Set<String> { Set(names.map { rate($0) }).union(second.map { [rate($0, order: 2)] } ?? []) }

    /// `r` for `\frac{dr}{dt}`
    func name(of rate: String) -> String? { rate.hasPrefix("\\frac{d") || rate.hasPrefix("\\dot{") || rate.hasSuffix("^{\\prime}") ? Self.letter(in: rate) : nil }

    private static func letter(in rate: String) -> String? {
        if rate.hasSuffix("^{\\prime}") { return String(rate.dropLast(9)) }
        guard let open = rate.firstIndex(of: "{"), let close = rate.firstIndex(of: "}") else { return nil }
        let inside = rate[rate.index(after: open)..<close]
        return rate.hasPrefix("\\frac{d") ? String(inside.dropFirst()) : String(inside)
    }

    /// The same line with the rates written as in another one.
    func renamed(as other: RateLine) -> Chain {
        chain.replacing(Dictionary(uniqueKeysWithValues: names.map { (rate($0), Expr.variable(other.rate($0))) }))
    }
}
