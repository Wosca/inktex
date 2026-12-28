import Foundation

/// A differential equation for `y` as a function of `x`, and how far its solution has come.
struct Flow: Equatable {
    var x: String
    var y: String
    var order = 1
    /// The equation as it was written last.
    var equation: Chain
    /// `\frac{dy}{dx}` at every point, in the letters x and y, as the student has it now. Only for the first order.
    var slope: Expr?
    /// The same without the slip that was made.
    var truth: Expr?
    var fault: Int?
    /// Letters in the equation that are fixed numbers.
    var parameters: Set<String> = []
    /// `y(0) = 3`
    var starts: [Start] = []
    /// Lines with a constant to be found, such as `y = x^{3}+C`.
    var families: [Family] = []
    /// The letter that integrating `y'' = 6x` to `y' = 3x^{2}+C` brought in.
    var fresh: String?
    /// A name for the constant that the next integration brings in
    var next: String { parameters.contains("C_{1}") ? "C_{2}" : parameters.contains("C") ? "D" : "C" }
    /// The right side of `y' = 3x^{2}+C` and the value of C that was put in.
    var settled: Settled?
    /// The constant as it was found, right or wrong.
    var constant: Strand<Expr>?
    /// There is no equation on the page, only the curves `y = x^{3}+C`.
    var isAdopted = false
    /// The equation is `v' = a` or `s' = v`, which nobody has written.
    var isMotion = false
    /// Another formula for the same slope stood above, such as the equation itself above `\dot{x} = ax_{0}e^{at}`.
    var isSecond = false
    /// `2\cdot 1+3`: the slope at a point that was put in
    var value: Expr?
    /// A solution for order two and more, or the parts `y_{h}` and `y_{p}` for any order.
    var whole: Part?
    var base: Part?
    var extra: Part?
    var varied: Varied?
    /// What a wrong factor makes of the equation.
    var slip: Slip?
    /// The equation that this one was made from: `y'+2y = 6` above `y'+2y = 0`, or the one for y above the one for `u = \frac{y}{x}`.
    var above: [Flow] = []
    var isReduced = false

    struct Settled: Equatable {
        var body: Expr
        var constant: String
        var value: Expr
    }

    struct Slip: Equatable {
        var slope: Expr
        var truth: Expr
        var line: Int
    }

    struct Start: Equatable {
        var name: String
        var order = 0
        var x: Expr
        var y: Expr
    }

    struct Family: Equatable {
        var chain: Chain
        var constant: String
        /// The constant, solved for.
        var formula: Expr?
        /// 1 for `f'(x) = 3x^{2}+C`
        var order = 0
    }
}

/// Differential equations are followed by the slope that a line gives at every point: separating the variables, integrating
/// and solving for y do not change it, whatever happens to the constant.
extension Judge {
    /// Judges a line that belongs to a differential equation; `nil` leaves it to the other rules.
    mutating func flow(_ claim: Claim, _ step: Step) -> Finding? {
        guard state.flow != nil || claim.contains(where: { (e: Expr) in e.isFlowPart }) || claim.variables.contains(where: Expr.isConstantOfIntegration) || !state.starts.isEmpty || claim.contains(where: \.hasUpperEnd) || claim.contains(where: { (e: Expr) in if case .apply = e { return true } else { return false } }) else { return nil }
        if let flow = state.flow, flow.order == 2, let finding = complexRoots(claim) { return finding }
        var chains: [Chain]
        switch claim {
        case .chain(let chain): chains = [chain]
        case .all(let all): chains = all.compactMap(\.chain); if chains.count != all.count || chains.count > 4 { return nil }
        default: return nil
        }
        // t = \sqrt{x}, dx = 2t\,dt belongs to a substitution.
        if chains.count > 1, case let names = chains.compactMap(\.solvedName), chains.contains(where: { chain in names.contains { chain.variables.contains("d" + $0) } }) { return nil }
        chains = chains.map(facing)
        // (e^{2t}x)' for the x that depends on t
        if let flow = state.flow, flow.y == "x", flow.x != "x" {
            chains = chains.map { $0.map { e in e.map { node in if case .derivative(let inner, "x", let n) = node, inner.depends(on: flow.x) { return .derivative(inner, by: flow.x, order: n) } else { return node } } } }
        }
        guard !state.hasMatrixLetters, chains.allSatisfy({ $0.modulus == nil && $0.sides.count > 1 && $0.sides[0] != nil && $0.relations.allSatisfy { $0 == .equal } }) else { return nil }
        // x = 0, y = 3 or x = 0, y' = 3
        if chains.count == 2, let flow = state.flow, let i = chains.firstIndex(where: { $0.solvedName == flow.x }), let a = chains[i].right?.expr, a.variables.isEmpty, chains[1 - i].sides.count == 2, let b = chains[1 - i].right?.expr, b.variables.isEmpty, !b.hasUnknownFunction {
            let left = chains[1 - i].exprs[0], order = left.name == flow.y ? 0 : (1..<3).first { left == .apply(flow.y, primes: $0, [.variable(flow.x)]) }
            if let order {
                state.flow!.starts.append(.init(name: flow.y, order: order, x: a, y: b))
                findConstant()
                return order == 0 ? nil : .silent
            }
        }
        var result: Finding?, isOpen = false
        for chain in chains {
            guard let found = flow(chain, step, isAlone: chains.count == 1) else {
                // A = 5, B = 0: nothing is known about the 5.
                isOpen = isOpen || state.flow?.whole.map { !$0.value.variables.subtracting(state.flow!.parameters).subtracting([state.flow!.x]).isDisjoint(with: chain.variables) } == true
                continue
            }
            result = result.map { .worse($0, found) } ?? found
        }
        return isOpen && result?.isAccepted == true ? .silent : result
    }

    /// `y = 3e^{2x}` for `3e^{2x} = y`, `y'(0) = 2` for `2 = y'(0)` and `C = 3` for `3 = C`
    private func facing(_ chain: Chain) -> Chain {
        func isUnknown(_ e: Expr) -> Bool {
            switch e {
            case .apply(_, _, let arguments): return arguments.count == 1 && (arguments[0].name != nil || arguments[0].variables.isEmpty)
            case .variable(let name): return state.flow.map { flow in name == flow.y || name.hasPrefix(flow.y + "_{") || name == flow.fresh || flow.families.contains { $0.constant == name } } ?? false
            default: return false
            }
        }
        guard chain.sides.count == 2, chain.exprs.count == 2, !isUnknown(chain.exprs[0]), isUnknown(chain.exprs[1]) else { return chain }
        return Chain(chain.sides.reversed(), chain.relations)
    }

    private mutating func flow(_ chain: Chain, _ step: Step, isAlone: Bool) -> Finding? {
        let left = chain.sides[0]!.expr, right = chain.sides[1]!.expr, first = Chain([chain.sides[0], chain.sides[1]], [.equal])
        nameTime(in: first)
        fillIn()
        if let finding = reached(chain) { return finding }
        startAgain(left, right, step)
        if let start = start(left, right) { return begin(start) }
        returnToFlow(above: first)
        if let finding = position(first) { return finding }
        accumulate(first)
        if state.flow == nil, !state.starts.isEmpty, let start = state.starts.first(where: { state.scope.functions[$0.name] != nil }) { adoptFunction(start.name) }
        if right.hasIndefiniteIntegral, chain.sides.count > 2, let last = chain.sides.last!, !last.expr.usesCalculus {
            // f(x) = \int 2x\,dx = x^{2}+C
            let before = state, whole = Chain([chain.sides[0], last], [.equal])
            guard let found = parts(whole) ?? equation(whole, step) ?? solution(whole, step) else { return nil }
            guard state.flow != nil, left.steps > 0 else {
                if !found.isAccepted, self.chain(Chain([chain.sides[1], last], [.equal]), step).isAccepted { state = before }
                return nil
            }
            // e^{2x}y = \int 6e^{2x}\,dx = 3e^{2x}+C
            let link = self.chain(Chain(Array(chain.sides.dropFirst()), Array(chain.relations.dropFirst())), step)
            return link.isAccepted && !found.isAccepted ? nil : .worse(found, link)
        }
        if left.name != nil, right.name != nil, let flow = state.flow, let found = everyConstant(chain, flow) { return found }
        guard let found = varied(first) ?? parts(first) ?? bounded(first) ?? equation(first, step) ?? solution(first, step) ?? characteristic(first) ?? constant(first) else { return nil }
        if isAlone || state.claim == nil {
            state.claim = Strand(written: .chain(first), line: line)
            state.known = [first]
            if case .wrong = found, let truth = characteristicTruth(first) { (state.claim!.truth, state.claim!.fault) = (truth, line) }
        }
        state.expression = Strand(written: right, line: line)
        guard chain.sides.count > 2, found.isAccepted else { return found }
        return .worse(found, self.chain(Chain([nil] + chain.sides.dropFirst(2), Array(chain.relations.dropFirst())), step))
    }

    /// `y = Ce^{2t}` or `y' = -10t+C` after `y' = 2y` or `y'' = -10`, which do not say that y depends on t.
    private mutating func nameTime(in chain: Chain) {
        guard let flow = state.flow, flow.isOpenLetter, !chain.variables.contains("x"), case let open = chain.variables.intersection(Expr.variables).subtracting([flow.y]), case let names = open.isEmpty ? chain.boundLetters.intersection(Expr.variables).subtracting([flow.y]) : open, names.count == 1, let x = names.first, state.scope.values[x] == nil else { return }
        if x == "t" || open.isEmpty ? flow.parameters.contains(x) : !chain.exprs.contains(where: { $0.isCurved(in: x) }) { return }
        func named(_ flow: Flow) -> Flow {
            var flow = flow
            flow.equation = flow.equation.map { $0.replacing("x", with: .variable(x)) }
            flow.x = x
            flow.parameters.remove(x)
            flow.above = flow.above.map { $0.isOpenLetter ? named($0) : $0 }
            return flow
        }
        state.flow = named(flow)
    }

    /// `s' = v` is `s' = 3t^{2}` once `v = 3t^{2}` stands on the page.
    private mutating func fillIn() {
        guard let flow = state.flow, let slope = flow.slope, flow.families.isEmpty, !flow.isAdopted else { return }
        let values = state.scope.values.filter { name, value in name != flow.x && name != flow.y && slope.depends(on: name) && value.depends(on: flow.x) && !value.depends(on: flow.y) && !value.usesCalculus && !value.hasOpenPart && !value.hasMatrix }
        guard !values.isEmpty else { return }
        state.flow!.slope = slope.replacing(values)
        state.flow!.truth = flow.truth?.replacing(values)
        state.flow!.equation = flow.equation.replacing(values)
        state.flow!.parameters = state.flow!.slope!.variables.subtracting([flow.x, flow.y])
    }

    // MARK: Slopes

    /// Replaces y by a letter, so that `y(x)` and `y` are the same, and gives what the derivative of a side is.
    func plain(_ e: Expr, _ x: String, _ y: String) -> Expr {
        e.hasUnknownFunction ? e.replacing(part: .apply(y, primes: 0, [.variable(x)]), with: .variable(y)) : e
    }

    static let prime = Expr.variable("\\upsilon")

    /// The derivative by x along a solution, with `\upsilon` for `y'`. Integrals become what stands under them.
    func derivative(_ e: Expr, _ x: String, _ y: String) -> Expr? {
        var integrals: [(String, Expr)] = []
        let open = e.map { node -> Expr in
            guard case .integral(let a, let z, nil, nil) = node, z == x || z == y else { return node }
            let name = "\\int_{\(integrals.count)}"
            integrals.append((name, z == y ? .multiply([a, Self.prime]) : a))
            return .variable(name)
        }
        let whole = Expr.apply(y, primes: 0, [.variable(x)])
        func back(_ e: Expr) -> Expr { e.replacing(part: .apply(y, primes: 1, [.variable(x)]), with: Self.prime).replacing(part: whole, with: .variable(y)) }
        var parts = [back(open.replacing(y, with: whole).differentiated(by: x))]
        for (name, integrand) in integrals { parts.append(.multiply([open.differentiated(by: name), integrand])) }
        let result = Expr.add(parts)
        return result.isUndefined ? nil : result
    }

    /// Solves an equation in `\upsilon` for it, if that is simple.
    func isolated(_ whole: Expr) -> Expr? {
        func at(_ n: Int) -> Expr { whole.replacing(part: Self.prime, with: Expr(n)) }
        let (a, b, c) = (at(0), at(1), at(2)), factor = Expr.add([b, .negative(a)])
        guard Compare.values(.add([c, a]), .multiply([.two, b])).isEqual, !Compare.values(factor, .zero).isEqual else { return nil }
        let result = Expr.quotient(.negative(a), factor)
        guard let short = algebra.form(result).map({ algebra.factored($0) ?? algebra.expr($0) }) else { return result }
        return short.size(limit: 200) <= result.size(limit: 200) ? short : result
    }

    /// The slope that an equation with `y'`, with dx and dy or with integrals gives.
    func slope(_ chain: Chain, _ x: String, _ y: String) -> Expr? {
        let whole = plain(chain.exprs[0] - chain.exprs[1], x, y), names = whole.variables
        if names.contains("d" + y) || names.contains("d" + x) {
            let rest = whole.replacing(["d" + y: .zero, "d" + x: .zero])
            guard !whole.usesCalculus, Compare.values(rest, .zero).isEqual else { return nil }
            return isolated(whole.replacing(["d" + y: Self.prime, "d" + x: .one]))
        }
        if whole.hasIndefiniteIntegral { return derivative(whole, x, y).flatMap(isolated) }
        var isKnown = true
        let open = whole.map { node -> Expr in
            switch node {
            case .apply(y, 1, [.variable(x)]): return Self.prime
            // \frac{d}{dx}(e^{2x}y)
            case .derivative(let a, x, 1) where !a.depends(on: "\\upsilon"): return derivative(a, x, y) ?? { isKnown = false; return node }()
            case .apply(y, _, _): isKnown = false; return node
            default: return node
            }
        }
        return isKnown && !open.usesCalculus ? isolated(open) : nil
    }

    /// The constant of a line such as `\ln|y| = x+C`, solved for, with the letter as it stands or as `e^{C}` or `\ln C`.
    func constantFormula(_ chain: Chain, for c: String) -> Expr? {
        let whole = (chain.exprs[0] - chain.exprs[1]).withSign(1)
        func at(_ value: Expr) -> Expr { whole.replacing(c, with: value) }
        for kind in 0..<3 {
            let values: [Expr] = kind == 0 ? [.zero, .one, .two] : kind == 1 ? [.zero, .function(.ln, .two), .function(.ln, Expr(3))] : [.one, .e, .power(.e, .two)]
            let (p, q, r) = (at(values[0]), at(values[1]), at(values[2])), factor = Expr.add([q, .negative(p)])
            guard Compare.values(.add([p, r]), .multiply([.two, q])).isEqual, !Compare.values(factor, .zero).isEqual else { continue }
            let k = Expr.quotient(.negative(p), factor)
            // At e^{C} = 1 and 2 the letter is 0 and \ln 2.
            return kind == 0 ? k : kind == 1 ? .function(.ln, .add([.one, k])) : .power(.e, k)
        }
        return nil
    }

    /// The slope along the curves of a line without derivatives, whatever its constant is.
    func slope(ofCurves chain: Chain, _ x: String, _ y: String, _ c: String?, _ formula: Expr?) -> Expr? {
        guard let whole = derivative(chain.exprs[0].withSign(1) - chain.exprs[1].withSign(1), x, y), let slope = isolated(whole) else { return nil }
        guard let c, slope.depends(on: c) else { return slope }
        return formula.map { tidy(slope.replacing(c, with: $0)) }
    }

    /// `nil` if it cannot be told.
    func isSame(_ a: Expr, _ b: Expr) -> Bool? {
        switch Compare.values(a, b) {
        case .equal, .equalInPart, .equalAfterRounding: return true
        case .different: return false
        default: return nil
        }
    }

    // MARK: The equation

    /// The function and its variable in a line with derivatives, differentials or integrals of both.
    private func letters(_ chain: Chain) -> (x: String, y: String, order: Int)? {
        var found: (x: String, y: String, order: Int)?, isMixed = false
        func note(_ x: String, _ y: String, _ order: Int) {
            // u = \frac{y}{x} and z = y' are new functions for y.
            let isRate = state.scope.values[y].map { if case .apply(_, 1..., _) = $0 { return true } else { return false } } ?? false
            let isNew = isRate || state.flow.map { flow in flow.x == x && (flow.y == y ? !flow.above.isEmpty : state.scope.values[y]?.depends(on: flow.y) == true) } ?? false
            guard x != y, state.scope.functions[y] == nil, isNew || state.scope.values[y].map({ $0.variables.isEmpty }) ?? true else { isMixed = true; return }
            if let old = found, old.x != x || old.y != y { isMixed = true } else { found = (x, y, max(order, found?.order ?? 0)) }
        }
        for e in chain.exprs {
            e.visit { node in
                switch node {
                case .apply(let y, let n, let arguments) where n > 0:
                    if arguments.count == 1, let x = arguments[0].name { note(x, y, n) } else { isMixed = true }
                case .derivative(let a, let x, let n):
                    let y = state.flow?.x == x ? state.flow!.y : a.depends(on: "y") && x == "x" ? "y" : nil
                    // \frac{d}{dx}(x^{2}y')
                    if n == 1, let (name, order) = a.highestRate(by: x) { note(x, name, order + 1) } else if n == 1, let y, a.depends(on: y) || a.contains(where: { if case .apply(y, 0, _) = $0 { return true } else { return false } }) { note(x, y, 1) } else { isMixed = true }
                default: break
                }
            }
        }
        if isMixed { return nil }
        if let found { return found }
        // e^{2x}y = \int 6e^{2x}\,dx
        if let flow = state.flow, flow.order == 1, let i = chain.exprs.firstIndex(where: \.hasIndefiniteIntegral), case .integral(_, flow.x, nil, nil) = chain.exprs[i], case let other = chain.exprs[1 - i], other.depends(on: flow.y), !other.usesCalculus, other.name == nil { return (flow.x, flow.y, 1) }
        // \int\frac{1}{y}\,dy = x^{2}+C
        if let flow = state.flow, flow.order == 1, let i = chain.exprs.firstIndex(where: { if case .integral(_, flow.y, nil, nil) = $0 { return true } else { return false } }), case let other = chain.exprs[1 - i], other.depends(on: flow.x), !other.depends(on: flow.y), !other.usesCalculus { return (flow.x, flow.y, 1) }
        // dy/y = x\,dx, \int\frac{1}{y}\,dy = \int x\,dx
        var names = chain.variables.filter(Expr.isDifferential).map { String($0.dropFirst()) }
        if names.isEmpty {
            guard chain.exprs.allSatisfy(\.hasIndefiniteIntegral) else { return nil }
            var bound = Set<String>()
            chain.exprs.forEach { $0.visit { if case .integral(_, let z, nil, nil) = $0 { bound.insert(z) } } }
            names = Array(bound)
        }
        guard names.count == 2 else { return nil }
        if let flow = state.flow, Set(names) == [flow.x, flow.y] { return (flow.x, flow.y, 1) }
        let order = ["x", "t", "\\theta", "s", "z", "h"]
        guard let x = order.first(where: names.contains), let y = names.first(where: { $0 != x }), state.scope.values[y] == nil, state.scope.functions[y] == nil, state.scope.values[x] == nil else { return nil }
        // du = 2x\,dx belongs to a substitution, dy/y = 2x\,dx does not.
        let whole = chain.exprs[0] - chain.exprs[1]
        guard y == "y" || (whole.hasIndefiniteIntegral ? y.first?.isUppercase == true : whole.replacing(["d" + x: .zero, "d" + y: .one]).depends(on: y)) else { return nil }
        return (x, y, 1)
    }

    private mutating func equation(_ chain: Chain, _ step: Step) -> Finding? {
        guard chain.exprs.contains(where: { $0.contains(where: \.isFlowPart) }), !step.latex.contains("\\partial"), let (x, y, order) = letters(chain) else { return nil }
        // \int e^{\sqrt{x}}\,dx = \int 2te^{t}\,dt goes on with the integral above.
        if state.flow == nil, let origin = state.integration.origin, origin.hasIndefiniteIntegral, chain.exprs.contains(origin) { return nil }
        let isPlain = !chain.exprs.contains { e in e.hasIndefiniteIntegral || e.variables.contains(where: Expr.isDifferential) || e.contains { if case .derivative = $0 { return true } else { return false } } }
        // \frac{dy}{dx} = 0 asks where that is so.
        if isPlain, order == 1, chain.exprs[0] == .apply(y, primes: 1, [.variable(x)]), chain.exprs[1].variables.isEmpty, state.flow?.slope.map({ !$0.variables.isDisjoint(with: [x, y]) }) ?? chain.exprs[1].isZero { return nil }
        if let flow = state.flow, flow.x == x, flow.y == y, flow.order == order + 1, let result = lowered(chain, flow, order) { return result }
        if reduced(chain, x, y, order) { return .correct() }
        // \frac{d}{dx}(x^{2}y') = 2xy'+x^{2}y''
        if order > 1, case .derivative(let a, x, 1)? = chain.left?.expr, chain.exprs.last?.hasUnknownFunction == true, identity.compare(a.differentiated(by: x), chain.exprs[1], explains: false).isEqual { return nil }
        // \frac{d}{dr}(r^{2}\frac{dV}{dr}) = -kr^{2} below \frac{1}{r^{2}}\frac{d}{dr}(r^{2}\frac{dV}{dr}) = -k
        if order > 1, !isPlain, let flow = state.flow, flow.x == x, flow.y == y, flow.order == order, !flow.isSolved {
            let (a, b) = (Claim.chain(flow.equation.map(\.lettered)), Claim.chain(chain.map(\.lettered)))
            if case .same = fit(a, b) {
                state.flow?.equation = chain
                return .correct(follows: flow.fault)
            }
        }
        guard order == 1, let slope = slope(chain, x, y) else {
            if order > 1 { open(Flow(x: x, y: y, order: order, equation: chain, parameters: chain.variables.subtracting([x, y]))) } else { state.flow = nil }
            return isPlain ? nil : .silent
        }
        // y' = 6 at a point of y = x^{2}
        if state.flow == nil, isPlain, !slope.depends(on: y), isCurve(y, by: x) { return nil }
        var isSecond = false
        if var flow = state.flow, flow.x == x, flow.y == y, flow.order == 1, var old = flow.slope.map({ filled($0, keeping: slope.variables.union([x, y])) }) {
            let isOver = flow.isSolved
            isSecond = !isOver
            // \omega' = \gamma\omega(1+\beta) with \theta = \pi put in
            if isSame(old, slope) != true, case let known = state.found.merging(state.scope.values.filter(\.value.variables.isEmpty), uniquingKeysWith: { $1 }).filter({ $0.key != y && old.variables.contains($0.key) && !slope.variables.contains($0.key) }), !known.isEmpty {
                let own = old.replacing(known)
                if let value = flow.value, slope.variables.isEmpty, own.variables.isEmpty {
                    let finding = rewrite(Strand(written: value, line: line), slope, isCertain: true)
                    if finding != .silent { return finding }
                }
                if isSame(own, slope) == true {
                    if slope.variables.isEmpty { state.flow?.value = chain.exprs[1] }
                    return .correct(follows: flow.fault)
                }
                if known[x] == nil {
                    old = own
                    flow.equation = flow.equation.map { $0.replacing(known) }
                }
            }
            if isSame(old, slope) == true {
                if old != flow.slope { (flow.slope, flow.parameters) = (slope, flow.parameters.intersection(slope.variables)) }
                flow.equation = chain
                state.flow = flow
                return .correct(follows: flow.fault)
            }
            if let slip = flow.slip, isSame(slip.slope, slope) == true {
                (flow.slope, flow.truth, flow.fault, flow.equation, flow.slip) = (slope, slip.truth, slip.line, chain, nil)
                state.flow = flow
                return .correct(follows: slip.line)
            }
            if let truth = flow.truth, isSame(truth, slope) == true {
                (flow.slope, flow.truth, flow.fault, flow.equation) = (truth, nil, nil, chain)
                state.flow = flow
                return .correct()
            }
            if old.depends(on: y), !slope.depends(on: y), !flow.starts.isEmpty || isOver { return isRate(slope, old, flow) ? .correct() : nil }
            if let value = placed(flow.slope ?? old, among: slope.variables) {
                if isSame(value, slope) == true { return .correct(follows: flow.fault) }
                // \omega' = \gamma\omega(1-\beta) for \gamma\omega(1-\beta\cos\theta) with \theta = \pi
                if isPlain, case .different(let found?) = identity.compare(value, slope), found.mistake.kind == .trigValue {
                    let follows = flow.fault
                    (flow.truth, flow.fault, flow.slope, flow.equation) = (value, follows ?? line, slope, chain)
                    state.flow = flow
                    return .wrong(found.mistake, correction: chain.left.map { Chain($0.expr, .equal, tidy(value)).latex }, follows: follows)
                }
                guard isPlain, value.variables == slope.variables, let left = chain.left, let found = explain(.chain(Chain(left.expr, .equal, value).map(\.lettered)), .chain(chain.map(\.lettered))), found.mistake.weight >= 5 else { return nil }
                return .wrong(found.mistake, correction: Chain(left.expr, .equal, tidy(value)).latex, follows: flow.fault)
            }
            let (before, after) = (old.variables.subtracting([x, y]), slope.variables.subtracting([x, y]))
            // With many letters around, one that is gone was put in or left out on purpose.
            if !isOver, isSame(old, slope) == false, after == before || after.isSubset(of: flow.parameters) && flow.parameters.count < 3, flow.starts.isEmpty || old.depends(on: y) == slope.depends(on: y) {
                if let (mistake, right) = integratingFactor(flow.equation, chain, x, y) {
                    let follows = flow.fault
                    (flow.truth, flow.fault, flow.slope, flow.equation) = (flow.truth ?? old, flow.fault ?? line, slope, chain)
                    state.flow = flow
                    return .wrong(mistake, correction: right, follows: follows)
                }
                let found = isPlain ? explain(.chain(flow.equation.map(\.lettered)), .chain(chain.map(\.lettered))) : nil
                // Another equation with y' may be the next exercise.
                let half = (found?.mistake.weight ?? 0) >= 3 ? nil : separated(chain, old, x, y) ?? rightSide(chain, flow, old) ?? integrand(chain, old, x, y)
                if !isPlain && !flow.isSecond || (found?.mistake.weight ?? 0) >= 5 || half != nil || !flow.above.isEmpty && !flow.isReduced {
                    if isPlain, let again = putInAgain(flow.slope!, old, flow.equation) {
                        let left = chain.left!.latex
                        (flow.truth, flow.fault, flow.slope, flow.equation) = (flow.truth ?? old, flow.fault ?? line, slope, chain)
                        state.flow = flow
                        return .wrong(again, correction: "\(left)=\(spread(old).latex)")
                    }
                    let known = half ?? found.flatMap { $0.mistake.weight >= 3 ? ($0.mistake, $0.right) : nil }
                    let mistake = known?.0 ?? Mistake(.differentialEquation, "Solved for $\(rate(x, y))$, this gives \(spread(slope).inline), not \(spread(old).inline).", weight: 3)
                    let follows = flow.fault
                    (flow.truth, flow.fault, flow.slope, flow.equation) = (flow.truth ?? old, flow.fault ?? line, slope, chain)
                    state.flow = flow
                    return .wrong(mistake, correction: (known?.1 ?? found?.right)?.latex, follows: follows)
                }
            }
        }
        if let finding = changed(slope, chain, x, y) { return finding }
        // v' = e^{x} next to an integral is one half for integration by parts.
        if state.integration.origin != nil, y != "y", !slope.depends(on: y) { return nil }
        // x+yy' = 0 comes from a curve, and there are other rules for that.
        if ((state.claim?.written.chains ?? []) + state.known.filter { $0.solvedName == nil }).contains(where: { fact in fact.isEquation && fact.variables.isSuperset(of: [x, y]) && !fact.exprs.contains { $0.contains(where: \.isFlowPart) } }), state.flow == nil { return nil }
        // (x+2y)y' = -2x-y goes on from the derivative of such a curve.
        if state.flow == nil, let rates = state.slopes.rates, rates.line == state.claim?.line, state.slopes.source?.variables == [x, y] { return nil }
        // \frac{\partial}{\partial x}(xy) = y
        if case .derivative(let a, x, 1)? = chain.left?.expr, identity.compare(a.differentiated(by: x), chain.exprs[1], explains: false).isEqual { return nil }
        open(Flow(x: x, y: y, equation: chain, slope: slope, parameters: chain.variables.subtracting([x, y, "d" + x, "d" + y]), isSecond: isSecond))
        return isPlain ? nil : .silent
    }

    /// `a+b` for `ax^{2}+b` with `x = 1` on the page. `nil` if the letters that are gone have no value there.
    private func placed(_ old: Expr, among names: Set<String>) -> Expr? {
        let gone = old.variables.subtracting(names)
        guard !gone.isEmpty else { return nil }
        var value = old
        // \cos\theta = -1
        for fact in [state.claim?.written.chain].compactMap({ $0 }) + state.known where fact.isEquation && fact.solvedName == nil && fact.exprs[1].variables.isEmpty && !fact.exprs[0].variables.isDisjoint(with: gone) { value = value.replacing(part: fact.exprs[0], with: fact.exprs[1]) }
        value = value.replacing(Dictionary(uniqueKeysWithValues: gone.compactMap { name in known(name).map { (name, $0) } }))
        return value.variables.isDisjoint(with: gone) ? value : nil
    }

    /// `\int\frac{dN}{N} = \int 0.03N\,dt` for `N' = 0.03N`: N is on both sides.
    private func separated(_ chain: Chain, _ old: Expr, _ x: String, _ y: String) -> (Mistake, Chain?)? {
        let sides = chain.exprs.map { side -> Expr? in
            if case .integral = side { return side }
            guard !side.usesCalculus, let z = [x, y].first(where: { side.depends(on: "d" + $0) }), case let a = side.replacing("d" + z, with: .one), isSame(side, .multiply([a, .variable("d" + z)])) == true else { return nil }
            return .integral(a.neat, by: z, from: nil, to: nil)
        }
        guard let i = sides.firstIndex(where: { $0?.integralLetter == y }), case .integral(let a, y, nil, nil)? = sides[i], case .integral(let b, x, nil, nil)? = sides[1 - i], !a.depends(on: x), b.depends(on: y),
              case let rest = tidy(a * old), !rest.depends(on: y), !rest.usesCalculus else { return nil }
        let isOpen = chain.exprs[i].hasIndefiniteIntegral
        func written(_ e: Expr, _ z: String) -> Expr { isOpen ? .integral(e, by: z, from: nil, to: nil) : .multiply([e, .variable("d" + z)]) }
        let right = [written(a, y), written(rest, x)]
        return (Mistake(.differentialEquation, "\(Expr.variable(y).inline) belongs on one side only. With $\(a.withDifferential(y))$ on the one side, $\(rest.withDifferential(x))$ is left on the other.", weight: 5), i == 0 ? Chain(right[0], .equal, right[1]) : Chain(right[1], .equal, right[0]))
    }

    /// `e^{2x}y = \int 6\,dx` for `(e^{2x}y)' = 6e^{2x}`
    private func integrand(_ chain: Chain, _ old: Expr, _ x: String, _ y: String) -> (Mistake, Chain?)? {
        guard let i = chain.exprs.firstIndex(where: { if case .integral(_, x, nil, nil) = $0 { return true } else { return false } }), case let other = chain.exprs[1 - i], !other.usesCalculus, let rate = derivative(other, x, y)?.replacing(part: Self.prime, with: old), case let right = shorter(rate), !right.depends(on: y), !right.usesCalculus else { return nil }
        let hint = "The derivative of \(other.inline) is \(right.inline) here. So this has to stand under the integral."
        let whole = Expr.integral(right, by: x, from: nil, to: nil)
        return (Mistake(.differentialEquation, hint, weight: 5), i == 1 ? Chain(other, .equal, whole) : Chain(whole, .equal, other))
    }

    /// `(xy)' = 2x` for `xy'+y = x^{2}`, where the left side is only written in another way, or `(e^{2x}y)' = e^{x}` for `y'+2y = e^{x}`.
    private func rightSide(_ chain: Chain, _ flow: Flow, _ old: Expr) -> (Mistake, Chain?)? {
        let (x, y) = (flow.x, flow.y)
        /// What stands in front of y'
        func leading(_ side: Expr) -> Expr? {
            let open: Expr?
            if case .derivative(let a, x, 1) = side { open = derivative(a, x, y) } else { open = side.hasIntegral ? nil : plain(side, x, y).replacing(part: .apply(y, primes: 1, [.variable(x)]), with: Self.prime) }
            return open.map { tidy($0.replacing(part: Self.prime, with: .one) - $0.replacing(part: Self.prime, with: .zero)) }
        }
        guard chain.isEquation, flow.equation.isEquation, case let (left, before, side) = (chain.exprs[0], flow.equation.exprs[0], flow.equation.exprs[1]), left != before, !side.isZero, !side.depends(on: y), !side.hasOpenPart,
              let a = leading(left), let b = leading(before), !b.isZero, case let factor = tidy(.quotient(a, b)), !factor.isZero, !factor.depends(on: y), !factor.usesCalculus else { return nil }
        let isOnlyRewritten = factor.isOne, right = Chain(left, .equal, isOnlyRewritten ? side : tidy(factor * side))
        guard let slope = slope(right, x, y), isSame(slope, old) == true else { return nil }
        let hint = isOnlyRewritten ? "The left side is the same as before, only written \(left.usesCalculus ? "as one derivative" : "in another way"). So the right side stays \(side.inline)."
            : "The left side was multiplied by \(factor.inline). So the right side has to be multiplied by it as well."
        return (Mistake(.differentialEquation, hint, weight: 5), right)
    }

    /// `y'+2y = 0` below `y'+2y = 6`: the equation with 0 on the right comes first.
    private mutating func reduced(_ chain: Chain, _ x: String, _ y: String, _ order: Int) -> Bool {
        guard let flow = state.flow, flow.x == x, flow.y == y, flow.order == order, !flow.isReduced, flow.whole == nil, flow.families.isEmpty, let old = linear(flow), !old.right.isZero else { return false }
        var new = Flow(x: x, y: y, order: order, equation: chain, slope: order == 1 ? slope(chain, x, y) : nil, parameters: flow.parameters, above: [flow], isReduced: true)
        guard let own = linear(new), own.right.isZero, let last = own.factors.last, let lead = old.factors.last else { return false }
        // \ddot{y} = 0 below m\ddot{y} = -mg is more likely meant as a result.
        guard own.factors.count < 3 || own.factors.dropLast().contains(where: { !$0.isZero }), zip(old.factors, own.factors).allSatisfy({ isSame(.multiply([$0, last]), .multiply([$1, lead])) == true }) else { return false }
        new.fault = flow.fault
        state.flow = new
        return true
    }

    /// Goes back to the equation that is to be solved, once a line is about that one again.
    private mutating func returnToFlow(above chain: Chain) {
        guard let flow = state.flow, var old = flow.above.last else { return }
        let left = chain.exprs[0], name = left.name ?? { if case .apply(let name, _, _) = left { return name } else { return nil } }()
        if flow.isReduced {
            // y = Ce^{-2x} was found, and y = Ce^{-2x}+3 or y_{p} = 3 comes next.
            let value = flow.whole?.value ?? (flow.families.last?.chain.solvedName == flow.y ? flow.families.last?.chain.exprs[1] : nil)
            guard value != nil || name?.hasPrefix(flow.y + "_{") == true else { return }
            old.base = value.map { Flow.Part(value: $0, fault: flow.fault) }
            (old.starts, old.above) = (old.starts + flow.starts.filter { !old.starts.contains($0) }, [])
            state.flow = old
        } else if chain.variables.contains(old.y) || name == old.y, !chain.variables.contains(flow.y), !chain.exprs.contains(where: { $0.contains(where: \.isFlowPart) }) {
            // y = x\ln|x|+Cx
            if let fault = flow.fault { (old.fault, old.truth) = (old.fault ?? fault, old.truth ?? old.slope) }
            state.flow = old
        }
    }

    /// `y' = 6e^{2x}` for `y' = 2y` with `y(0) = 3`: the derivative of the solution.
    private func isRate(_ rate: Expr, _ slope: Expr, _ flow: Flow) -> Bool {
        guard let value = isolated((slope - rate).replacing(flow.y, with: Self.prime)), isSame(value.differentiated(by: flow.x), rate) == true else { return false }
        return flow.starts.allSatisfy { $0.order > 0 || isSame(value.replacing(flow.x, with: $0.x), $0.y) == true }
    }

    /// `\frac{dy}{dx} = 3x^{2}+C` from `\frac{d^{2}y}{dx^{2}} = 6x`
    private mutating func lowered(_ chain: Chain, _ flow: Flow, _ order: Int) -> Finding? {
        func isPlain(_ chain: Chain, _ n: Int) -> Bool { chain.exprs[0] == .apply(flow.y, primes: n, [.variable(flow.x)]) && !chain.exprs[1].hasOpenPart && !chain.exprs[1].depends(on: flow.y) }
        let isWhole = isPlain(flow.equation, flow.order) && isPlain(chain, order)
        guard let (integrand, factor) = isWhole ? (flow.equation.exprs[1], .one) : underDerivative(flow, chain) else { return nil }
        let right = chain.exprs[1], old = Expr.integral(integrand, by: flow.x, from: nil, to: nil)
        let verdict = identity.compare(old, factor.isOne ? right : tidy(.multiply([factor, right]))), result: Finding
        if !factor.isOne, verdict != .equal { return nil }
        // \Phi' = \frac{C}{r^{3}} for (r^{2}\Phi')' = 0: what is constant here is r^{2}\Phi', and \frac{C}{r} is not.
        if !factor.isOne, case let left = factor.variables.subtracting([flow.x]), !left.isEmpty, integrand.isZero, !tidy(.multiply([factor, right])).variables.isDisjoint(with: left) { return nil }
        switch verdict {
        case .equal: result = .correct()
        // r^{2}T' = kr^{3} without a constant: it is 0 in the middle.
        case .missingConstant where !isWhole: result = .silent
        case .missingConstant where flow.starts.isEmpty && right.hasNumberAtEnd: result = .correct(note: start(of: right, flow, order: order))
        case .missingConstant where flow.starts.isEmpty: result = .incomplete(Mistake(.missingConstant, "Add the constant: $+\\,C$."), correction: Printer.join(chain.latex, "+C"))
        case .missingConstant:
            let start = flow.starts.first { $0.order == order && Compare.values(right.replacing(flow.x, with: $0.x), $0.y) == .different }
            result = start.map { start in
                let name = flow.y + String(repeating: "'", count: order), own = tidy(right.replacing(flow.x, with: start.x))
                return .wrong(Mistake(.differentialEquation, "Here $\(name)(\(start.x.latex))$ is \(own.inline), not \(start.y.inline).", weight: 5))
            } ?? .correct()
        case .different(let found?): result = .wrong(found.mistake, correction: found.right.map { chain.left!.latex + "=" + $0.latex })
        default: return nil
        }
        state.flow = Flow(x: flow.x, y: flow.y, order: order, equation: chain, slope: order > 1 ? nil : isWhole ? right : slope(chain, flow.x, flow.y), parameters: right.variables.subtracting([flow.x]), starts: flow.starts.filter { $0.order <= order })
        let new = right.variables.subtracting(flow.parameters).subtracting([flow.x])
        if new.count == 1 { state.flow!.fresh = new.first }
        findConstant()
        return result
    }

    /// `6x/x` for `x\frac{d}{dx}(x^{2}y') = 6x` and `x^{2}y' = ...`: what the left side of the line has as its derivative, after it is multiplied by the factor, which is `x^{2}` for `y' = ...`.
    private func underDerivative(_ flow: Flow, _ chain: Chain) -> (slope: Expr, factor: Expr)? {
        guard flow.order == 2, flow.equation.exprs.count == 2, chain.exprs.count == 2, !chain.exprs[1].hasOpenPart, !chain.exprs[1].hasUnknownFunction, !chain.exprs[1].depends(on: flow.y) else { return nil }
        /// The factor of `y'`, if there is nothing else.
        func factor(_ e: Expr) -> Expr? {
            func with(_ value: Expr) -> Expr { e.replacing(part: .apply(flow.y, primes: 1, [.variable(flow.x)]), with: value) }
            let result = with(.one)
            return !result.hasUnknownFunction && !result.usesCalculus && !result.depends(on: flow.y) && Compare.values(with(.zero), .zero).isEqual && Compare.values(with(.two), .multiply([.two, result])).isEqual ? result : nil
        }
        for (left, right) in [(flow.equation.exprs[0], flow.equation.exprs[1]), (flow.equation.exprs[1], flow.equation.exprs[0])] where !right.hasUnknownFunction && !right.usesCalculus && !right.depends(on: flow.y) {
            var inside: Expr?
            left.visit { if case .derivative(let a, flow.x, 1) = $0 { inside = a } }
            guard let inside, let (own, new) = tidy(inside) == tidy(chain.exprs[0]) ? (.one, .one) : factor(inside).flatMap({ own in factor(chain.exprs[0]).map { (own, $0) } }) else { continue }
            func with(_ value: Expr) -> Expr { left.replacing(part: .derivative(inside, by: flow.x, order: 1), with: value) }
            let front = with(.one)
            guard !front.hasUnknownFunction, !front.usesCalculus, !front.depends(on: flow.y), Compare.values(with(.zero), .zero).isEqual else { continue }
            return (tidy(.quotient(right, front)), tidy(.quotient(own, new)))
        }
        return nil
    }

    func rate(_ x: String, _ y: String) -> String { "\\frac{d\(y)}{d\(x)}" }

    private mutating func open(_ flow: Flow) {
        state.flow = flow
        takeStarts()
    }

    // MARK: Values at the start

    /// `y(L) = 0` and `u(d) = V_{0}` for an equation of second order, `v(0) = v_{0}` for any
    private func end(_ left: Expr, _ right: Expr) -> Flow.Start? {
        guard let flow = state.flow, case .apply(flow.y, let order, let places) = left, places.count == 1, order < 3, flow.order > 1 || places[0].variables.isEmpty && right.name != nil && flow.families.allSatisfy({ $0.constant != right.name }), !right.hasUnknownFunction, !right.usesCalculus,
              case let names = left.variables.union(right.variables).subtracting([flow.y]), !names.isEmpty, names.isDisjoint(with: flow.whole.map { $0.value.variables.subtracting(flow.parameters) } ?? ["A", "B", "C", "D"]), !names.contains(flow.x), !names.contains(where: Expr.isConstantOfIntegration) else { return nil }
        return .init(name: flow.y, order: order, x: places[0], y: right)
    }

    /// `y(0) = 3`, `y'(0) = 1`, `y(0) = y_{0}`, `y(5) = \frac{y_{0}}{2}`
    private func start(_ left: Expr, _ right: Expr) -> Flow.Start? {
        if let end = end(left, right) { return end }
        guard case .apply(let y, let order, let arguments) = left, arguments.count == 1, arguments[0].variables.isEmpty, right.variables.isEmpty || (right.variables == ["\(y)_{0}"] || right.variables == ["\(y.uppercased())_{0}"] || right.name == "\(y.uppercased())_{0}") && order == 0, order < 3, state.scope.functions[y].map({ $0.body.hasIndefiniteIntegral || $0.body.variables.contains { Expr.isConstantOfIntegration($0) || $0 == "D" } }) ?? true, !right.hasUnknownFunction else { return nil }
        return .init(name: y, order: order, x: arguments[0], y: right)
    }

    /// b) `y(1) = 4` below a) `y(0) = 1`: the same curves with another value. Nobody gets the 4 from `y = 3e^{2x}`.
    private mutating func startAgain(_ left: Expr, _ right: Expr, _ step: Step) {
        guard let flow = state.flow, !flow.starts.isEmpty, case .apply(flow.y, let order, let places) = left, places.count == 1, places[0].variables.isEmpty, right.variables.isEmpty, right.steps == 0 else { return }
        let value = (state.scope.functions[flow.y]?.body ?? state.scope.values[flow.y])?.replacing(flow.x, with: places[0]).neat
        let isGiven = order == 0 && value.map { $0.variables.isEmpty && $0.rational == nil && !$0.hasUnknownFunction } == true && right.rational?.isInteger == true && value.map { abs(number($0) - number(right)) > 1 } == true && state.claim?.written.chain?.left?.expr != left
        guard step.isLabelled || isGiven || flow.starts.contains(where: { $0.order == order && $0.x == places[0] && isSame($0.y, right) == false }) else { return }
        state.flow!.starts = []
        (state.flow!.settled, state.flow!.constant) = (nil, nil)
        for name in [flow.y] + flow.families.map(\.constant) {
            state.scope.functions[name] = nil
            state.scope.values[name] = nil
        }
    }

    private mutating func begin(_ start: Flow.Start) -> Finding? {
        state.starts = state.starts.filter { $0.name != start.name || $0.order != start.order || $0.x != start.x }.suffix(4) + [start]
        // The next function, once the one before is found
        if state.flow.map({ $0.y != start.name && ($0.isAdopted || $0.isSolved) }) ?? true { adoptFunction(start.name) }
        if state.flow == nil, let chain = state.claim?.written.chain, chain.isEquation { adopt(chain, start.name) }
        takeStarts()
        return nil
    }

    /// Values at the start that stood on the page before the equation did.
    mutating func takeStarts() {
        guard let y = state.flow?.y else { return }
        state.flow!.starts += state.starts.filter { $0.name == y && !state.flow!.starts.contains($0) }
        state.starts.removeAll { $0.name == y }
        findConstant()
    }

    /// `y' = 3x^{2}+C` with `y'(1) = 2`: now C can be found.
    private mutating func findConstant() {
        guard let flow = state.flow, let c = flow.fresh, flow.families.isEmpty, flow.starts.contains(where: { $0.order == flow.order }) else { return }
        let family = Chain(.variable(flow.y), .equal, flow.equation.exprs[1])
        state.flow!.families = [.init(chain: family, constant: c, formula: constantFormula(family, for: c), order: flow.order)]
    }

    /// `f(x) = \int 2x\,dx = x^{2}+C` or `v = \int 6t\,dt = 3t^{2}+C`
    private mutating func adoptFunction(_ name: String) {
        let own = state.integration.name == name ? state.scope.values[name] : nil
        guard let known = state.scope.functions[name].map({ $0.parameters.count == 1 ? $0.body : nil }) ?? own else { return }
        let body = known.hasIndefiniteIntegral ? state.integration.strand?.written ?? known : known
        adopt(Chain(.variable(name), .equal, body), name)
        takeStarts()
    }

    /// `y = x^{3}+C` without a differential equation on the page: its curves have a slope as well.
    private mutating func adopt(_ chain: Chain, _ y: String) {
        let names = chain.variables.subtracting([y])
        guard chain.isEquation, !chain.exprs.contains(where: \.usesCalculus), names.count == 2, let c = names.first(where: { Expr.isConstantOfIntegration($0) || ["a", "b", "m", "A", "B", "D"].contains($0) }), let x = names.first(where: { $0 != c }), ["x", "t"].contains(x) else { return }
        let chain = Chain(plain(chain.exprs[0], x, y), .equal, plain(chain.exprs[1], x, y))
        guard chain.variables.contains(y), let formula = constantFormula(chain, for: c), let slope = slope(ofCurves: chain, x, y, c, formula) else { return }
        state.flow = Flow(x: x, y: y, equation: chain, slope: slope, families: [.init(chain: chain, constant: c, formula: formula)], isAdopted: true)
    }

    // MARK: Solutions

    /// `y = Ce^{2x}`, `\ln|y| = x^{2}+C`, `y = 3e^{2x}`
    private mutating func solution(_ chain: Chain, _ step: Step) -> Finding? {
        guard !chain.exprs.contains(where: \.usesCalculus), !chain.variables.contains(where: Expr.isDifferential) else { return nil }
        guard var flow = state.flow else {
            if chain.variables.isSuperset(of: ["x", "y"]), chain.variables.contains(where: { ["C", "c", "K"].contains($0) }) { adopt(chain, "y") }
            return nil
        }
        let (x, y) = (flow.x, flow.y), relation = Chain(plain(chain.exprs[0], x, y), .equal, plain(chain.exprs[1], x, y))
        guard relation.variables.contains(y), !relation.exprs.contains(where: \.hasUnknownFunction) else { return nil }
        // A = \pi r^{2} below \frac{dr}{dt} = 2 is about A.
        if let name = relation.solvedName, name != y, !relation.variables.contains(x), !Expr.isConstantOfIntegration(name) { return nil }
        if flow.order > 1 { return higher(relation, chain, flow) }
        guard let slope = flow.slope.map({ filled($0, keeping: relation.variables.union([x, y])) }) else { return nil }
        if x == "x", y == "y", !slope.variables.isDisjoint(with: [x, y]), isTangent(relation) { return nil }
        let letters = relation.variables.subtracting([x, y]).subtracting(flow.parameters).subtracting(flow.starts.map(\.y).variables)
        if let own = renamed(relation, letters, slope, flow) {
            state.flow!.slope = own
            return .correct(follows: flow.fault)
        }
        let value = relation.solvedName == y ? relation.exprs[1] : nil
        // f(x) = x^{2}-4x+d
        let isAdded = !slope.depends(on: y) && value.map { value in letters.allSatisfy { ["a", "b", "d", "D", "e", "E", "m", "n", "q"].contains($0) && value.terms.filter { $0.depends(on: letters.first!) } == [.variable(letters.first!)] } } == true
        guard letters.count < 2, isAdded || letters.allSatisfy({ isConstant($0, y) }) else { return nil }
        let c = letters.first
        if c == nil, !relation.variables.contains(x), !(value.map { isSame(slope.replacing(y, with: $0), .zero) == true } ?? false) { return nil }
        let formula = c.flatMap { constantFormula(relation, for: $0) }
        /// Whether the line has these slopes.
        func fits(_ slope: Expr) -> Bool? {
            if let value = value?.withSign(1) {
                let own = value.differentiated(by: x), other = slope.replacing(y, with: value)
                guard !own.isUndefined, let isEqual = isSame(own, other) else { return nil }
                // \sqrt{h} is \frac{C-kt}{2} only while that is positive.
                guard !isEqual, let c, other.contains(where: { if case .root = $0 { return true } else { return false } }), case let large = Expr.variable(c) + Expr(1000) else { return isEqual }
                return isSame(own.replacing(c, with: large), other.replacing(c, with: large))
            }
            return self.slope(ofCurves: relation, x, y, c, formula).flatMap { isSame($0, slope) }
        }
        // P = 100\cdot 2^{t} for P' = kP: the values on the page have fixed k.
        if c == nil, let value, let own = determined(slope, value, relation, flow) {
            (flow.slope, flow.truth) = (own, nil)
            return accept(relation, chain, value, c, formula, flow)
        }
        guard let isRight = fits(slope) else { return nil }
        if isRight || flow.truth.map({ fits($0) == true }) == true {
            if !isRight { (flow.slope, flow.truth, flow.fault) = (flow.truth, nil, nil) }
            return accept(relation, chain, value, c, formula, flow)
        }
        if flow.isAdopted || flow.isMotion && flow.starts.isEmpty { return nil }
        // Li'+Ri = V\,u(t): from t = 0 on, the step function is 1. Other functions are not known.
        if slope.hasUnknownFunction {
            let isOn = fits(slope.map { node -> Expr in if case .apply(let name, 0, _) = node, ["u", "H", "\\theta", "\\Theta", "\\sigma"].contains(name) { return .one } else { return node } })
            return isOn == true ? accept(relation, chain, value, c, formula, flow) : nil
        }
        // m = \frac{dy}{dx} gives the slope of y = x^{2} a name.
        if let name = slope.name, name != x, name != y, c == nil, !relation.variables.contains(name) {
            state.flow = nil
            return nil
        }
        if let value, let finding = assembled(value, chain, flow) {
            if let c { state.flow!.families = flow.families.suffix(2) + [.init(chain: relation, constant: c, formula: formula)] }
            state.scope.values[y] = value
            return finding
        }
        // Something else may be meant by a line without a constant, unless it answers the question.
        let isDirect = !slope.depends(on: y) && value != nil, hasIntegral = flow.equation.exprs.contains(where: \.hasIndefiniteIntegral)
        let parameters = flow.parameters.filter { $0 != flow.fresh && (relation.variables.contains($0) || known($0) == nil) }, usual: Set<String> = ["a", "b", "k", "r", "m", "n", "g", "K", "M", "\\lambda", "\\alpha", "\\beta", "\\omega", "\\mu"]
        /// i = \frac{V}{R}+Ae^{\frac{Rt}{L}}: every letter of the equation stands in the solution.
        let isWhole = !parameters.isEmpty && parameters.allSatisfy { usual.contains($0) || !isConstant($0, y) } && value.map { $0.depends(on: x) && parameters.isSubset(of: $0.variables) } == true
        guard c != nil || !flow.starts.isEmpty || isDirect || hasIntegral || isWhole, isWhole || slope.depends(on: y) && flow.parameters.isSubset(of: relation.variables) || parameters.isSubset(of: usual) else { return nil }
        let diagnosis = explain(relation, chain, value, c, flow)
        let follows = flow.fault
        (flow.truth, flow.fault, flow.slope) = (flow.truth ?? slope, flow.fault ?? line, self.slope(ofCurves: relation, x, y, c, formula))
        if let c { flow.families = flow.families.suffix(2) + [.init(chain: relation, constant: c, formula: formula)] }
        if let value { state.scope.values[y] = value }
        state.flow = flow
        return .wrong(diagnosis.mistake, correction: diagnosis.correction, follows: follows)
    }

    /// The slope with the number that a letter such as k has in this solution.
    private func determined(_ slope: Expr, _ value: Expr, _ relation: Chain, _ flow: Flow) -> Expr? {
        let open = slope.variables.intersection(flow.parameters).subtracting(relation.variables)
        guard open.count == 1, let k = open.first, flow.starts.count > 1, case let own = value.differentiated(by: flow.x), !own.isUndefined,
              let number = constantFormula(Chain(slope.replacing(flow.y, with: value), .equal, own), for: k).map(tidy), number.variables.isEmpty, !number.isUndefined else { return nil }
        return slope.replacing(k, with: number)
    }

    /// The slope of `u = C_{1}+C_{2}e^{x}` after `u' = Ce^{x}`, where C has another name now.
    private func renamed(_ relation: Chain, _ letters: Set<String>, _ slope: Expr, _ flow: Flow) -> Expr? {
        guard !letters.isEmpty, letters.count < 3, letters.allSatisfy({ isConstant($0, flow.y) }), relation.solvedName == flow.y, let old = flow.parameters.first(where: { Expr.isConstantOfIntegration($0) && !relation.variables.contains($0) }) else { return nil }
        let value = relation.exprs[1], own = value.differentiated(by: flow.x)
        guard !own.isUndefined, !letters.isDisjoint(with: own.variables), let k = constantFormula(Chain(slope.replacing(flow.y, with: value), .equal, own), for: old) else { return nil }
        return tidy(k).depends(on: flow.x) ? nil : own
    }

    func isConstant(_ name: String, _ y: String) -> Bool { Expr.isConstantOfIntegration(name) || ["A", "B", "D", "c", "\(y)_{0}", "\(y.uppercased())_{0}"].contains(name) || ["A_", "B_", "D_", "k_"].contains(where: name.hasPrefix) }

    private mutating func accept(_ relation: Chain, _ chain: Chain, _ value: Expr?, _ c: String?, _ formula: Expr?, _ flow: Flow) -> Finding {
        var flow = flow
        defer { state.flow = flow }
        if let value { state.scope.values[flow.y] = value }
        if let c {
            // Another constant with the same name has no value yet.
            if !flow.families.contains(where: { $0.constant == c }) {
                (state.found[c], state.given[c], state.scope.values[c]) = (nil, nil, nil)
                state.known.removeAll { $0.solvedName == c }
            }
            var note: String?
            // y^{2} = x^{2}+C after \frac{y^{2}}{2} = \frac{x^{2}}{2}+C
            if let last = flow.families.last, last.constant == c, let old = last.formula, let new = formula, isSame(old, new) == false { note = "$\(c)$ is a new constant here, which is fine as long as it has no value yet." }
            flow.families = flow.families.suffix(2) + [.init(chain: relation, constant: c, formula: formula)]
            return .correct(note: note, follows: flow.fault)
        }
        // A curve without a constant has to go through the given point.
        var open = 0
        for start in flow.starts where start.order == 0 {
            let at = [flow.x: start.x, flow.y: start.y], (p, q) = (relation.exprs[0].replacing(at), relation.exprs[1].replacing(at))
            guard Compare.values(p, q) == .different else { continue }
            guard isNever(p, q, flow) else {
                open += 1
                continue
            }
            if let constant = flow.constant, let fault = constant.fault, let last = flow.families.last, isSameCurve(relation, value, last.chain.map { $0.replacing(last.constant, with: constant.written) }, flow.y) { return .correct(follows: fault) }
            let fault = flow.fault ?? line
            defer { flow.fault = fault }
            // y = \sqrt{25-x^{2}} for y(0) = -5
            if let value, value.contains(where: { if case .root = $0 { return true } else { return false } }), Compare.values(value.negated.replacing(flow.x, with: start.x), start.y).isEqual {
                return .wrong(Mistake(.differentialEquation, "The root needs the other sign: $\(flow.y)(\(start.x.latex))=\(start.y.latex)$ is \(number(start.y) < 0 ? "negative" : "positive").", weight: 5), correction: "\(chain.left!.latex)=\(value.negated.neat.latex)", follows: flow.fault)
            }
            let hint = value.map { "At $\(flow.x)=\(start.x.latex)$ this gives $\(flow.shown == flow.y ? flow.y : "\(flow.y)(\(start.x.latex))")=\(tidy($0.replacing(flow.x, with: start.x)).latex)$, not $\(start.y.latex)$." } ?? "Put in $\(flow.x)=\(start.x.latex)$ and $\(flow.y)=\(start.y.latex)$ to check: the two sides are not equal."
            return .wrong(Mistake(.differentialEquation, hint, weight: 5), correction: through(start, flow).map { flow.shown(solvedLike(chain, $0, flow.y), like: chain) }, follows: flow.fault)
        }
        // u = 2x^{3}+x+1 for u'(0) = 2
        for start in flow.starts where start.order > 0 && start.order < 3 {
            guard let value, flow.fault == nil, case let own = (0..<start.order).reduce(value, { e, _ in e.differentiated(by: flow.x) }).replacing(flow.x, with: start.x), !own.isUndefined, own.variables.isEmpty, start.y.variables.isEmpty, Compare.values(own, start.y) == .different else { continue }
            flow.fault = line
            return .wrong(Mistake(.differentialEquation, "Here $\(flow.y)\(String(repeating: "'", count: start.order))(\(start.x.latex))$ is \(tidy(own).inline), not \(start.y.inline).", weight: 5))
        }
        if let value, let start = flow.starts.first(where: { $0.order == 0 }), turnsRound(value, start, flow) {
            let fault = flow.fault
            flow.fault = fault ?? line
            return .wrong(Mistake(.differentialEquation, "Next to $\(flow.x)=\(start.x.latex)$ the two sides of the equation have different signs. Check the sign of the constant.", weight: 5), follows: fault)
        }
        // y = 6x-11 below y = 6x+c and c = -9
        if flow.starts.isEmpty, let last = flow.families.last, let constant = flow.constant?.written ?? state.scope.values[last.constant] ?? state.found[last.constant], last.chain.solvedName == flow.y, let value, case let own = last.chain.exprs[1].replacing(last.constant, with: constant), own.variables == value.variables, isSame(own, value) == false {
            return .wrong(Mistake(.substitution, "Put $\(last.constant)=\(constant.latex)$ into $\(last.chain.latex)$ again.", weight: 6), correction: Chain(last.chain.exprs[0], .equal, tidy(own)).latex, follows: flow.fault)
        }
        guard flow.starts.isEmpty else { return open > 0 && open == flow.starts.count ? .silent : .correct(follows: flow.fault) }
        if flow.isAdopted || !flow.families.isEmpty { return .correct(follows: flow.fault) }
        if flow.isMotion || value?.hasNumberAtEnd == true && flow.slope?.depends(on: flow.y) == false { return .correct(note: start(of: value ?? .zero, flow), follows: flow.fault) }
        // Integrating leaves a constant.
        let slope = flow.slope ?? .zero, hasIntegral = flow.equation.exprs.contains(where: \.hasIndefiniteIntegral)
        if !state.hasGap, hasIntegral || value != nil && !slope.depends(on: flow.y) {
            // x = v_{0}t: where the start is may go without saying.
            let others = flow.parameters.filter { !Expr.isConstantOfIntegration($0) || $0 == "k" }
            if others.count > 1 || others.contains(where: { $0.contains("_") }) { return .silent }
            let name = flow.next
            flow.families = [.init(chain: Chain(relation.exprs[0], .equal, relation.exprs[1] + .variable(name)), constant: name, formula: relation.exprs[0] - relation.exprs[1])]
            return .incomplete(Mistake(.missingConstant, name == "C" ? "Add the constant: $+\\,C$." : "Integrating again brings another constant: $+\\,\(name)$."), correction: Printer.join(chain.latex, "+\(name)"))
        }
        return .correct(note: "This is one solution. The general solution has a constant in it.", follows: flow.fault)
    }

    /// `y = (\frac{x^{2}}{2}-2)^{2}` for `y' = 2x\sqrt{y}` with `y(0) = 4`: where the solution starts, the root is not what was squared.
    private func turnsRound(_ value: Expr, _ start: Flow.Start, _ flow: Flow) -> Bool {
        guard let slope = flow.slope, slope.contains(where: { if case .root = $0 { return true } else { return false } }), value.variables == [flow.x], start.x.variables.isEmpty, case let other = slope.replacing(flow.y, with: value), other.variables.isSubset(of: [flow.x]) else { return false }
        let own = value.differentiated(by: flow.x), at = number(start.x)
        guard !own.isUndefined, at.isFinite else { return false }
        let pairs = [0.013, -0.013, 0.027, -0.027].map { (own.number([flow.x: at + $0]), other.number([flow.x: at + $0])) }.filter { $0.0.isFinite && $0.1.isFinite && abs($0.0) > 1e-6 }
        return pairs.count > 1 && pairs.allSatisfy { abs($0.0 + $0.1) < 1e-6 * max(1, abs($0.0)) }
    }

    /// `x^{2}+y^{2} = 25` or `y = \sqrt{25-x^{2}}` for `\frac{y^{2}}{2} = -\frac{x^{2}}{2}+\frac{25}{2}`
    private func isSameCurve(_ relation: Chain, _ value: Expr?, _ known: Chain, _ y: String) -> Bool {
        if Solver.isMultiple(known, relation) { return true }
        guard let value, known.solvedName != y else { return false }
        return isSame(known.exprs[0].replacing(y, with: value), known.exprs[1].replacing(y, with: value)) == true
    }

    /// `y = x^{2}+3` for `y' = 2x`: a start was put in that does not stand on the page.
    private func start(of value: Expr, _ flow: Flow, order: Int = 0) -> String {
        let start = tidy(value.replacing(flow.x, with: .zero))
        guard !start.isUndefined, !start.variables.isEmpty || number(start).isFinite else { return "This is one solution. The general solution has a constant in it." }
        return "This is the one with $\(flow.y)\(String(repeating: "'", count: order))(0)=\(start.latex)$."
    }

    /// Whether p and q differ for all values of the letters. `P = 100e^{kt}` and `P(2) = 400` belong together once k is found, but `T_{a}+80 = 80` does not help.
    private func isNever(_ p: Expr, _ q: Expr, _ flow: Flow) -> Bool {
        let gap = tidy(p - q)
        return gap.variables.isDisjoint(with: flow.parameters) || gap.terms.count == 1 && !gap.isZero
    }

    /// The curve through a point: `y = x^{2}+3`.
    private func through(_ start: Flow.Start, _ flow: Flow) -> Chain? {
        var family = flow.families.last
        if family == nil, let slope = flow.slope, !slope.depends(on: flow.y), let f = slope.antiderivative(by: flow.x, algebra) {
            let value = algebra.written(f, by: flow.x)
            family = .init(chain: Chain(.variable(flow.y), .equal, value + .variable("C")), constant: "C", formula: .variable(flow.y) - value)
        }
        guard let family, family.order == 0, let formula = family.formula, let c = algebra.form(formula.replacing([flow.x: start.x, flow.y: start.y])).map(algebra.expr), c.variables.isEmpty, !c.isUndefined else { return nil }
        let sides = family.chain.exprs.map { side in Expr.add(side.replacing(family.constant, with: c).terms) }
        return Chain(sides[0], .equal, sides[1])
    }

    /// `y = 4e^{x^{2}}-1` for `y+1 = 4e^{x^{2}}` if the student's line starts with `y =`.
    private func solvedLike(_ chain: Chain, _ right: Chain, _ y: String) -> Chain {
        guard chain.solvedName == y, right.solvedName != y, case let whole = right.exprs[0] - right.exprs[1], case let rest = whole.replacing(y, with: .zero), case let factor = whole.replacing(y, with: .one) - rest,
              isSame(whole, .multiply([factor, .variable(y)]) + rest) == true else { return right }
        let value = Expr.total(rest.terms.filter { !$0.unsigned.1.isZero }.map(\.negated))
        return Chain(.variable(y), .equal, isSame(factor, .one) == true ? value : Expr.divide(value, factor).neat)
    }

    // MARK: The constant

    /// `2 = 1+C` or `C = 1` from `y = x^{3}+C` and `y(1) = 2`
    private mutating func constant(_ chain: Chain) -> Finding? {
        resettle(chain)
        if let flow = state.flow, let c = flow.fresh, flow.families.isEmpty, chain.solvedName == c, let value = chain.right?.expr, value.variables.isEmpty {
            // The body starts from rest, so C = 0.
            settle(flow.equation.exprs[1], c, value)
            return nil
        }
        guard let flow = state.flow, !flow.starts.isEmpty, let family = flow.families.last, chain.variables.contains(family.constant), !chain.exprs.contains(where: \.usesCalculus) else { return nil }
        let c = family.constant
        // C = T_{0}-T_{a} for T(0) = T_{0}
        guard chain.variables.subtracting([c]).isSubset(of: flow.parameters.union(flow.starts.map(\.y).variables)) else { return nil }
        /// `f(1)` by its value on the page
        func known(_ e: Expr) -> Expr { flow.starts.reduce(e) { e, start in e.replacing(part: .apply(flow.y, primes: start.order, [start.x]), with: start.y) } }
        let (l, r) = (known(chain.exprs[0]), known(chain.exprs[1]))
        guard !l.hasUnknownFunction, !r.hasUnknownFunction else { return nil }
        func holds(_ value: Expr) -> Bool? {
            switch Compare.values(l.replacing(c, with: value), r.replacing(c, with: value)) {
            case .equal, .equalAfterRounding, .equalInPart: return true
            case .different: return false
            default: return nil
            }
        }
        if let old = flow.constant, let fault = old.fault, holds(old.written) == true {
            return .correct(follows: fault)
        }
        var isKnown = true
        for start in flow.starts where start.order == family.order {
            for family in flow.families where family.constant == c {
                guard let value = family.formula?.replacing([flow.x: start.x, flow.y: start.y]), let isRight = holds(value) else { isKnown = false; continue }
                if isRight {
                    state.flow!.constant = Strand(written: tidy(value), line: line)
                    if family.order > 0, family.order == flow.order { settle(family.chain.exprs[1], c, tidy(value)) }
                    if chain.solvedName == c { state.found[c] = r }
                    return .correct()
                }
            }
        }
        if let old = flow.constant, old.fault == nil, chain.solvedName == c, r.variables.isEmpty { state.flow!.constant = Strand(written: r, fault: line, line: line) }
        guard isKnown, let start = flow.starts.last(where: { $0.order == family.order }), flow.constant == nil || flow.constant?.fault != nil else { return nil }
        let at = [flow.x: start.x, flow.y: start.y], right = family.chain
        let own = chain.solvedName == c ? r : solver.solve(l, r, for: c).roots.first?.expr
        state.flow!.constant = own.map { Strand(written: $0, fault: line, line: line) }
        if let own, family.order > 0, family.order == flow.order { settle(family.chain.exprs[1], c, own, truth: family.formula.map { tidy($0.replacing([flow.x: start.x, flow.y: start.y])) }) }
        // C = 7 below 5 = 2+C: a slip in solving, not in putting in.
        if let above = state.claim?.written.chain, above.isEquation, above.variables == [c], chain.solvedName == c, start.order == 0, let value = family.formula?.replacing([flow.x: start.x, flow.y: start.y]), Compare.values(above.exprs[0].replacing(c, with: value), above.exprs[1].replacing(c, with: value)).isEqual { return nil }
        // x and y the wrong way round
        let swapped = [flow.x: start.y, flow.y: start.x]
        let isSwapped = own.map { value in right.exprs.map { $0.replacing(swapped).replacing(c, with: value) } }.map { Compare.values($0[0], $0[1]).isEqual } ?? false
        let isRate = family.order > 0, name = isRate ? flow.equation.left!.latex : flow.shown
        let point = "$\(flow.y)\(String(repeating: "'", count: family.order))(\(start.x.latex))=\(start.y.latex)$", value = "$\(flow.x)=\(start.x.latex)$ and $\(name)=\(start.y.latex)$"
        let hint = isSwapped ? "\(point) means \(value). Here they are the wrong way round." : "Put \(value) into $\(isRate ? name + "=" + right.exprs[1].latex : flow.shown(right))$ again."
        let correction = chain.solvedName == c ? family.formula.map { "\(c)=\(tidy($0.replacing(at)).latex)" } : right.exprs[0].replacing(at).latex + "=" + right.exprs[1].replacing(at).latex
        return .wrong(Mistake(.substitution, hint, weight: 5), correction: correction)
    }

    /// `f'(x) = 3x^{2}+C` with the number for C, before it is integrated again.
    private mutating func settle(_ family: Expr, _ c: String, _ value: Expr, truth: Expr? = nil) {
        guard let flow = state.flow, flow.equation.exprs.count == 2 else { return }
        let own = family.replacing(c, with: value)
        state.flow!.equation = Chain([flow.equation.sides[0], Side(own)], [.equal])
        if flow.order == 1 { (state.flow!.slope, state.flow!.truth, state.flow!.fault) = (own, truth.map { family.replacing(c, with: $0) }, truth.map { _ in line }) }
        state.flow!.parameters.remove(c)
        (state.flow!.families, state.flow!.constant, state.flow!.fresh) = ([], nil, nil)
        state.flow!.settled = .init(body: family, constant: c, value: value)
        if value.variables.isEmpty { state.found[c] = value }
    }

    /// `C = 4` below `2 = 6+C`: the student goes on with that value.
    private mutating func resettle(_ chain: Chain) {
        guard let settled = state.flow?.settled, chain.solvedName == settled.constant, let own = chain.right?.expr, own.variables.isEmpty, Compare.values(own, settled.value) == .different else { return }
        let (truth, fault) = (state.flow!.truth, state.flow!.fault)
        settle(settled.body, settled.constant, own, truth: settled.value)
        if fault != nil { (state.flow!.truth, state.flow!.fault) = (truth, fault) }
    }

    // MARK: Why it is wrong

    /// `\int\frac{1}{y}\,dy` for `\frac{dy}{y}`
    private func integral(_ side: Expr, _ x: String, _ y: String) -> Expr? {
        if side.hasIndefiniteIntegral { return side }
        for z in [x, y] where side.depends(on: "d" + z) && !side.usesCalculus {
            let a = side.replacing("d" + z, with: .one)
            guard isSame(side, .multiply([a, .variable("d" + z)])) == true, a.variables.isDisjoint(with: ["d" + x, "d" + y, z == x ? y : x]) else { return nil }
            return .integral(a.neat, by: z, from: nil, to: nil)
        }
        return nil
    }

    private func explain(_ relation: Chain, _ chain: Chain, _ value: Expr?, _ c: String?, _ flow: Flow) -> (mistake: Mistake, correction: String?) {
        let (x, y) = (flow.x, flow.y), slope = filled(flow.slope!, keeping: relation.variables.union([x, y])), constant = c.map(Expr.variable) ?? .variable("C")
        /// `\frac{dy}{dx}` as it is written
        let goal = flow.equation.exprs[0] == .apply(y, primes: 1, [.variable(x)]) && isSame(flow.equation.exprs[1], slope) == true ? flow.equation.exprs[1] : spread(slope).withLetterLast(y)
        // (e^{2x}y)' = 6e^{2x}
        if flow.families.isEmpty, relation.exprs.count == 2, let i = flow.equation.exprs.firstIndex(where: { if case .derivative(_, x, 1) = $0 { return true } else { return false } }), case .derivative(let whole, _, _) = flow.equation.exprs[i], isSame(plain(whole, x, y), relation.exprs[i]) == true,
           case let rate = flow.equation.exprs[1 - i], !rate.depends(on: y), !rate.usesCalculus {
            let side = relation.exprs[1 - i], own = c == nil ? side + constant : side
            if case .different(let found?) = identity.compare(.integral(rate, by: x, from: nil, to: nil), own), found.mistake.weight >= 2, let right = found.right {
                let other = relation.exprs[i].latex, value = right.latex
                return (found.mistake, i == 0 ? other + "=" + value : value + "=" + other)
            }
        }
        // One of the two integrals: \int y\,dy = \int x\,dx, or y\,dy = x\,dx
        if flow.families.isEmpty, relation.exprs.count == 2, case let integrals = flow.equation.exprs.compactMap({ integral($0, x, y) }), integrals.count == 2 {
            for i in 0..<2 {
                let old = integrals[i], side = relation.exprs[i], body = side.terms.filter { !$0.variables.isDisjoint(with: [x, y]) }
                guard body.allSatisfy({ $0.depends(on: old.integralLetter ?? x) }), case .different(let found?) = identity.compare(old, .add(body + [constant])), found.mistake.weight >= 3 else { continue }
                let right = found.right.map { e in Expr.total(e.terms.filter { $0 != constant }) }
                let other = relation.exprs[1 - i].latex, hasConstant = side.variables.contains(constant.name!)
                let own = right.map { $0.latex + (hasConstant ? "+" + constant.latex : "") }
                return (found.mistake, own.map { i == 0 ? $0 + "=" + other : other + "=" + $0 })
            }
        }
        // y = 2x^{3}+C after y' = 6x^{2}+C: that is another constant.
        let next = Expr.variable(flow.next), own = value.map { c != nil ? $0.replacing(constant.name!, with: next) : .total($0.terms.filter { $0 != constant }) + next }
        if let own, !slope.depends(on: y), case .different(let found?) = identity.compare(.integral(isSame(goal, slope) == true ? goal : slope, by: x, from: nil, to: nil), own) {
            let whole = flow.starts.first(where: { $0.order == 0 }).flatMap { through($0, flow) }
            let right = found.right.map { e in Expr.total(e.terms.map { [.variable("C"), next].contains($0) ? c != nil ? constant : next : $0 }) }
            return (found.mistake, whole.map { flow.shown($0, like: chain) } ?? right.map { "\(chain.left!.latex)=\($0.latex)" })
        }
        // The constant as a factor or as a term
        if let value, let c, !c.hasSuffix("_{0}") {
            let rest = value.terms.filter { $0 != constant }
            if rest.count < value.terms.count, !rest.isEmpty {
                let product = Expr.multiply([constant, .total(rest)])
                if isSame(product.differentiated(by: x), slope.replacing(y, with: product)) == true {
                    return (Mistake(.differentialEquation, "The constant comes in when you integrate, before you solve for \(Expr.variable(y).inline): $e^{u+\(c)}=e^{\(c)}\\cdot e^{u}$. So it ends up as a factor.", weight: 5), "\(chain.left!.latex)=\(product.latex)")
                }
            }
            if value.factors.contains(constant) || value.unsigned.1.factors.contains(constant) {
                let sum = value.replacing(c, with: .one) + constant
                if isSame(sum.differentiated(by: x), slope.replacing(y, with: sum)) == true { return (Mistake(.differentialEquation, "The constant is added, it is no factor here.", weight: 5), "\(chain.left!.latex)=\(sum.latex)") }
            }
        }
        // N = e^{0.03t}+200 below N = Ae^{0.03t} and N(0) = 200
        if let value, c == nil, let last = flow.families.last, last.order == 0, last.chain.solvedName == y, let body = last.chain.right?.expr, body.unsigned.1.factors.contains(.variable(last.constant)), let start = flow.starts.first(where: { $0.order == 0 }),
           isSame(value, body.replacing(last.constant, with: .one) + start.y) == true {
            return (Mistake(.differentialEquation, "$\(last.constant)$ is a factor in \(body.inline). So put its value there, and do not add it.", weight: 6), through(start, flow).map { flow.shown($0, like: chain) })
        }
        if let value, let linear = linear(flow), linear.left != nil, flow.equation.exprs[0].terms.count > 1, let own = left(linear, value, x) {
            return (misfit(value, own, linear.right, linear, flow, weight: 4), nil)
        }
        // A slip in solving for y
        if let value, let last = flow.families.last, last.constant == c, last.order == 0, last.chain.solvedName != y, let c, value.depends(on: c) {
            if let found = equations.constant(last.chain, relation) ?? equations.explain(last.chain, .relation(relation)).flatMap({ $0.mistake.weight >= 5 ? $0 : nil }), let right = found.right, right.solvedName == y { return (found.mistake, flow.shown(right, like: chain)) }
            if !last.chain.exprs.allSatisfy({ $0.depends(on: x) }) {
                let roots = solver.solve(last.chain.exprs[0], last.chain.exprs[1], for: y).roots
                let right = roots.count == 1 ? tidy(roots[0].expr) : Isolation(last.chain.exprs[0], last.chain.exprs[1], for: y, algebra)?.rights.last
                return (Mistake(.differentialEquation, "Solve $\(last.chain.latex)$ for \(Expr.variable(y).inline) again.", weight: 4), right.flatMap { $0.hasPlusMinus ? nil : "\(chain.left!.latex)=\($0.neat.latex)" })
            }
        }
        // N = N_{0}e^{\lambda t} for N' = -\lambda N
        if let value, slope.depends(on: y), case let factor = tidy(.divide(value.differentiated(by: x), value)), !factor.depends(on: x), factor.size(limit: 20) < 20 {
            return (Mistake(.differentialEquation, "Differentiate to check: this gives $\(rate(x, y))=\(styled((factor * .variable(y)).neat, flow).latex)$, not \(goal.inline).", weight: 4), nil)
        }
        let formula = c.flatMap { constantFormula(relation, for: $0) }
        if let own = self.slope(ofCurves: relation, x, y, c, formula), own.size(limit: 40) < 40, slope.size(limit: 40) < 40 {
            return (Mistake(.differentialEquation, "Differentiate to check: this gives $\(rate(x, y))=\(styled(spread(own), flow).latex)$, not \(goal.inline).", weight: 3), nil)
        }
        return (Mistake(.differentialEquation, "Put this back into the equation to check: the two sides are not equal.", weight: 3), nil)
    }
}

extension Judge {
    /// `6-2y` for `-2(y-3)`
    private func spread(_ slope: Expr) -> Expr {
        guard slope.contains(where: { $0.terms.count > 1 }), let open = algebra.form(slope).map(algebra.expr) else { return slope }
        return open.size(limit: 60) <= slope.size(limit: 60) + 3 ? open : slope
    }

    /// `0.2e^{0.2t}` on a page with decimals, not `0.2e^{\frac{t}{5}}`
    private func styled(_ e: Expr, _ flow: Flow) -> Expr {
        let e = e.withLetterLast(flow.y)
        guard flow.equation.exprs.contains(where: \.hasDecimals) else { return e }
        return e.withNumbersJoined.map { node in
            if case .product(let all) = node, let i = all.firstIndex(where: { $0.rational != nil }), i > 0 { return .multiply([all[i]] + all[..<i] + all[(i + 1)...]) }
            guard case .quotient(let a, let b) = node, let n = b.rational, let (k, rest) = Optional((a.factors.compactMap(\.rational).reduce(Rational(1), *), a.factors.filter { $0.rational == nil })), let inverse = n.inverse, case let value = k * inverse, let places = value.decimalPlaces, places > 0, places < 5 else { return node }
            return .multiply([.decimal(value, places: places)] + rest)
        }
    }
}

extension Flow {
    /// Solved for y, with or without the constant found.
    var isSolved: Bool { families.last.map { $0.chain.solvedName == y && $0.order == 0 } ?? false }

    /// The equation is `y' = 2y`, in which nothing says that y depends on x.
    var isOpenLetter: Bool { x == "x" && !equation.exprs.contains { $0.map { node in if case .apply = node { return .zero } else { return node } }.depends(on: "x") } }

    /// `f(x)` for f, and `y` for y
    var shown: String { ["f", "g", "h", "F", "G", "H"].contains(y) ? "\(y)(\(x))" : y }
    /// `y = x^{2}+1` with the left side as the student writes it
    func shown(_ chain: Chain, like other: Chain) -> String { chain.solvedName == y ? "\(other.left!.latex)=\(chain.exprs[1].latex)" : chain.latex }
    func shown(_ chain: Chain) -> String { chain.solvedName == y ? shown + "=" + chain.exprs[1].latex : chain.latex }
}

extension Expr {
    /// `-\lambda N` for `-N\lambda`
    func withLetterLast(_ y: String) -> Expr {
        map { node in
            guard case .product(let all) = node, let i = all.firstIndex(of: .variable(y)), i < all.count - 1, all[i...].allSatisfy({ $0.name != nil }) else { return node }
            return .product(all[..<i] + all[(i + 1)...] + [all[i]])
        }
    }

    /// Letters that a function may depend on, next to x.
    static let variables: Set<String> = ["t", "\\theta", "\\tau", "\\varphi", "s", "u", "z"]
    static let times: Set<String> = ["t", "\\theta", "\\tau", "\\varphi"]

    /// `e^{-z}` or `z^{2}`, but not `z`
    func isCurved(in x: String) -> Bool {
        contains { node in
            switch node {
            case .function(_, let a), .root(let a, _), .log(_, let a), .quotient(_, let a): return a.depends(on: x)
            case .power(let a, let n): return a.depends(on: x) || n.depends(on: x)
            default: return false
            }
        }
    }

    /// `x^{2}+3`
    var hasNumberAtEnd: Bool { terms.count > 1 && terms.contains { $0.variables.isEmpty && !$0.isZero } }
}

extension Chain {
    /// The letter t in `\int_{0}^{5}k\,dt`
    var boundLetters: Set<String> {
        var names = Set<String>()
        exprs.forEach { $0.visit { if case .integral(_, let z, _?, _) = $0 { names.insert(z) } } }
        return names
    }

    func map(_ transform: (Expr) -> Expr) -> Chain { Chain(sides.map { $0.map { Side(transform($0.expr), latex: $0.latex) } }, relations, modulus: modulus.map(transform)) }
}

extension Expr {
    /// The function with the most primes in `x^{2}y'`, and how many it has.
    fileprivate func highestRate(by x: String) -> (name: String, order: Int)? {
        var all: [String: Int] = [:]
        visit { if case .apply(let name, let n, [.variable(x)]) = $0, n > 0 { all[name] = Swift.max(n, all[name] ?? 0) } }
        return all.count == 1 ? all.first.map { ($0.key, $0.value) } : nil
    }

    /// `y'`, `dy`, or an integral without bounds
    fileprivate var isFlowPart: Bool {
        switch self {
        case .apply(_, let n, _): return n > 0
        case .derivative, .integral(_, _, nil, nil): return true
        case .variable(let name): return Expr.isDifferential(name)
        default: return false
        }
    }
}
