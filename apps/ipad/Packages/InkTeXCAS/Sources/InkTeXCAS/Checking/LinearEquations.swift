import Foundation

/// `y''-3y'+2y = 4x`: a linear differential equation in the order of its derivatives.
struct LinearFlow {
    /// What stands in front of y, y', y'', ...
    var factors: [Expr]
    var right: Expr
    /// The terms with y as they are written. `nil` if the equation has another form by now.
    var left: String?
}

extension Flow {
    /// A solution, or a part of one, as the student has it.
    struct Part: Equatable {
        var value: Expr
        var fault: Int?
        /// Letters that are still to be found, and what they are.
        var values: [String: Expr] = [:]
        /// What the student has for them.
        var found: [String: Expr] = [:]
        /// With the numbers of the student as far as there are any.
        var own: Expr { value.replacing(values.merging(found) { $1 }) }
        var isDone: Bool { fault == nil && !values.isEmpty && Set(found.keys) == Set(values.keys) }
    }
}

/// Linear equations are solved in parts: `y_{h}` for 0 on the right, `y_{p}` for the right side itself, and constants from the values at the start.
extension Judge {
    /// The equation in the order of its derivatives. `nil` if it is not linear.
    func linear(_ flow: Flow) -> LinearFlow? {
        let isWritten = flow.equation.exprs.contains { e in e.contains { if case .apply(flow.y, let n, _) = $0 { return n > 0 } else { return false } } }
        guard isWritten || flow.order == 1, flow.order < 5 else { return nil }
        let whole: Expr
        if isWritten { whole = (flow.equation.exprs[0] - flow.equation.exprs[1]).openedDerivatives } else if let slope = flow.slope { whole = Self.prime - slope } else { return nil }
        let names = (0...flow.order).map { "\\upsilon_{\($0)}" }
        let open = whole.map { node -> Expr in
            switch node {
            case .apply(flow.y, let n, [.variable(flow.x)]) where n < names.count: return .variable(names[n])
            case .variable(flow.y): return .variable(names[0])
            case Self.prime: return .variable(names[1])
            default: return node
            }
        }
        guard !open.hasUnknownFunction, !open.usesCalculus, let f = algebra.form(open) else { return nil }
        let atoms = names.map { algebra.atom(.variable($0)) }
        guard atoms.allSatisfy({ f.bottom.degree(in: $0) == 0 }), f.top.terms.keys.allSatisfy({ m in atoms.reduce(0) { $0 + m.power(of: $1) } < 2 }) else { return nil }
        func over(_ p: Poly) -> Expr? { (try? Fraction(p, f.bottom)).map(algebra.expr) }
        var factors: [Expr] = []
        for atom in atoms {
            let c = f.top.coefficients(in: atom)
            guard let factor = c.count > 1 ? over(c[1]) : .zero else { return nil }
            factors.append(factor)
        }
        guard let right = over(-atoms.reduce(f.top) { $0.coefficients(in: $1)[0] }), !factors[flow.order].isZero else { return nil }
        func hasFunction(_ e: Expr) -> Bool { e.depends(on: flow.y) || e.hasUnknownFunction }
        let sides = flow.equation.exprs
        let isTidy = sides[0].terms.allSatisfy(hasFunction) && !hasFunction(sides[1])
        let left = !isWritten ? nil : isTidy ? flow.equation.left!.latex : Expr.total((sides[0] - sides[1]).terms.filter(hasFunction)).latex
        return LinearFlow(factors: factors, right: right, left: left)
    }

    /// The left side for a formula in the place of y.
    func left(_ linear: LinearFlow, _ value: Expr, _ x: String) -> Expr? {
        var parts: [Expr] = [], derivative = value
        for (n, factor) in linear.factors.enumerated() {
            if n > 0 { derivative = derivative.differentiated(by: x) }
            if !factor.isZero { parts.append(.multiply([factor, derivative])) }
        }
        let result = Expr.add(parts)
        return result.isUndefined ? nil : result
    }

    /// Judges a line about a part of the solution of a linear equation; `nil` leaves it to the other rules.
    mutating func parts(_ chain: Chain) -> Finding? {
        guard let flow = state.flow else { return nil }
        if let finding = named(chain, flow) { return finding }
        guard !chain.exprs.contains(where: \.usesCalculus) || chain.exprs[0].isMultiplier else { return nil }
        return multiplier(chain, flow) ?? numbers(chain, flow) ?? constants(chain, flow)
    }

    // MARK: y_h and y_p

    private enum Role { case base, extra, other }

    /// `y_{h}`, `y_{p}`
    private func role(_ name: String, _ y: String) -> Role? {
        guard name.hasPrefix(y + "_{") else { return nil }
        let index = name.dropFirst(y.count + 2).replacingOccurrences(of: "\\text", with: "").replacingOccurrences(of: "\\mathrm", with: "").filter(\.isLetter)
        switch index {
        case "h", "H", "c", "hom": return .base
        case "p", "P", "s", "part", "sp", "inh", "PI": return .extra
        default: return .other
        }
    }

    /// `y_{p}`
    func isParticular(_ name: String, _ y: String) -> Bool { role(name, y) == .extra }

    private mutating func named(_ chain: Chain, _ flow: Flow) -> Finding? {
        var name: String?, order = 0
        switch chain.exprs[0] {
        case .variable(let own): name = own
        case .apply(let own, let n, let arguments) where arguments.count == 1 && arguments[0].name != nil: (name, order) = (own, n)
        default: break
        }
        guard let name, let role = role(name, flow.y) else {
            // y_{p}''-3y_{p}'+2y_{p} = 4x is no other equation.
            return chain.exprs.contains(where: { e in e.contains { if case .apply(let own, let n, _) = $0 { return n > 0 && self.role(own, flow.y) != nil } else { return false } } }) ? .silent : nil
        }
        let value = chain.exprs[1]
        guard role != .other, !value.usesCalculus, !value.hasUnknownFunction, let linear = linear(flow) else { return order > 0 ? .silent : nil }
        if order > 0 { return derivative(value, order, role == .base ? flow.base : flow.extra, chain, flow) }
        return role == .base ? base(value, linear, chain, flow) : extra(value, linear, chain, flow)
    }

    /// `y_{p}' = A` for `y_{p} = Ax+B`
    private func derivative(_ new: Expr, _ order: Int, _ part: Flow.Part?, _ chain: Chain, _ flow: Flow) -> Finding {
        guard let part else { return .silent }
        for (value, fault) in [(part.value, part.fault), (part.own, part.fault)] where isSame((0..<order).reduce(value) { e, _ in e.differentiated(by: flow.x) }, new) == true { return .correct(follows: fault) }
        guard part.fault == nil, case .different(let found?) = identity.compare(.derivative(part.value, by: flow.x, order: order), new), let right = found.right ?? algebra.form((0..<order).reduce(part.value) { e, _ in e.differentiated(by: flow.x) }).map(algebra.expr) else { return .silent }
        return .wrong(found.mistake, correction: chain.left!.latex + "=" + right.latex)
    }

    /// `y_{h} = Ce^{-2x}`
    private mutating func base(_ value: Expr, _ linear: LinearFlow, _ chain: Chain, _ flow: Flow) -> Finding? {
        let constants = value.variables.subtracting(flow.parameters).subtracting([flow.x]).sorted()
        guard value.depends(on: flow.x) || !constants.isEmpty, constants.allSatisfy({ isConstant($0, flow.y) || $0.hasPrefix("C") }), let own = left(linear, value, flow.x), let isRight = isSame(own, .zero) else { return nil }
        state.flow!.base = Flow.Part(value: value, fault: isRight ? nil : line)
        guard isRight else {
            if let fault = ownRoots(value, flow) {
                state.flow!.base!.fault = fault
                return .correct(follows: fault)
            }
            let turned = turned(value, linear, flow)
            return .wrong(misfit(value, own, .zero, linear, flow, weight: 5), correction: turned.map { chain.left!.latex + "=" + $0.latex })
        }
        if let twice = repeated(value, constants, linear, flow) { return twice }
        if constants.isEmpty {
            let right = Expr.multiply([.variable("C")] + value.factors)
            return .incomplete(Mistake(.missingConstant, "Every multiple of this is a solution as well, so there has to be a constant in front.", weight: 5), correction: flow.order == 1 ? chain.left!.latex + "=" + right.latex : nil)
        }
        return .correct()
    }

    /// `C_{1}e^{2x}+C_{2}e^{2x}`: two constants, but only one of them counts.
    private func repeated(_ value: Expr, _ constants: [String], _ linear: LinearFlow, _ flow: Flow) -> Finding? {
        guard constants.count > 1, constants.count <= flow.order else { return nil }
        let functions = constants.map { value.differentiated(by: $0) }
        for i in functions.indices {
            for k in functions.indices where i < k && !functions[i].variables.contains(constants[i]) {
                let (f, g) = (functions[i], functions[k])
                // \frac{V_{0}x}{d} has two letters that the problem gives.
                if f.depends(on: constants[k]), ![constants[i], constants[k]].allSatisfy({ ["A", "B", "C", "D", "K", "c", "k"].contains($0.prefix(1)) }) { continue }
                guard isSame(.multiply([f, g.differentiated(by: flow.x)]), .multiply([g, f.differentiated(by: flow.x)])) == true else { continue }
                let other = Expr.multiply([.variable(flow.x), g]), fits = left(linear, other, flow.x).flatMap { isSame($0, .zero) } == true
                let hint = "$\(constants[i])$ and $\(constants[k])$ stand in front of the same function, so together they are only one constant." + (fits ? " A double root also gives the solution \(other.neat.inline)." : "")
                let right = Expr.add([.multiply([.variable(constants[i]), f]), .multiply([.variable(constants[k]), other])])
                return .incomplete(Mistake(.differentialEquation, hint, weight: 5), correction: fits && constants.count == 2 ? flow.y + "=" + right.latex : nil)
            }
        }
        return nil
    }

    /// `y_{p} = Ax+B`, `y_{p} = 2x+3`
    private mutating func extra(_ value: Expr, _ linear: LinearFlow, _ chain: Chain, _ flow: Flow) -> Finding? {
        let letters = value.variables.subtracting(flow.parameters).subtracting([flow.x]).sorted()
        guard !linear.right.isZero, letters.count < 5, let own = left(linear, value, flow.x) else { return nil }
        guard !letters.isEmpty else {
            guard let isRight = isSame(own, linear.right) else { return nil }
            if let old = flow.extra, let fault = old.fault, !isRight, isSame(old.own, value) == true { return .correct(follows: fault) }
            // 4x+e^{x} is often done term by term.
            if !isRight, linear.right.terms.count > 1, linear.right.terms.contains(where: { isSame(own, $0) == true }) { return .correct() }
            state.flow!.extra = Flow.Part(value: value, fault: isRight ? nil : line)
            return isRight ? .correct() : .wrong(misfit(value, own, linear.right, linear, flow, weight: 5))
        }
        switch algebra.unknowns(letters, cancelling: [own - linear.right], by: flow.x) {
        case .values(let values):
            state.flow!.extra = Flow.Part(value: value, values: values)
            return .correct()
        case .open: return .silent
        case .impossible:
            for term in linear.right.terms where linear.right.terms.count > 1 { if case .values = algebra.unknowns(letters, cancelling: [own - term], by: flow.x) { return .silent } }
            let isInBase = isSame(own, .zero) == true
            let hint = isInBase ? "\(value.inline) solves the equation with $0$ on the right, so it gives $0$ and never \(linear.right.inline). Multiply it by $\(flow.x)$."
                : "No \(letters.count == 1 ? "value of $\(letters[0])$" : "choice of the letters") makes this fit: on the left there are terms that nothing cancels. Take in every kind of term that comes up when you differentiate."
            return .wrong(Mistake(.differentialEquation, hint, weight: 6), correction: isInBase ? chain.left!.latex + "=" + Expr.multiply([.variable(flow.x), value]).neat.latex : nil)
        }
    }

    /// `-3A+2(Ax+B) = 4x`, `2A = 4`, `A = 2`
    private mutating func numbers(_ chain: Chain, _ flow: Flow) -> Finding? {
        guard let part = flow.extra, !part.values.isEmpty, !chain.variables.isDisjoint(with: part.values.keys), chain.variables.isSubset(of: flow.parameters.union(part.values.keys).union([flow.x])) else { return nil }
        let whole = chain.exprs[0] - chain.exprs[1]
        func holds(_ values: [String: Expr]) -> Bool? { algebra.form(whole.replacing(values))?.isZero }
        guard let isRight = holds(part.values) else { return nil }
        let name = chain.solvedName.flatMap { part.values[$0] != nil && chain.exprs[1].variables.isDisjoint(with: part.values.keys) && !chain.exprs[1].depends(on: flow.x) ? $0 : nil }
        if let name { (state.flow!.extra!.found[name], state.found[name]) = (chain.exprs[1], chain.exprs[1]) }
        if isRight {
            if let name, part.found[name] != nil { state.flow!.extra!.fault = nil }
            return .correct()
        }
        if let fault = part.fault { return holds(part.values.merging(part.found) { $1 }) == true ? .correct(follows: fault) : .silent }
        // The letters may stand for something new by now.
        if part.isDone { return nil }
        state.flow!.extra!.fault = line
        if let name, let mistake = solving(chain, for: name, part.values) { return .wrong(mistake, correction: "\(name)=\(part.values[name]!.latex)") }
        if let name { return .wrong(Mistake(.differentialEquation, "Put \(part.value.inline) and its derivatives into the equation, and compare the two sides again.", weight: 5), correction: "\(name)=\(part.values[name]!.latex)") }
        let hint = whole.depends(on: flow.x) ? "Put \(part.value.inline) and its derivatives into the equation again." : "Compare again what stands in front of the same functions on both sides."
        return .wrong(Mistake(.differentialEquation, hint, weight: 5))
    }

    /// What went wrong in `k = \frac{1}{3}` below `-3k = 1`, a line that is right.
    private func solving(_ chain: Chain, for name: String, _ values: [String: Expr]) -> Mistake? {
        guard let above = state.claim?.written.chain, above.isEquation, above.variables == [name], algebra.form((above.exprs[0] - above.exprs[1]).replacing(values))?.isZero == true else { return nil }
        return equations.explain(above, .relation(chain))?.mistake
    }

    /// `C_{1}e^{x}+C_{2}e^{2x}` for `C_{1}e^{-x}+C_{2}e^{-2x}`, if that is a solution.
    private func turned(_ value: Expr, _ linear: LinearFlow, _ flow: Flow) -> Expr? {
        guard !linear.factors.contains(where: { $0.depends(on: flow.x) }) else { return nil }
        let turned = value.map { node -> Expr in
            if case .power(.constant(.e), let n) = node { return .power(.e, n.replacing(flow.x, with: .negative(.variable(flow.x))).neat) } else { return node }
        }
        return turned != value && left(linear, turned, flow.x).flatMap { isSame($0, .zero) } == true ? turned : nil
    }

    /// Why a formula is no solution: what the left side comes to.
    func misfit(_ value: Expr, _ own: Expr, _ right: Expr, _ linear: LinearFlow, _ flow: Flow, weight: Int) -> Mistake {
        if right.isZero, let turned = turned(value, linear, flow) {
            let hasWaves = value.contains { if case .function(let name, _) = $0 { return name.isTrigonometric } else { return false } }
            let hint = hasWaves ? "Check the sign in the exponent: the real part of the roots stands there."
                : flow.order == 1 ? "Check the sign in the exponent: \(value.inline) does not fit, but \(turned.inline) does." : "Check the signs in the exponents: a root $r$ of the characteristic equation gives $e^{r\(flow.x)}$."
            return Mistake(.differentialEquation, hint, weight: weight)
        }
        guard let left = linear.left, case let shown = tidy(own), shown.size(limit: 30) < 30 else { return Mistake(.differentialEquation, "Put this back into the equation to check: the two sides are not equal.", weight: weight) }
        return Mistake(.differentialEquation, "Put this into the equation to check: $\(left)$ is then \(shown.inline), not \(right.inline).", weight: weight)
    }

    // MARK: Constants from the values at the start

    /// `A = B = \frac{y_{0}}{2}`: every link says something.
    mutating func everyConstant(_ chain: Chain, _ flow: Flow) -> Finding? {
        guard chain.sides.count > 2, chain.exprs.count == chain.sides.count, chain.relations.allSatisfy({ $0 == .equal }) else { return nil }
        var worst: Finding?
        for i in 1..<chain.sides.count {
            guard let result = constants(Chain([chain.sides[i - 1], chain.sides[i]], [.equal]), state.flow ?? flow) else { continue }
            worst = worst.map { Finding.worse($0, result) } ?? result
        }
        return worst
    }

    /// `C_{1}+C_{2} = 1` and `C_{1} = 2` for `y = C_{1}e^{x}+C_{2}e^{2x}` with `y(0) = 1` and `y'(0) = 0`
    private mutating func constants(_ chain: Chain, _ flow: Flow) -> Finding? {
        guard let part = flow.whole, !flow.starts.isEmpty else { return nil }
        func at(_ start: Flow.Start) -> Expr { (0..<start.order).reduce(part.value) { e, _ in e.differentiated(by: flow.x) }.replacing(flow.x, with: start.x) }
        func again(_ start: Flow.Start) -> Mistake {
            let function = flow.y + String(repeating: "'", count: start.order)
            return Mistake(.substitution, "Put $\(flow.x)=\(start.x.latex)$ into $\(function)$ again: $\(function)(\(start.x.latex))=\(at(start).latex)$, and that has to be \(start.y.inline).", weight: 5)
        }
        /// `y'(0)` by its value on the page
        func known(_ e: Expr) -> Expr { flow.starts.reduce(e) { e, start in e.replacing(part: .apply(flow.y, primes: start.order, [start.x]), with: start.y) } }
        let letters = part.value.variables.subtracting(flow.parameters).subtracting([flow.x]).sorted(), (l, r) = (known(chain.exprs[0]), known(chain.exprs[1])), whole = l - r
        guard !whole.hasUnknownFunction, !whole.variables.isDisjoint(with: letters), whole.variables.isSubset(of: flow.starts.reduce(Set(letters).union(flow.parameters)) { $0.union($1.x.variables).union($1.y.variables) }) else { return nil }
        let unknowns = algebra.unknowns(letters, cancelling: flow.starts.map { at($0) - $0.y }, by: nil)
        guard case .values(let values) = unknowns else {
            // 3A+B = 5 for y'(0) = 5 alone
            guard unknowns == .open, part.fault == nil else { return nil }
            if flow.starts.contains(where: { Solver.isMultiple(Chain(at($0), .equal, $0.y), chain) }) { return .correct() }
            guard let start = flow.starts.first(where: { start in tidy(at(start)).variables == whole.variables && chain.exprs.contains { isSame($0, start.y) == true } }) else { return nil }
            state.flow!.whole!.fault = line
            return .wrong(again(start), correction: tidy(at(start)).latex + "=" + start.y.latex)
        }
        func holds(_ values: [String: Expr]) -> Bool? { isSame(whole.replacing(values), .zero) }
        guard let isRight = holds(values) else { return nil }
        // \psi(0) = 0 and \psi(L) = 0 are there for the solutions that are not zero everywhere.
        if !isRight, flow.order > 1, values.values.allSatisfy(\.isZero) { return nil }
        let name = chain.solvedName.flatMap { values[$0] != nil && r.variables.isDisjoint(with: letters) ? $0 : nil }
        state.flow!.whole!.values = values
        if let name { (state.flow!.whole!.found[name], state.found[name]) = (r, r) }
        if isRight { return .correct(follows: part.fault) }
        if let fault = part.fault, holds(values.merging(part.found) { $1 }) == true { return .correct(follows: fault) }
        if part.isDone { return nil }
        state.flow!.whole!.fault = part.fault ?? line
        if part.fault == nil, let name, let mistake = solving(chain, for: name, values) { return .wrong(mistake, correction: "\(name)=\(values[name]!.latex)") }
        // The value at the start that this line comes from
        func hasLetters(_ start: Flow.Start) -> Bool { tidy(at(start)).variables == whole.variables }
        let start = flow.starts.first { start in chain.exprs.contains { !$0.variables.isEmpty && isSame($0, at(start)) == true } } ?? flow.starts.first { start in hasLetters(start) && chain.exprs.contains { isSame($0, start.y) == true } } ?? flow.starts.first(where: hasLetters)
        guard let start else { return part.fault != nil ? .silent : .wrong(Mistake(.substitution, "Put the constants into the values at the start to check.", weight: 5), correction: name.map { "\($0)=\(values[$0]!.latex)" }) }
        func place(_ start: Flow.Start) -> String { "$\(flow.y)\(String(repeating: "'", count: start.order))(\(start.x.latex))$" }
        // C_{1}+2C_{2} = 1 for y'(0) = 0
        if let other = zip(chain.exprs, chain.exprs.reversed()).first(where: { !$0.0.variables.isEmpty && isSame($0.0, at(start)) == true })?.1, other.variables.isEmpty {
            let owner = flow.starts.first { $0.order != start.order && isSame($0.y, other) == true }.map { "The value \(other.inline) belongs to \(place($0))." }
            return .wrong(Mistake(.substitution, "With the constants, this is \(place(start)), which is \(start.y.inline)" + (owner.map { ". " + $0 } ?? ", not \(other.inline)."), weight: 5), correction: chain.exprs[0].latex + "=" + start.y.latex)
        }
        if part.fault != nil { return .silent }
        return .wrong(again(start), correction: name.map { "\($0)=\(values[$0]!.latex)" })
    }

    // MARK: The integrating factor

    /// `\mu = e^{x^{2}}` for `y'+2xy = x`
    private mutating func multiplier(_ chain: Chain, _ flow: Flow) -> Finding? {
        guard flow.order == 1, chain.exprs[0].isMultiplier, let name = chain.exprs[0].name ?? { if case .apply(let name, 0, _) = chain.exprs[0] { return name } else { return nil } }(), !flow.parameters.contains(name), flow.y != name, case let value = chain.exprs[1], value.variables == [flow.x], !value.hasUnknownFunction,
              let linear = linear(flow), !linear.factors[0].isZero, !linear.right.isZero else { return nil }
        let p = Expr.divide(linear.factors[0], linear.factors[1]), own = value.differentiated(by: flow.x)
        guard !own.isUndefined, let isRight = isSame(own, .multiply([p, value])) else { return nil }
        if isRight { return .correct() }
        // The equation may stand there multiplied by the factor already.
        guard isSame(linear.factors[1], .one) == true else { return nil }
        // |x|^{2} without the bars is as good.
        let exponent = p.antiderivative(by: flow.x, algebra).map { $0.map { node -> Expr in if case .function(.abs, let u) = node { return u } else { return node } } }
        let right = exponent.flatMap { algebra.form(.power(.e, algebra.written($0, by: flow.x))) }.map(algebra.expr)
        if let slope = flow.slope { state.flow!.slip = .init(slope: .divide(linear.right, linear.factors[1]) - .multiply([.divide(own, value), .variable(flow.y)]), truth: slope, line: line) }
        let shown = tidy(p).inline
        return .wrong(Mistake(.differentialEquation, "In front of \(Expr.variable(flow.y).inline) there is \(shown), so the factor is $e^{\\int \(tidy(p).latex)\\,d\(flow.x)}$.", weight: 5), correction: right.map { chain.left!.latex + "=" + $0.latex })
    }

    // MARK: Higher order

    /// The sides of the equation with a formula in the place of y.
    private func sides(_ flow: Flow, with value: Expr) -> [Expr]? {
        let sides = flow.equation.exprs.map { e in
            e.map { node -> Expr in
                switch node {
                case .apply(flow.y, let n, [.variable(flow.x)]): return (0..<n).reduce(value) { e, _ in e.differentiated(by: flow.x) }
                case .variable(flow.y): return value
                default: return node
                }
            }
        }
        return sides.contains { $0.hasOpenPart || $0.isUndefined } ? nil : sides
    }

    /// `y = C_{1}e^{x}+C_{2}e^{2x}` for `y''-3y'+2y = 0`
    mutating func higher(_ relation: Chain, _ chain: Chain, _ flow: Flow) -> Finding? {
        guard relation.solvedName == flow.y, let value = relation.right?.expr, value.depends(on: flow.x) || value.variables.isEmpty, let sides = sides(flow, with: value) else { return nil }
        let constants = value.variables.subtracting(flow.parameters).subtracting([flow.x]).subtracting(flow.starts.flatMap { [$0.x, $0.y] }.variables).sorted()
        switch Compare.values(sides[0], sides[1]) {
        case .equal, .equalInPart, .equalAfterRounding:
            state.scope.values[flow.y] = value
            guard constants.isEmpty else {
                let result = misplacedConstants(value, constants, flow)
                state.flow!.whole = Flow.Part(value: value, fault: result == nil ? nil : line)
                if let result { return result }
                if let twice = linear(flow).flatMap({ repeated(value, constants, $0, flow) }) { return twice }
                return .correct(note: constants.count < flow.order && flow.starts.isEmpty ? "This is one solution. The general solution has \(flow.order) constants in it." : nil)
            }
            for start in flow.starts {
                let own = (0..<start.order).reduce(value) { e, _ in e.differentiated(by: flow.x) }.replacing(flow.x, with: start.x)
                guard Compare.values(own, start.y) == .different else { continue }
                if let whole = flow.whole, let fault = whole.fault, isSame(whole.own, value) == true { return .correct(follows: fault) }
                let name = flow.y + String(repeating: "'", count: start.order)
                return .wrong(Mistake(.differentialEquation, "Here $\(name)(\(start.x.latex))$ is \(tidy(own).inline), not \(start.y.inline).", weight: 5))
            }
            return .correct(note: flow.starts.isEmpty ? "This is one solution. The general solution has \(flow.order) constants in it." : nil)
        case .different:
            if let finding = assembled(value, chain, flow) { return finding }
            if let fault = ownRoots(value, flow), !constants.isEmpty {
                state.scope.values[flow.y] = value
                state.flow!.whole = Flow.Part(value: value, fault: fault)
                return .correct(follows: fault)
            }
            // y = Ax+B and y = e^{rx} are first tries, whose letters are still to be found.
            let names = Set(constants.filter { $0.contains("_") || $0 == "C" }), isHomogeneous = self.sides(flow, with: .zero).map { Compare.values($0[0], $0[1]).isEqual } ?? false
            var isTry = false
            value.visit { node in
                switch node {
                case .power(_, let n) where !n.variables.isDisjoint(with: constants): isTry = true
                case .function(_, let u) where !u.variables.isDisjoint(with: constants): isTry = true
                default: break
                }
            }
            /// Ae^{x}+Be^{2x}+2e^{3x}: with 0 on the right side, A and B are free.
            let loose = value.terms.filter { !$0.variables.isDisjoint(with: constants) }
            let isFree = !loose.isEmpty && loose.count < value.terms.count && linear(flow).flatMap { left($0, .add(loose), flow.x) }.map { isSame($0, .zero) == true } == true
            guard !isTry, constants.isEmpty ? flow.whole != nil && !flow.starts.isEmpty : isHomogeneous || names.count == constants.count || isFree, constants.allSatisfy({ isConstant($0, flow.y) || $0.hasPrefix("C") }), flow.parameters.isEmpty else { return nil }
            state.scope.values[flow.y] = value
            if !constants.isEmpty { state.flow!.whole = Flow.Part(value: value, fault: line) }
            if let linear = linear(flow), let own = left(linear, value, flow.x) { return .wrong(misfit(value, own, linear.right, linear, flow, weight: 4), correction: linear.right.isZero ? turned(value, linear, flow).map { chain.left!.latex + "=" + $0.latex } : nil) }
            return .wrong(Mistake(.differentialEquation, "Put this back into $\(flow.equation.latex)$ to check: it does not fit.", weight: 4))
        default: return nil
        }
    }

    /// `y = A(e^{x}+e^{-x})` for `y = Ae^{x}+Be^{-x}` with `y(0) = 0`: a constant is gone, but the value at the start does not come out.
    private func misplacedConstants(_ value: Expr, _ constants: [String], _ flow: Flow) -> Finding? {
        guard let whole = flow.whole, whole.fault == nil, !flow.starts.isEmpty else { return nil }
        let before = whole.value.variables.subtracting(flow.parameters).subtracting([flow.x]).subtracting(flow.starts.flatMap { [$0.x, $0.y] }.variables), gone = before.count - constants.count
        guard gone > 0, before.isSuperset(of: constants) else { return nil }
        var off: (start: Flow.Start, own: Expr)?, count = 0
        for start in flow.starts {
            let own = (0..<start.order).reduce(value) { e, _ in e.differentiated(by: flow.x) }.replacing(flow.x, with: start.x)
            if own.isUndefined { return nil }
            if Compare.values(own, start.y).isEqual { count += 1 } else if off == nil, tidy(own - start.y).variables.isSubset(of: constants) { off = (start, tidy(own)) }
        }
        guard count < gone, let off, !off.own.variables.isEmpty else { return nil }
        return .wrong(Mistake(.substitution, "Here $\(flow.y)\(String(repeating: "'", count: off.start.order))(\(off.start.x.latex))$ is \(off.own.inline), not \(off.start.y.inline). Put the constants in again.", weight: 6))
    }

    /// A solution that is put together from parts with a slip in one of them, or without one of them.
    mutating func assembled(_ value: Expr, _ chain: Chain, _ flow: Flow) -> Finding? {
        if let whole = flow.whole, let fault = whole.fault, !whole.found.isEmpty, isSame(whole.own, value) == true { return .correct(follows: fault) }
        if let base = flow.base, let extra = flow.extra, let fault = base.fault ?? extra.fault, isSame(.add([base.value, extra.own]), value) == true {
            state.flow!.whole = Flow.Part(value: value, fault: fault)
            return .correct(follows: fault)
        }
        guard value.depends(on: flow.x), flow.families.isEmpty, let linear = linear(flow), linear.left != nil, !linear.right.isZero, let own = left(linear, value, flow.x), isSame(own, .zero) == true else { return nil }
        guard let extra = flow.extra else {
            state.flow!.base = Flow.Part(value: value)
            return .correct(note: "This solves the equation with $0$ on the right side. A solution for \(linear.right.inline) still has to be added.")
        }
        return .wrong(Mistake(.differentialEquation, "This only solves the equation with $0$ on the right side. The solution for \(linear.right.inline) has to be added.", weight: 6), correction: chain.left!.latex + "=" + (value + extra.own).latex)
    }
}

extension Expr {
    /// `\mu`, `\mu(x)`, `I(x)`
    fileprivate var isMultiplier: Bool {
        switch self {
        case .variable(let name): return ["\\mu", "I", "M", "\\rho", Words.integratingFactor].contains(name)
        case .apply(let name, 0, let all): return ["\\mu", "I", "M", "\\rho"].contains(name) && all.count == 1 && all[0].name != nil
        default: return false
        }
    }
}
