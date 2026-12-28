import Foundation

/// What is written beside an integral: `u = x^{2}+1`, `du = 2x\,dx`, `dv = e^{x}dx`, `x = 0 \Rightarrow u = 1`.
extension Judge {
    /// Judges such a note and stays with the integral. `nil` if the line is something else.
    mutating func sideNote(_ claim: Claim, _ step: Step) -> Finding? {
        let chains: [Chain]
        switch claim {
        case .chain(let chain): chains = [chain]
        case .all(let all):
            chains = all.compactMap(\.chain)
            guard chains.count == all.count, chains.count <= 8 else { return nil }
        default: return nil
        }
        if let below = below(claim, step) { return below }
        let before = state
        var result = Finding.silent
        let isList = chains.contains { if case .apply(_, 1, _)? = $0.left?.expr { return true } else { return false } }
        for chain in chains {
            guard chain.modulus == nil, chain.sides.count > 1, chain.relations.allSatisfy({ $0 == .equal }), let finding = note(chain, step) ?? (isList ? half(chain) : nil) else {
                let slopes = state.integration.slopes
                state = before
                state.integration.slopes = slopes
                return nil
            }
            result = Finding.worse(result, chains.count > 1 ? finding.whole(chain) : finding)
        }
        let after = state
        state = before
        (state.scope, state.integration) = (after.scope, after.integration)
        state.integration.aside = chains.last.flatMap { last in last.right?.expr.hasIntegral == true ? last.solvedName.map { .init(name: $0, line: line) } : nil }
        return result
    }

    /// `du = 2x\,dx = \int e^{u}\,du`: the integral above goes on behind the note.
    func noteBeforeIntegral(_ step: Step) -> (note: Step, rest: Step)? {
        guard isInsideIntegral else { return nil }
        var all: [Claim]
        if case .all(let several) = step.claim { all = several } else { all = [step.claim] }
        guard let last = all.last?.chain, last.sides.count > 2, last.modulus == nil, last.relations.allSatisfy({ $0 == .equal }), let left = last.left?.expr, left.variables.contains(where: Expr.isDifferential), !left.hasIntegral,
              last.sides[1]?.expr.hasIntegral == false, last.sides[2]?.expr.hasIntegral == true else { return nil }
        all[all.count - 1] = .chain(Chain(Array(last.sides.prefix(2)), [.equal]))
        var (note, rest) = (step, step)
        note.claim = all.count == 1 ? all[0] : .all(all)
        rest.claim = .chain(Chain([nil] + last.sides.dropFirst(2), Array(last.relations.dropFirst())))
        return (note, rest)
    }

    /// `= e^{x}` directly below `v = \int e^{x}\,dx`
    private mutating func below(_ claim: Claim, _ step: Step) -> Finding? {
        guard let chain = claim.chain, chain.left == nil, chain.sides.count > 1, let aside = state.integration.aside, aside.line == line - 1, let new = chain.sides[1]?.expr else { return nil }
        state.integration.aside = nil
        if let strand = state.integration.strand, identity.compare(strand.written, new, explains: false).isEqual { return nil }
        let before = state
        let finding = sideNote(.chain(Chain([Side(.variable(aside.name))] + chain.sides.dropFirst(), chain.relations)), step)
        guard let finding, finding != .silent else {
            state = before
            return nil
        }
        return finding
    }

    private var isInsideIntegral: Bool { state.integration.origin != nil }

    private mutating func note(_ chain: Chain, _ step: Step) -> Finding? {
        guard let left = chain.left?.expr, let right = chain.sides[1]?.expr else { return nil }
        if chain.isEquation, (left.variables.union(right.variables)).contains(where: Expr.isDifferential) { return differentials(left, right) }
        switch left {
        case .variable(let name): return letter(name, right, chain, step)
        case .apply(let name, 1, let arguments): return arguments.count == 1 ? arguments[0].name.flatMap { prime(name, $0, right, chain, step) } : nil
        case .apply(let name, 0, let arguments):
            guard arguments.count == 1 else { return nil }
            if let x = arguments[0].name { return function(name, x, right, chain) }
            // u(0) = 1
            guard isInsideIntegral, arguments[0].variables.isEmpty, state.scope.values[name] != nil, right.variables.isEmpty else { return nil }
            return usual(chain, step)
        default: return nil
        }
    }

    /// `f(x) = x` next to `g'(x) = \cos x`
    private mutating func half(_ chain: Chain) -> Finding? {
        guard isInsideIntegral, chain.sides.count == 2, case .apply(let name, 0, let arguments)? = chain.left?.expr, arguments.count == 1, let x = arguments[0].name, let body = chain.right?.expr, !body.usesCalculus, !body.hasUnknownFunction else { return nil }
        state.scope.functions[name] = .init(parameters: [x], body: body)
        return .silent
    }

    /// As if no integral were around. A constant is not asked for.
    private mutating func usual(_ chain: Chain, _ step: Step) -> Finding {
        (state.claim, state.expression, state.known, state.hasBounds) = (nil, nil, [], true)
        return calculus(chain, step) ?? self.chain(chain, step)
    }

    // MARK: u and v

    private mutating func letter(_ name: String, _ right: Expr, _ chain: Chain, _ step: Step) -> Finding? {
        guard name != state.integration.name, !right.hasMatrix, !right.depends(on: name) else { return nil }
        let value = chain.right!.expr
        if let slope = state.integration.slopes[name], state.scope.values[name] == nil || state.scope.values[name] == value, value.depends(on: slope.x) || value.variables.isEmpty {
            // v = \int e^{x}\,dx = e^{x}
            if chain.sides.count > 2 || value.hasIntegral {
                let finding = usual(chain, step)
                if !finding.isAccepted { state.integration.slopes[name]!.fault = line }
                state.scope.values[name] = value.hasIntegral ? nil : value
                if finding != .silent || value.hasIntegral { return finding }
            }
            return antiderivative(name, value, slope)
        }
        guard isInsideIntegral, name != "y", Self.isSideName(name) else { return nil }
        let letters = Set([state.integration.origin?.integralLetter, state.integration.strand?.written.integralLetter].compactMap { $0 })
        if value.variables.isEmpty, !value.hasIntegral {
            // u = 1 where x = 0, also in one line: x = 0: u = 1
            let place = step.conditions.flatMap { plainValues($0) }.first { inner(name, of: $0.key) != nil }.map { Integration.Corner(x: $0.key, value: $0.value) }
            if let corner = place ?? state.integration.corner, let g = inner(name, of: corner.x) { return self.corner(name, value, corner, g) }
            guard letters.contains(name), state.integration.origin?.contains(where: \.hasBounds) == true, chain.sides.count == 2 else { return nil }
            state.integration.corner = .init(x: name, value: value)
            return .silent
        }
        if letters.contains(name) {
            // x = \frac{u-1}{2} for u = 2x+1
            if let u = right.variables.sorted().first(where: { inner($0, of: name) != nil }) {
                let g = inner(u, of: name)!
                switch identity.compare(right.replacing(u, with: g), .variable(name), explains: false) {
                case .equal: return .correct()
                case .different:
                    let found = equations.explain(Chain(.variable(u), .equal, g), .relation(chain))
                    let root = solver.solve(.variable(u), g, for: name).roots.first
                    state.integration.hasSlip = true
                    return .wrong(found?.mistake ?? Mistake(.differentSolution, "Solve $\(u)=\(g.latex)$ for \(Expr.variable(name).inline) again.", weight: 3), correction: root.map { "\(name)=\(tidy($0.expr).latex)" })
                default: return .silent
                }
            }
            guard right.variables.contains(where: { !letters.contains($0) }) else { return nil }
        } else if right.variables.isDisjoint(with: letters) { return nil }
        if value.hasIntegral || chain.sides.count > 2 {
            let finding = usual(chain, step)
            state.scope.values[name] = value.hasIntegral ? nil : value
            if case .integral(let a, let x, nil, nil) = right { state.integration.slopes[name] = .init(x: x, value: a, fault: finding.isAccepted ? nil : line) }
            return finding
        }
        state.scope.values[name] = value
        state.integration.slopes[name] = nil
        return .silent
    }

    private static func isSideName(_ name: String) -> Bool { name.first == "\\" || name.first?.isLowercase == true }

    /// `x = 0 \Rightarrow u = 1`
    private func corner(_ u: String, _ value: Expr, _ corner: Integration.Corner, _ g: Expr) -> Finding {
        let right = g.replacing(corner.x, with: corner.value)
        switch identity.compare(right, value, explains: false) {
        case .equal: return .correct()
        case .different:
            let known = tidy(right).latex
            return .wrong(Mistake(.boundsNotChanged, "Put $\(corner.x)=\(corner.value.latex)$ into $\(u)=\(g.latex)$ again: this gives $\(known)$.", weight: 5), correction: "\(u)=\(known)")
        default: return .silent
        }
    }

    /// `v = \frac{1}{2}e^{2x}` for `dv = e^{2x}dx`
    private mutating func antiderivative(_ name: String, _ value: Expr, _ slope: Integration.Slope, as left: String? = nil) -> Finding {
        state.scope.values[name] = value
        let constant = value.variables.contains(where: Expr.isConstantOfIntegration) ? value : value + .variable("C")
        // C_{1}+C_{2}e^{x} with a constant of its own as a factor
        if value.terms.contains(where: { $0.depends(on: slope.x) && $0.variables.subtracting(slope.value.variables).contains(where: Expr.isConstantOfIntegration) }) { return .silent }
        switch identity.compare(.integral(slope.value, by: slope.x, from: nil, to: nil), constant) {
        case .equal, .partly:
            state.integration.slopes[name]?.fault = nil
            return .correct()
        case .different(let diagnosis):
            guard let diagnosis, constant.variables.subtracting(slope.value.variables).allSatisfy({ Expr.isConstantOfIntegration($0) || $0 == slope.x }) else { return .silent }
            state.integration.slopes[name]?.fault = line
            let right = diagnosis.right.map { Expr.total($0.terms.filter { $0.name.map(Expr.isConstantOfIntegration) != true }) }
            return .wrong(diagnosis.mistake, correction: right.map { "\(left ?? name)=\($0.latex)" })
        default: return .silent
        }
    }

    /// `u' = 2x`, `\frac{du}{dx} = 2x`
    private mutating func prime(_ name: String, _ x: String, _ right: Expr, _ chain: Chain, _ step: Step) -> Finding? {
        guard name != "y", !right.hasOpenPart, !right.usesCalculus else { return nil }
        let isKnown = known(name, x) != nil
        // w'(z) = 0 asks where that is so.
        if isInsideIntegral ? !isKnown || chain.sides.count == 2 : !isKnown && !right.variables.isEmpty { state.integration.slopes[name] = .init(x: x, value: right) }
        guard isInsideIntegral else { return nil }
        guard isKnown else { return .silent }
        let finding = usual(chain, step)
        if !finding.isAccepted { state.integration.slopes[name]?.fault = line }
        return finding
    }

    /// `g(x) = \sin x` for `g'(x) = \cos x`, or `F(x) = x^{2}+x` for `f(x) = 2x+1`
    private mutating func function(_ name: String, _ x: String, _ right: Expr, _ chain: Chain) -> Finding? {
        guard chain.sides.count == 2, !right.usesCalculus else { return nil }
        if isInsideIntegral, let slope = state.integration.slopes[name], slope.x == x, state.scope.functions[name] == nil {
            let finding = antiderivative(name, right, slope, as: chain.left!.latex)
            state.scope.values[name] = nil
            state.scope.functions[name] = .init(parameters: [x], body: right)
            return finding
        }
        guard name.count == 1, name.first?.isUppercase == true, right.depends(on: x) else { return nil }
        var integrand: Expr?
        if let f = state.scope.functions[name.lowercased()], f.parameters == [x] { integrand = f.body } else if case .integral(let a, x, _, _)? = state.integration.origin { integrand = a }
        guard let integrand, integrand.depends(on: x), !integrand.hasUnknownFunction, !right.hasUnknownFunction else { return nil }
        let constant = right.variables.contains(where: Expr.isConstantOfIntegration) ? right : right + .variable("C")
        switch identity.compare(.integral(integrand, by: x, from: nil, to: nil), constant) {
        case .equal:
            state.scope.functions[name] = .init(parameters: [x], body: right)
            if let result = otherConstant(name, x, right) { return result }
            return .correct()
        case .different(let diagnosis?) where diagnosis.mistake.weight >= 3 || diagnosis.mistake.kind == .differentiatedInstead:
            state.scope.functions[name] = .init(parameters: [x], body: right)
            let body = diagnosis.right.map { Expr.total($0.terms.filter { $0.name.map(Expr.isConstantOfIntegration) != true }) }
            return .wrong(diagnosis.mistake, correction: body.map { chain.left!.latex + "=" + $0.latex })
        default: return nil
        }
    }

    /// `F(x) = x^{2}+2` after `\int 2x\,dx = x^{2}+C` and `C = 3`, or with `F(1) = 4`
    private func otherConstant(_ name: String, _ x: String, _ right: Expr) -> Finding? {
        guard right.variables == [x] else { return nil }
        for fact in state.known.reversed() where fact.isEquation && fact.exprs.count == 2 {
            guard case .apply(name, 0, let place) = fact.exprs[0], place.count == 1, place[0].variables.isEmpty, fact.exprs[1].variables.isEmpty, case let own = right.replacing(x, with: place[0]), Compare.values(own, fact.exprs[1]) == .different else { continue }
            return .wrong(Mistake(.integral, "Here $\(name)(\(place[0].latex))$ is \(tidy(own).inline), not \(fact.exprs[1].inline). Check the constant.", weight: 6))
        }
        guard let whole = state.integration.strand?.written, let c = whole.variables.first(where: Expr.isConstantOfIntegration), let value = state.found[c] ?? state.given[c], value.variables.isEmpty, case let own = whole.replacing(c, with: value), own.variables == [x], Compare.values(own, right) == .different else { return nil }
        return .wrong(Mistake(.substitution, "Put $\(c)=\(value.latex)$ into \(whole.inline) again.", weight: 6), correction: "\(name)(\(x))=\(tidy(own).latex)")
    }

    // MARK: Differentials

    /// `du = 2x\,dx`, `x\,dx = \frac{1}{2}du`, `dx = \frac{du}{2x}`
    private mutating func differentials(_ left: Expr, _ right: Expr) -> Finding? {
        guard !left.usesCalculus, !right.usesCalculus, !left.hasMatrix, !right.hasMatrix else { return nil }
        let letters = left.variables.union(right.variables).filter(Expr.isDifferential).map { String($0.dropFirst()) }.sorted()
        // dn^{g} is the change of the amount of gas.
        guard ![left, right].contains(where: { $0.contains { if case .power(.variable(let name), _) = $0 { return Expr.isDifferential(name) } else { return false } } }) else { return nil }
        if letters.count == 1 { return lonely(letters[0], left, right) }
        guard letters.count == 2 else { return nil }
        var (w, z) = (letters[0], letters[1])
        if slope(w, z) == nil { swap(&w, &z) }
        guard let slope = slope(w, z) else { return unknown(letters, left, right) }
        guard let written = ratio(left, right, w, z) else {
            // dx = \frac{2x}{du}
            guard case .quotient(let above, let below) = right.unsigned.1, let own = [w, z].first(where: { left == .variable("d" + $0) }), case let other = own == w ? z : w, below.depends(on: "d" + other), !above.depends(on: "d" + other), !above.depends(on: "d" + own) else { return .silent }
            let rule = "$d\(w)=\(shorter(slope.value).withDifferential(z))$", correction = own == z ? quotient(.divide(.one, slope.value), "d" + w) : shorter(slope.value).withDifferential(z)
            return .wrong(Mistake(.integralFactor, "The $d\(other)$ cannot end up below: \(own == z ? "from \(rule), divide both sides by \(shorter(slope.value).inline)" : "multiply by $d\(z)$, which gives \(rule)").", weight: 6), correction: "d\(own)=" + correction)
        }
        func inX(_ e: Expr) -> Expr { inner(w, of: z).map { e.replacing(w, with: $0) } ?? e }
        let (a, b) = (inX(slope.value), inX(written))
        switch identity.compare(a, b, explains: false) {
        case .equal, .partly: return .correct()
        case .different: break
        default: return .silent
        }
        guard b.variables.isSubset(of: a.variables.union([w, z]).union(inner(w, of: z)?.variables ?? [])) else { return .silent }
        if let old = state.integration.slopes[w], let fault = old.fault, identity.compare(inX(old.value), b, explains: false).isEqual { return .correct(follows: fault) }
        state.integration.slopes[w] = .init(x: z, value: written, fault: line)
        let isPlain = left == .variable("d" + w), rule = "$d\(w)=\(shorter(slope.value).withDifferential(z))$"
        if isPlain, let g = inner(w, of: z) {
            var mistake = Mistake(.derivative, "Differentiate $\(w)=\(g.latex)$ again: this has to be $\\frac{d\(w)}{d\(z)}$ times $d\(z)$.", weight: 3)
            if case .different(let found?) = identity.compare(.derivative(g, by: z, order: 1), written), found.mistake.weight >= 3 { mistake = found.mistake }
            return .wrong(mistake, correction: "d\(w)=\(shorter(slope.value).withDifferential(z))")
        }
        // Solved for the same side, but right
        let size = left.replacing(["d" + w: .one, "d" + z: .one])
        let correction: String
        if left.depends(on: "d" + z) { correction = left.latex + "=" + quotient(.divide(size, slope.value), "d" + w) } else { correction = left.latex + "=" + tidy(.multiply([size, slope.value])).withDifferential(z) }
        return .wrong(Mistake(.integralFactor, isPlain ? "Compare this with \(rule)." : "This has to come from \(rule): do the same on both sides.", weight: 4), correction: correction)
    }

    /// `\frac{du}{2x}` for the factor `\frac{1}{2x}`
    private func quotient(_ factor: Expr, _ differential: String) -> String {
        let factor = shorter(factor), sign = factor.unsigned.isNegative ? "-" : ""
        guard case .quotient(let a, let b) = factor.unsigned.1 else { return factor.withDifferential(String(differential.dropFirst())) }
        return a.isOne ? sign + "\\frac{\(differential)}{\(b.latex)}" : sign + "\\frac{\(a.latex)}{\(b.latex)}\\,\(differential)"
    }

    /// `\frac{dw}{dz}` as far as it is known.
    private func slope(_ w: String, _ z: String) -> Integration.Slope? {
        if let g = inner(w, of: z) {
            let value = g.differentiated(by: z)
            return value.isUndefined ? nil : .init(x: z, value: value)
        }
        guard state.scope.values[w] == nil, let known = state.integration.slopes[w], known.x == z else { return nil }
        return known
    }

    /// `\frac{dw}{dz}` according to an equation between the two.
    private func ratio(_ left: Expr, _ right: Expr, _ w: String, _ z: String) -> Expr? {
        let whole = left - right
        func at(_ a: Expr, _ b: Expr) -> Expr { whole.replacing(["d" + w: a, "d" + z: b]) }
        guard Compare.values(at(.zero, .zero), .zero).isEqual else { return nil }
        if left == .variable("d" + w), !right.depends(on: "d" + w) { return tidy(right.replacing("d" + z, with: .one)) }
        let (a, b) = (at(.one, .zero), at(.zero, .one))
        // d\tau^{2} = dt^{2}-dx^{2}
        guard !Compare.values(a, .zero).isEqual, !Compare.values(b, .zero).isEqual, Compare.values(at(.two, .two), .multiply([.two, a + b])).isEqual, Compare.values(at(.two, .zero), .multiply([.two, a])).isEqual else { return nil }
        return tidy(.negative(.quotient(b, a)))
    }

    /// Nothing is known about either letter yet: `dv = e^{x}dx`.
    private mutating func unknown(_ letters: [String], _ left: Expr, _ right: Expr) -> Finding? {
        guard Set(letters) != ["x", "y"] else { return nil }
        let coefficients = (left - right).replacing(Dictionary(uniqueKeysWithValues: letters.map { ("d" + $0, Expr.one) }))
        guard let w = letters.first(where: { left == .variable("d" + $0) }) ?? letters.first(where: { !coefficients.depends(on: $0) }), let z = letters.first(where: { $0 != w }), let value = ratio(left, right, w, z) else { return nil }
        guard isInsideIntegral || state.integration.slopes[w] == nil else { return nil }
        state.scope.values[w] = nil
        state.integration.slopes[w] = .init(x: z, value: value)
        return .silent
    }

    /// `du = 2x` without the `dx`
    private mutating func lonely(_ w: String, _ left: Expr, _ right: Expr) -> Finding? {
        guard left == .variable("d" + w), !right.depends(on: "d" + w) else { return nil }
        if right.variables.isEmpty, let finding = differentialValue(w, right) { return finding }
        let letters = right.variables.union([state.integration.origin?.integralLetter ?? "x"]).sorted()
        for z in letters where z != w {
            var slope: Expr?
            if let k = self.slope(w, z)?.value { slope = k } else if let k = self.slope(z, w)?.value { slope = .divide(.one, k) }
            guard let slope else { continue }
            let form = tidy(slope), whole = quotient(slope, "d" + z)
            guard case .different(let found) = identity.compare(form, right) else {
                return .incomplete(Mistake(.derivative, "The $d\(z)$ is missing here.", isNotation: true), correction: "d\(w)=\(whole)")
            }
            guard let g = inner(w, of: z), right.variables.isSubset(of: g.variables), found != nil else { return .silent }
            state.integration.slopes[w] = .init(x: z, value: right, fault: line)
            var mistake = Mistake(.derivative, "Differentiate $\(w)=\(g.latex)$ again, and write the $d\(z)$ as well.", weight: 3)
            if case .different(let found?) = identity.compare(.derivative(g, by: z, order: 1), right), found.mistake.weight >= 3 { mistake = found.mistake }
            return .wrong(mistake, correction: "d\(w)=\(whole)")
        }
        // dv = e^{x}
        guard isInsideIntegral, let x = state.integration.origin?.integralLetter, right.depends(on: x) else { return nil }
        state.scope.values[w] = nil
        state.integration.slopes[w] = .init(x: x, value: right)
        return .silent
    }
}

extension Finding {
    /// Among several equations the correction needs its left side: `\frac{du}{dx} = 3` and not `3`.
    fileprivate func whole(_ chain: Chain) -> Finding {
        guard case .wrong(let mistake, let right?, let follows) = self, !right.contains("="), let left = chain.left else { return self }
        return .wrong(mistake, correction: left.latex + "=" + right, follows: follows)
    }
}

extension Expr {
    /// `dx`, `d\theta`
    static func isDifferential(_ name: String) -> Bool { name.count > 1 && name.first == "d" && name.dropFirst().first != "_" }
}
