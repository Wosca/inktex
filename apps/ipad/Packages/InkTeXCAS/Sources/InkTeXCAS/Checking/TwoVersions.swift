import Foundation

/// A formula that the student rewrote with a slip: `f(x) = (x+1)^{2}` and then `f(x) = x^{2}+1`. The lines below may go on with either of the two.
struct TwoVersions: Equatable {
    var name: String
    /// What stood there before the slip; without parameters for `y = ...`.
    var truth: Scope.Function
    /// The line with the slip; `nil` if both may be meant, as in `f(x) = x^{2}-4` and then `f(x) = 5`.
    var line: Int?
    /// The formula with the slip, for `y = ...`.
    var own: Expr?
}

/// `f(x+h) = 2x^{2}+4xh+2h^{2}-x+h` with a slip in it: `f(x+h)-f(x)` below may go on with it.
struct WrongCall: Equatable {
    var call: Expr
    var value: Expr
    var line: Int

    /// Whether `e` is `f'(x)`.
    func isDifferentiated(_ e: Expr?) -> Bool {
        guard case .apply(let name, 0, _) = call, case .apply(name, 1, _)? = e else { return false }
        return true
    }
}

extension Judge {
    /// Judges a step with the formulas as the student has them, and if that does not work out, with what they should have been.
    mutating func bothVersions(_ step: Step, _ judge: (inout Judge, Step) -> Finding) -> Finding {
        let before = self, used = state.versions.filter { mentions($0.name, step.claim) }
        var finding = judge(&self, step)
        if !used.isEmpty {
            // y = 2x+6 below y = 2(x+3) = 2x+3: the slip is put right.
            if finding.isAccepted, let version = used.first(where: { $0.line != nil && step.claim.chain?.left?.expr.name == $0.name }), let new = step.claim.chain?.right?.expr, !new.variables.isEmpty, identity.compare(version.truth.body, new, explains: false).isEqual {
                restore(version)
                return finding
            }
            if case .correct(let note, nil) = finding { finding = .correct(note: note, follows: used.compactMap(\.line).max()) } else if !finding.isAccepted || finding == .silent {
                var other = before
                for version in used { other.restore(version) }
                if case .correct(let note, let source) = judge(&other, step) {
                    self = other
                    return .correct(note: note, follows: source)
                }
            }
        }
        if case .wrong = finding, !budget.isTrial {
            if let (other, result) = before.withWrongCalls(step, judge) {
                self = other
                return result
            }
            if let (other, result) = before.withOwnFormulas(step, judge), result.isAccepted || step.claim.chain?.right?.expr.variables.isEmpty == true {
                self = other
                return result
            }
            noteVersion(step.claim, before)
        }
        return finding
    }

    /// Whether the step is right with the wrong values from above.
    private func withWrongCalls(_ step: Step, _ judge: (inout Judge, Step) -> Finding) -> (Judge, Finding)? {
        let used = state.calls.filter { own in step.claim.chain?.left?.expr != own.call && step.claim.contains { (e: Expr) in e == own.call } }
        guard let last = used.map(\.line).max() else { return nil }
        var other = self, changed = step
        // f'(x) = \lim\frac{f(x+h)-f(x)}{h} = \ldots: what stands behind the derivative is worked out with the wrong value.
        let isSlope = step.claim.chain.map { chain in chain.sides.count > 2 && used.contains { $0.isDifferentiated(chain.left?.expr) } } == true
        let claim = isSlope ? Claim.chain(Chain(Array(step.claim.chain!.sides.dropFirst()), Array(step.claim.chain!.relations.dropFirst()))) : step.claim
        changed.claim = claim.map { e in used.reduce(e) { $0.replacing(part: $1.call, with: $1.value) } }
        guard case .correct(let note, _) = judge(&other, changed) else { return nil }
        for own in used { other.noteQuotient(claim, own) }
        return (other, .correct(note: note, follows: last))
    }

    /// `A = 7` for `r = 2` below `A = 2(r+3) = 2r+3`: right for the formula that the student goes on with. `nil` if that says nothing.
    private func withOwnFormulas(_ step: Step, _ judge: (inout Judge, Step) -> Finding) -> (Judge, Finding)? {
        var other = self, last: Int?
        for version in state.versions where version.line != nil {
            guard let own = version.own, own != version.truth.body, !own.variables.isEmpty else { continue }
            if !other.replaceKnown(version.name, by: own) {
                // c^{2} = a^{2}+b^{2} came before c = \sqrt{a^{2}+b^{2}} = a+b.
                guard !state.known.isEmpty, mentions(version.name, step.claim) else { continue }
                other.state.known.append(Chain(.variable(version.name), .equal, own))
            }
            last = version.line
        }
        guard let last else { return nil }
        switch judge(&other, step) {
        case .correct(let note, _): return (other, .correct(note: note, follows: last))
        case .wrong(let mistake, let correction, _): return (other, .wrong(mistake, correction: correction, follows: last))
        default: return nil
        }
    }

    /// Puts `A = 2r+3` in place of `A = 2(r+3)` in what is known from the lines above. Whether there was anything to change.
    @discardableResult private mutating func replaceKnown(_ name: String, by formula: Expr) -> Bool {
        func changed(_ chain: Chain) -> Chain {
            guard chain.relations.allSatisfy(\.claimsEquality), chain.left?.expr.name == name, chain.exprs.count > 1, !chain.exprs[1].variables.isEmpty else { return chain }
            return Chain(.variable(name), .equal, formula)
        }
        let known = state.known.map(changed)
        guard known != state.known else { return false }
        state.known = known
        if let chain = state.claim?.written.chain { state.claim!.written = .chain(changed(chain)) }
        return true
    }

    /// `\frac{f(x+h)-f(x)}{h} = 4x+2h+1` with a wrong `f(x+h)` leads to `f'(x) = 4x+1`.
    private mutating func noteQuotient(_ claim: Claim, _ own: WrongCall) {
        guard case .apply(let name, 0, let arguments) = own.call, let chain = claim.chain, let x = state.scope.functions[name]?.parameters.first, let last = chain.right?.expr else { return }
        let h: String
        switch chain.left?.expr {
        case .quotient(_, .variable(let name))?, .limit(.quotient(_, .variable(let name)), _, _, _)?: h = name
        default: return
        }
        guard arguments[0].depends(on: h), last.variables.isSubset(of: [x, h]) else { return }
        let slope = last.replacing(h, with: .zero)
        guard let known = self.slope(.apply(name, primes: 1, [.variable(x)])), algebra.form(slope) != nil else { return }
        state.slopes.add(.init(name: known.key, path: known.path, body: known.body, value: Strand(written: tidy(slope), truth: known.formula, fault: own.line, line: line)))
    }

    private func mentions(_ name: String, _ claim: Claim) -> Bool {
        claim.contains { (node: Expr) in
            switch node {
            // F(x) is the integral of f(x).
            case .variable(let other), .apply(let other, _, _): return other == name || name.count == 1 && other.lowercased() == name
            default: return false
            }
        }
    }

    private mutating func restore(_ version: TwoVersions) {
        if version.truth.parameters.isEmpty {
            state.scope.values[version.name] = version.truth.body
            replaceKnown(version.name, by: version.truth.body)
        } else { state.scope.functions[version.name] = version.truth }
        state.versions.removeAll { $0.name == version.name }
    }

    /// Takes the student's own formula from here on.
    private mutating func noteVersion(_ claim: Claim, _ before: Judge) {
        guard let chain = claim.chain, chain.sides.count > 1, chain.relations.allSatisfy(\.claimsEquality), let last = chain.right?.expr, !last.usesCalculus, !last.hasOpenPart, !last.hasMatrix else { return }
        let old = before.state.scope
        func note(_ name: String, _ truth: Scope.Function) {
            if !state.versions.contains(where: { $0.name == name }) { state.versions.append(TwoVersions(name: name, truth: truth, line: line, own: truth.parameters.isEmpty ? state.scope.values[name] : nil)) }
        }
        func redefine(_ name: String, _ f: Scope.Function) {
            let body = state.scope.resolve(last)
            guard body.variables.isSubset(of: f.body.variables.union(f.parameters)), !body.contains(where: { if case .apply(name, _, _) = $0 { return true } else { return false } }) else { return }
            state.scope.functions[name] = .init(parameters: f.parameters, body: body)
            note(name, f)
        }
        // v(t) = s'(t) = 5t and g(x) = (x+1)^{2} = x^{2}+1 give both versions in one line.
        let first = chain.sides.count > 2 ? chain.sides[1].map { before.worked(old.resolve($0.expr)) }.flatMap { $0.usesCalculus || $0.hasOpenPart || $0.hasMatrix || $0.variables.isEmpty ? nil : $0 } : nil
        switch chain.left?.expr {
        case .apply(let name, 0, let arguments)?:
            let names = arguments.compactMap(\.name)
            if let f = old.functions[name], f.parameters == names { redefine(name, f) }
            else if old.functions[name] != nil, let call = chain.left?.expr { state.calls = state.calls.filter { $0.call != call }.suffix(3) + [WrongCall(call: call, value: last, line: line)] }
            else if let first, old.functions[name] == nil, names.count == arguments.count, first.variables.isSubset(of: names) { redefine(name, .init(parameters: names, body: first)) }
        case .variable(let name)?:
            let body = old.values[name], own = state.scope.resolve(last)
            // A = x(20-2x) = 20x-x^{2}, also below A = xy
            if let first, old.functions[name] == nil, !first.depends(on: name), !own.variables.isEmpty, own.variables.isSubset(of: first.variables), body == nil || !identity.compare(first, own, explains: false).isEqual {
                if body == nil { noteCurve(name, own) }
                state.scope.values[name] = own
                state.versions.removeAll { $0.name == name }
                note(name, .init(parameters: [], body: first))
            } else if let body, !body.variables.isEmpty, state.scope.values[name] != body { note(name, .init(parameters: [], body: body)) }
        // f(x) = (x+1)^{2} and = x^{2}+1 below
        case nil:
            guard let name = before.state.topic, let above = before.state.expression else { break }
            if let f = old.functions[name], above.written == f.body || above.truth == f.body { redefine(name, f) }
            else if let body = old.values[name], above.written == body, case let own = state.scope.resolve(last), !own.variables.isEmpty, own.variables.isSubset(of: body.variables) {
                state.scope.values[name] = own
                note(name, .init(parameters: [], body: body))
            }
        default: break
        }
    }
}
