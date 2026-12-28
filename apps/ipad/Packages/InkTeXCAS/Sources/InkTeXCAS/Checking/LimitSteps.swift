import Foundation

/// Lines with limits: remarks such as `\frac{0}{0}`, a `\lim` that is no longer written, and the value for what comes after.
extension Judge {
    /// What the parser makes of "does not exist".

    /// Judges a line that has a limit in it or goes on from one. `nil` leaves it to the rules for any other line.
    mutating func limits(_ raw: Chain, _ step: Step) -> Finding? {
        guard raw.modulus == nil, !raw.sides.isEmpty else { return nil }
        var chain = raw
        let above = state.expression?.written, isHere = chain.exprs.contains(where: \.hasLimit)
        guard isHere || above?.hasLimit == true else { return nil }
        if isHere {
            chain.sides = chain.sides.map { $0.map { Side(withFormulas($0.expr), latex: $0.latex) } }
            state.hasBareLimit = false
            if chain.sides.contains(where: { $0?.latex.contains("\\frac{0}{0}") == true || $0?.latex.contains("\\infty}{") == true }) { chain.sides = chain.sides.map { $0.map(withoutRemark) } }
        }
        if chain.sides.count == 1 {
            if !isHere, LimitForm(chain.sides[0]!.expr, algebra) != nil { return .silent }
            return chain == raw ? nil : self.chain(chain, step)
        }
        guard var last = chain.left == nil ? above : chain.left?.expr else { return nil }

        var kept = Chain([chain.sides[0]], []), isBehindForm = false, isGuess = false, bare: Finding?
        for (relation, side) in zip(chain.relations, chain.sides.dropFirst()) {
            guard var side else { return nil }
            if last.hasLimit, relation.claimsEquality, side.expr != .noValue || side.latex.contains("0"), let form = LimitForm(side.expr, algebra) {
                if let mistake = misfit(side.expr, last) { return .wrong(mistake) }
                isBehindForm = form != .pole
                continue
            }
            if last.hasLimit, side.expr == .noValue {
                if Words.namesForm(side.latex) { continue }
                guard let finding = undefinedLimit(last) else { return nil }
                return kept.sides.count == 1 ? finding : .worse(self.chain(kept, step), finding)
            }
            isGuess = isGuess || isBehindForm && side.expr.variables.isEmpty && !side.expr.usesCalculus
            isBehindForm = false
            if relation == .equal, case .limit(let a, let x, let to, let direction) = last, side.expr.depends(on: x), !side.expr.hasLimit, !to.variables.contains(where: { $0 == x || $0.contains("{\(x)}") }) {
                if bare == nil, !state.hasBareLimit { bare = unfinished(a, side, x, to, direction, isLast: side == chain.right) }
                side = Side(.limit(side.expr, by: x, to: to, side: direction), latex: side.latex)
            }
            kept.sides.append(side)
            kept.relations.append(relation)
            last = side.expr
        }
        if kept.sides.count == 1 {
            guard kept.left != nil else { return .silent }
            return self.chain(kept, step)
        }
        if let result = parameter(kept, step) { return result }
        var result = calculus(kept, step) ?? self.chain(kept, step)
        // Right by chance: 0/0 is not 0.
        if isGuess, result.rank == 1 { result = .silent }
        if let bare, result.rank == 1 || result == .silent && !kept.exprs.contains(where: \.hasUnknownFunction) {
            state.hasBareLimit = true
            result = bare
        }
        if result.rank < 2, let first = logarithm(kept) { result = first.rank == 3 ? first : .worse(result, first) }
        settle(kept, result)
        return result
    }

    /// `\lim_{x\to 0}\frac{\sin ax}{x} = 3` and `\lim_{x\to 2^{-}}(ax+1) = \lim_{x\to 2^{+}}(x^{2}-a)` ask for `a`. What counts from here on is the equation between the values.
    private mutating func parameter(_ raw: Chain, _ step: Step) -> Finding? {
        let chain = raw.map(state.scope.resolve)
        guard chain.relations.allSatisfy({ $0 == .equal }), let left = chain.left?.expr, let (_, x, _, side) = left.asLimit, !left.variables.isEmpty, x != "h", !x.hasPrefix("\\Delta"), !chain.exprs.contains(where: { $0.hasUnknownFunction || $0.hasOpenLimit || $0.isLimitOfName }) else { return nil }
        // 2a+1 = \lim_{x\to 2^{-}}(ax+1) = \lim_{x\to 2^{+}}(x^{2}-a) = 4-a: two chains, with the question between them
        let other = side == 0 ? nil : chain.sides.firstIndex { $0?.expr.asLimit?.side == -side }
        if other == nil { guard chain.sides.count == 2, chain.sides[1]!.expr.variables.isEmpty, !chain.sides[1]!.expr.usesCalculus else { return nil } }
        let k = other ?? 1, right = chain.sides[k]!.expr
        guard !right.isInfinite, !identity.compare(left, right, explains: false).isEqual else { return nil }
        let p = identity.result(left), q = right.usesCalculus ? identity.result(right) : right
        guard p?.variables.isEmpty != true || q?.variables.isEmpty != true else { return nil }
        var result = Finding.silent
        for part in [Chain(Array(chain.sides[..<k]), Array(chain.relations[..<(k - 1)])), Chain(Array(chain.sides[k...]), Array(chain.relations[k...]))] where part.sides.count > 1 { result = .worse(result, self.chain(part, step)) }
        if let p, let q, !p.isInfinite, !q.isInfinite { condition(Chain(p, .equal, q)) } else { (state.expression, state.main) = (nil, nil) }
        return result
    }

    /// `= \lim_{h\to 0}\frac{h^{2}}{h}` and `= 0` below `\lim_{h\to 0}\frac{(x+h)^{2}-x^{2}}{h}` say what that limit is, although `x` is gone. `\lim_{x\to 2}(ax+1) = 5` asks for `a`.
    func isMeantAsLimit(_ old: Expr, _ new: Expr) -> Bool {
        guard let a = old.asLimit, new.variables.isSubset(of: old.variables), !old.hasUnknownFunction, !new.hasUnknownFunction else { return false }
        if let b = new.asLimit { return a.x == b.x && a.to == b.to && a.side == b.side }
        return a.x == "h" || a.x.hasPrefix("\\Delta")
    }

    /// `\lim_{n\to\infty}a_{n}`, `\sum_{n=1}^{\infty}a_{n}` and `\lim_{x\to 0}y` with the formulas of `a_{n}` and `y`
    func withFormulas(_ e: Expr) -> Expr {
        guard !state.scope.values.isEmpty || !state.scope.sequences.isEmpty else { return e }
        return e.map { node in
            let a: Expr, x: String
            switch node {
            case .limit(let body, let name, _, _), .series(let body, let name, _, _, _): (a, x) = (body, name)
            default: return node
            }
            let known = a.variables.reduce(into: [String: Expr]()) { result, name in
                guard name != x, let value = state.scope.formula(of: name) ?? state.scope.values[name], value.depends(on: x), !value.depends(on: name), !value.hasMatrix else { return }
                result[name] = value
            }
            // a_{n} is read as a function here.
            let body = state.scope.sequences.isEmpty ? a : a.map { part in
                guard case .apply(let name, 0, let index) = part, name.hasSuffix("_"), index.count == 1 else { return part }
                return state.scope.formula(of: "\(name){\(index[0].latex)}") ?? part
            }
            return node.with([body.replacing(known)] + node.children.dropFirst())
        }
    }

    /// `\ln L = \lim_{x\to\infty}\frac{\ln x}{x}` for `L = \lim_{x\to\infty}x^{1/x}`
    private func logarithm(_ chain: Chain) -> Finding? {
        guard chain.relations[0] == .equal, case .function(.ln, .variable(let name))? = chain.left?.expr, let known = state.scope.values[name], known.hasLimit, let new = chain.sides[1]?.expr, new.hasLimit else { return nil }
        let old = Expr.function(.ln, known), verdict = identity.compare(old, new)
        if verdict.isEqual { return .correct() }
        guard case .different(let diagnosis?) = verdict, let (body, _, _, _) = known.asLimit else { return nil }
        let inside = body.inline
        guard case .power = body else { return .wrong(Mistake(.limit, "This is not the limit of the logarithm of \(inside).", weight: 5), correction: diagnosis.correction) }
        return .wrong(Mistake(.logOfPower, "The logarithm of \(inside) turns the power into a product: $\\ln u^{v}=v\\ln u$.", weight: 6), correction: old.asLimit.map { Expr.limit($0.body, by: $0.x, to: $0.to, side: $0.side).latex })
    }

    /// `\lim_{x\to 0}\frac{\sin x}{x}\left(\frac{0}{0}\right)`: the form as a note behind the limit
    private func withoutRemark(_ side: Side) -> Side {
        let plain = side.expr.map { node -> Expr in
            guard case .product(let all) = node, all.contains(where: { $0.hasLimit || !$0.variables.isEmpty }) else { return node }
            return .times(all.filter { LimitForm($0, algebra).map { $0 == .pole } ?? true })
        }
        return plain == side.expr ? side : Side(plain)
    }

    /// `\lim_{h\to 0}(2x+h) = 2x+h`: the letter of the limit is still there.
    private func unfinished(_ old: Expr, _ side: Side, _ x: String, _ to: Expr, _ direction: Int, isLast: Bool) -> Finding {
        let whole = Expr.limit(side.expr, by: x, to: to, side: direction), letter = Expr.variable(x).inline
        let isPlain = !to.isInfinite && algebra.form(side.expr.replacing(x, with: to)) != nil
        if isLast, isPlain, Compare.values(old, side.expr).isEqual, algebra.form(old.replacing(x, with: to)) != nil {
            return .wrong(Mistake(.limit, "\(letter) goes to \(to.inline), so it cannot be left in the result. Put $\(x)=\(to.latex)$ in.", weight: 6), correction: identity.result(whole)?.latex)
        }
        let start = Expr.limit(.one, by: x, to: to, side: direction).latex.dropLast().trimmingCharacters(in: .whitespaces)
        return .incomplete(Mistake(.limit, "Keep writing $\(start)$ in front until \(isPlain || to.isInfinite ? "you let \(letter) go to \(to.inline)" : "the value is put in")."), correction: whole.latex)
    }

    /// `\lim_{x\to 0}\frac{3x+2}{x+1} = \frac{0}{0}`, although the numerator goes to 2.
    private func misfit(_ new: Expr, _ old: Expr) -> Mistake? {
        guard case .limit(let a, let x, let to, let side) = old, !a.hasUnknownFunction, case .quotient(let p, let q) = a.unsigned.1, case .quotient(let c, let d) = new.unsigned.1 else { return nil }
        for (part, written, name) in [(p, c, "numerator"), (q, d, "denominator")] {
            guard let right = part.exactLimit(by: x, to: to, side: side, algebra), let value = algebra.extended(written), !(right.isInfinite && value.isInfinite), !algebra.isSameValue(right, value) else { continue }
            return Mistake(.limit, "The \(name) \(part.inline) goes to \(right.inline) for $\(x)\\to \(to.latex)$, not to \(value.inline).", weight: 6)
        }
        return nil
    }

    /// Later lines work with the value: `\ln L = 0` after `\ln L = \lim_{x\to 0^{+}}x\ln x = 0`.
    private mutating func settle(_ chain: Chain, _ result: Finding) {
        guard let current = state.claim, current.line == line, let own = current.written.chain, own.isEquation, let left = own.left?.expr, !left.hasLimit, let right = own.right?.expr, right.hasLimit else { return }
        let value = identity.result(right)
        let end = chain.right.flatMap { $0.expr.variables.isEmpty && !$0.expr.usesCalculus ? $0.expr : nil } ?? value
        guard let end else { return }
        func settled(_ claim: Claim) -> Claim { claim.map { $0 == right ? end : $0 } }
        state.claim?.written = settled(current.written)
        state.origin = state.origin.map(settled)
        state.known = state.known.map { Chain($0.sides.map { $0.map { Side($0.expr == right ? end : $0.expr, latex: $0.latex) } }, $0.relations, modulus: $0.modulus) }
        guard case .wrong = result, let value else { return }
        state.claim?.truth = .chain(Chain(left, .equal, value))
        state.claim?.fault = line
    }
}

extension Judge {
    /// "does not exist" for a limit
    func undefinedLimit(_ old: Expr) -> Finding? {
        guard let (a, x, to, side) = old.asLimit else { return nil }
        switch a.approach(by: x, to: to, side: side, algebra) {
        case .split, .swings: return .correct()
        case .value(let value):
            guard !value.isInfinite else { return .correct() }
            let hint = side == 0 && !to.isInfinite ? "This limit exists: from both sides \(a.inline) goes to the same number." : "This limit exists: \(a.inline) goes to a number."
            return .wrong(Mistake(.limit, hint, weight: 5), correction: value.latex)
        case .unknown: return .silent
        }
    }
}
