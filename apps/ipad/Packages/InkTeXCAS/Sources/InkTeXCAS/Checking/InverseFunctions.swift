import Foundation

/// `f^{-1}(x) = \frac{x-3}{2}` for `f(x) = 2x+3`: put into `f`, it has to give `x` again.
extension Judge {
    func inverseFunction(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard chain.sides.count == chain.exprs.count, case .apply(let name, 0, let places)? = chain.left?.expr, name.hasSuffix("^{-1}"), places.count == 1, let f = original(String(name.dropLast(5)), before), let new = chain.exprs.last, !new.usesCalculus, !new.hasUnknownFunction, !new.hasPlusMinus else { return nil }
        let place = places[0], own = before.scope.resolve(new)
        func value(_ e: Expr) -> Expr { f.body.replacing(f.parameter, with: e) }
        let label = String(name.dropLast(5))
        if place.variables.isEmpty {
            guard own.variables.isEmpty, own.number().isFinite else { return nil }
            let back = value(own).number(), wanted = place.number(), gap = own.hasDecimals ? 0.02 * max(1, abs(wanted)) : 1e-9 * max(1, abs(wanted))
            if abs(back - wanted) <= gap { return .correct() }
            guard back.isFinite, abs(back - wanted) > 0.05 * max(1, abs(wanted)) || !own.hasDecimals else { return .silent }
            let isTurned = abs(own.number() * value(place).number() - 1) < 1e-9
            let hint = isTurned ? "$\(name)$ is the inverse function, not $\\frac{1}{\(label)}$." : "$\(name)(\(place.latex))$ is the place where $\(label)$ has the value $\(place.latex)$, but $\(label)(\(own.latex))=\(tidy(value(own)).latex)$."
            return .wrong(Mistake(.wrongInverse, hint, weight: 7), correction: Self.undone(f.body, f.parameter, place).map { chain.left!.latex + "=" + tidy($0).latex })
        }
        guard let x = place.name, own.variables == [x] || own.variables.isSubset(of: f.body.variables.subtracting([f.parameter]).union([x])) && own.depends(on: x) else { return nil }
        if Compare.values(value(own), place).isEqual || Compare.values(own.replacing(x, with: f.body), .variable(f.parameter)).isEqual { return isOnBranch(own, x, f, before) ? .correct() : .silent }
        // y = \frac{x+3}{2} above had the slip.
        for old in [before.swapped, before.claim] {
            guard let old, let fault = old.fault, let chain = old.written.chain, chain.solvedName != nil, let result = chain.right?.expr, result.variables.count == 1, let letter = result.variables.first else { continue }
            if Compare.values(result.replacing(letter, with: place), own).isEqual { return .correct(follows: fault) }
        }
        let points = [0.3, 1.7, 2.9, -1.3], isNear = own.hasDecimals && points.allSatisfy { point in let back = value(own).number([x: point]); return !back.isFinite || abs(back - point) < 0.05 * max(1, abs(point)) }
        guard !isNear, case .different = Compare.values(value(own), place) else { return .silent }
        var right = Self.undone(f.body, f.parameter, place).map(shaped)
        // \frac{x+4}{2} next to \frac{x-4}{2}, not \frac{x}{2}+2
        if case .quotient(let top, let below) = new, top.terms.count > 1, let whole = right, whole.terms.count > 1, case let joined = Expr.quotient(tidy(.multiply([whole, below])), below), Compare.values(joined, whole).isEqual { right = joined }
        let correction = right.map { chain.left!.latex + "=" + $0.latex }
        func says(_ e: Expr) -> Bool { Compare.values(e, own).isEqual }
        func wrong(_ hint: String) -> Finding { .wrong(Mistake(.wrongInverse, hint, weight: 7), correction: correction) }
        if says(.one / value(place)) { return wrong("$\(name)(\(x))$ is the inverse function, not $\\frac{1}{\(label)(\(x))}$. Solve $\(x)=\(value(.variable(x == "y" ? "x" : "y")).latex)$ for $\(x == "y" ? "x" : "y")$.") }
        if says(value(place)) { return wrong("This is $\(label)$ itself. Swap $x$ and $y$, then solve for $y$.") }
        // 2x+3: first take 3 away, then divide by 2.
        if let form = algebra.form(f.body), let a = algebra.form(f.body.differentiated(by: f.parameter)).map(algebra.expr), !a.variables.contains(f.parameter), form.isPolynomial {
            let b = tidy(f.body.replacing(f.parameter, with: .zero)), (isNegative, size) = b.unsigned
            if !b.isZero {
                let undo = isNegative ? "Subtracting $\(size.latex)$ is undone by adding $\(size.latex)$" : "Adding $\(size.latex)$ is undone by subtracting $\(size.latex)$"
                if says(place / a - b) || says(place / a + b) { return wrong("Undo the last step first: \(isNegative ? "add" : "subtract") $\(size.latex)$, and then divide all of it by $\(a.latex)$.") }
                if says((place + b) / a) { return wrong("\(undo). Check the sign.") }
                if says(a * (place - b)) || says(a * place - b) { return wrong("Multiplying by $\(a.latex)$ is undone by dividing by $\(a.latex)$.") }
            }
            if says((b - place) / a) { return wrong("Check the sign: put it into $\(label)$, which has to give $\(x)$ again.") }
        }
        let plain = value(own), joined = tidy(plain), back = joined.latex.contains("\\frac") && !plain.latex.contains("\\frac") ? plain : joined, shown = back.latex.count < 40 ? ", but here it is $\(back.latex)$" : ""
        return .wrong(Mistake(.wrongInverse, "Put it into $\(label)$ to check: $\(label)(\(name)(\(x)))$ has to be $\(x)$\(shown).", weight: 6), correction: correction)
    }

    /// Lines below `x = 2y+3`, which is `y = 2x+3` with the letters swapped, are solved for y. They go on from this line alone.
    mutating func afterSwap(_ finding: Finding, _ step: Step, _ before: Derivation) -> Finding {
        guard let chain = step.claim.chain, chain.isEquation, chain.sides.count == 2, chain.exprs.count == 2, step.claim.variables.count == 2, let x = chain.exprs[0].name ?? step.claim.variables.min() else {
            if step.claim.chain?.sides.count != 1 { state.swapped = nil }
            return finding
        }
        let names = step.claim.variables
        if let old = before.swapped, names == old.written.variables, finding.isAccepted {
            var fresh = Judge(before.broken(hasGap: false), line: line, budget: budget)
            for name in names { fresh.state.scope.values[name] = nil }
            fresh.state.claim = old
            let result = fresh.judge(step.claim, step)
            state.swapped = fresh.state.claim
            if finding != .silent { return finding }
            if case .wrong(let mistake, _, _) = result, mistake.weight < 5 { return finding }
            return result
        }
        state.swapped = nil
        // y = 2x+3 is on the page as a value or as a function.
        let other = names.first { $0 != x }!, bodies = [before.scope.values[x], before.slopes.curves[other], before.scope.values[other]].compactMap { $0 } + before.scope.functions.values.filter { $0.parameters == [x] }.map(\.body)
        guard x == "x", other == "y", chain.exprs[1].variables == [other], bodies.contains(where: { $0.variables == [x] && $0.replacing(x, with: .variable(other)) == chain.exprs[1] }) else { return finding }
        state.swapped = Strand(written: step.claim, line: line)
        return finding
    }

    /// The function that is turned round. Next to `y = 2x+3` it may have no name of its own.
    private func original(_ name: String, _ before: Derivation) -> Scope.Function? {
        if let f = before.scope.functions[name] { return f.parameters.count == 1 && !f.body.usesCalculus && !f.body.hasUnknownFunction && f.body.depends(on: f.parameter) ? f : nil }
        guard before.scope.functions.isEmpty, let body = before.slopes.curves["y"] ?? before.scope.values["y"], body.variables == ["x"], !body.usesCalculus else { return nil }
        return .init(parameters: ["x"], body: body)
    }

    /// `2+\sqrt{x-1}` and not `2-\sqrt{x-1}` for `f(x) = x^{2}-4x+5` with `x\geq 2`
    private func isOnBranch(_ own: Expr, _ x: String, _ f: Scope.Function, _ before: Derivation) -> Bool {
        let bounds = (before.limits + before.range).filter { single($0) == f.parameter }
        guard !bounds.isEmpty else { return true }
        let region = region(f.parameter), places = [-7.3, -3.1, -1.6, -0.4, 0.3, 1.2, 2.7, 3.4, 5.9, 9.2].filter { place in bounds.allSatisfy { region.holds($0, at: place) } }
        guard !places.isEmpty else { return true }
        return places.contains { place in abs(own.number([x: f.body.number([f.parameter: place])]) - place) < 1e-6 * max(1, abs(place)) }
    }

    private func shaped(_ e: Expr) -> Expr { let tidied = tidy(e); return tidied.latex.count <= e.latex.count ? tidied : e }

    /// What the letter is if the body has the value `y`: one step after the other is undone.
    private static func undone(_ body: Expr, _ x: String, _ y: Expr) -> Expr? {
        func has(_ e: Expr) -> Bool { e.depends(on: x) }
        switch body {
        case .variable(x): return y
        case .negative(let a): return undone(a, x, .negative(y))
        case .sum(let all):
            guard all.filter(has).count == 1, let part = all.first(where: has) else { return nil }
            return undone(part, x, all.filter { !has($0) }.reduce(y) { rest, term in term.unsigned.0 ? rest + term.unsigned.1 : rest - term })
        case .product(let all):
            guard all.filter(has).count == 1, let part = all.first(where: has) else { return nil }
            return undone(part, x, y / .times(all.filter { !has($0) }))
        case .quotient(let a, let b):
            if !has(b) { return undone(a, x, y * b) }
            if !has(a) { return undone(b, x, a / y) }
            // \frac{ax+b}{cx+d}
            let zero: [String: Expr] = [x: .zero], (p, q) = (a.differentiated(by: x), b.differentiated(by: x))
            guard !has(p.neat), !has(q.neat) else { return nil }
            return (b.replacing(zero) * y - a.replacing(zero)) / (p.neat - q.neat * y)
        case .power(let a, let n):
            if !has(n), let whole = n.int, whole > 1 { return undone(a, x, .root(y, index: n)) }
            if !has(a) { return undone(n, x, a == .e ? .function(.ln, y) : .log(base: a, y)) }
            return nil
        case .root(let a, let n): return has(n) ? nil : undone(a, x, .power(y, n))
        case .function(.ln, let a): return undone(a, x, .power(.e, y))
        default: return nil
        }
    }
}
