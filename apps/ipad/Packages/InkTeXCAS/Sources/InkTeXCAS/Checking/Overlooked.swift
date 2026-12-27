import Foundation

/// Slips on a line that does not simply follow from the one above: two ratios of one angle, an interval where single solutions belong, the order in `f\circ g`.
extension Judge {
    func overlooked(_ claim: Claim, _ step: Step, before: Derivation, isMarked: Bool) -> Finding? {
        if state.ownLine == line { return nil }
        if let finding = composition(claim, step, before) ?? restated(claim, step, before, isMarked: isMarked) ?? ratios(claim, before) { return finding }
        if let finding = betweenSolutions(claim, step, before) ?? valuePutIn(claim, before) { return finding }
        if let finding = vectorFact(claim, step, before) ?? complexSquare(claim, before) { return finding }
        if let finding = oversight(claim, before, latex: step.latex) { return finding }
        if hasOwnName(step, claim, in: before) || claim.chain.flatMap(meeting) != nil { return nil }
        let found = budget.isTrial ? nil : repair(claim, before)
        // V_{L}(\omega_{0}) is a value of V_{L}, not a product.
        if case .wrong(let mistake, _, _)? = found, mistake.kind == .extraTerm, let name = mistake.hint.components(separatedBy: "$").dropFirst().first, step.latex.contains("(\(name))") || step.latex.contains("(\(name.replacingOccurrences(of: "{", with: "").replacingOccurrences(of: "}", with: "")))") { return nil }
        return found
    }

    /// `(f\circ g)(x) = g(f(x))`, `(f\circ g)'(x) = f'(x)g'(x)`
    private func composition(_ claim: Claim, _ step: Step, _ before: Derivation) -> Finding? {
        guard step.latex.hasComposition, let chain = claim.chain, chain.isEquation, chain.sides.count == 2, let left = chain.left?.expr, let right = chain.right.map({ calls($0.expr) }) else { return nil }
        // f and g next to a circle are functions, whatever g(f(x)) alone may stand for.
        func isFunction(_ e: Expr?) -> Bool { ["f", "g", "h", "u", "v"].contains(e?.name ?? "") }
        func calls(_ e: Expr) -> Expr {
            guard case .product = e else { return e }
            var open = e.factors[...], all: [Expr] = []
            while let first = open.popFirst() {
                guard let name = first.name, isFunction(first), !open.isEmpty else { all.append(first); continue }
                let count = isFunction(open.first) ? 2 : 1
                all.append(.apply(name, primes: 0, [calls(Expr.multiply(Array(open.prefix(count))))]))
                open = open.dropFirst(count)
            }
            return Expr.multiply(all)
        }
        func parts(_ e: Expr) -> (f: String, g: String, x: Expr)? {
            guard case .apply(let f, 0, let inner) = e, inner.count == 1, case .apply(let g, 0, let x) = inner[0], x.count == 1, f != g else { return nil }
            return (f, g, x[0])
        }
        func call(_ f: String, _ x: Expr, _ primes: Int = 0) -> Expr { .apply(f, primes: primes, [x]) }
        if let (f, g, x) = parts(left) {
            let name = "(\(f)\\circ \(g))(\(x.latex))", correction = "\(name)=\(left.latex)"
            let isKnown = before.scope.functions[f] != nil && before.scope.functions[g] != nil
            func says(_ e: Expr) -> Bool { right == e || Set(right.factors) == Set(e.factors) || isKnown && !measure(before.scope.resolve(left), right).isEqual && measure(before.scope.resolve(e), right).isEqual }
            if right == left { return .correct() }
            if says(call(g, call(f, x))) { return .wrong(Mistake(.substitution, "In $\(f)\\circ \(g)$ the function next to the brackets goes first: put $\(g)(\(x.latex))$ into $\(f)$.", weight: 7), correction: correction) }
            if says(call(f, x) * call(g, x)) { return .wrong(Mistake(.substitution, "The circle is no multiplication: put $\(g)(\(x.latex))$ into $\(f)$.", weight: 7), correction: correction) }
        }
        guard case .derivative(let body, _, 1) = left, let (f, g, x) = parts(body), before.scope.functions[f] == nil, before.scope.functions[g] == nil else { return nil }
        let right2 = Set(right.factors), outer = call(f, call(g, x), 1), inner = call(g, x, 1)
        let correction = "(\(f)\\circ \(g))^{\\prime}(\(x.latex))=\(Expr.multiply([outer, inner]).latex)"
        if right2 == [call(f, x, 1), inner] { return .wrong(Mistake(.chainRule, "Chain rule: the inside stays, so $\(f)^{\\prime}$ is taken at $\(g)(\(x.latex))$.", weight: 7), correction: correction) }
        if right2 == [outer] { return .wrong(Mistake(.chainRule, "Chain rule: multiply by the derivative of the inside, $\(inner.latex)$.", weight: 7), correction: correction) }
        return nil
    }

    /// `\sin\theta = \frac{3}{5}`
    func ratio(_ chain: Chain) -> (MathFunction, Expr, Expr)? {
        guard chain.relations.allSatisfy({ $0 == .equal || $0 == .approximately }), case .function(let f, let u)? = chain.left?.expr, [.sin, .cos, .tan].contains(f), !u.variables.isEmpty, let value = chain.exprs.last, value.variables.isEmpty, !value.hasPlusMinus, !value.usesCalculus, !value.isComplex, value.number().isFinite else { return nil }
        return (f, u, value)
    }

    /// `\cos\theta = \frac{2}{5}` where the page starts with `\sin\theta = \frac{3}{5}`: the squares add up to 1.
    private func ratios(_ claim: Claim, _ before: Derivation) -> Finding? {
        guard let chain = claim.chain, let (f, u, new) = ratio(chain) else { return nil }
        // \cos x(2\sin x-1) = 0 gives values for both, but not at the same time.
        let above = before.trail.claims.flatMap(\.written.chains) + before.known.filter { !$0.variables.isDisjoint(with: u.variables) }
        let about = above.filter { !$0.variables.isDisjoint(with: u.variables) }
        guard let first = about.first, let (g, v, old) = ratio(first), u == v, f != g, about.allSatisfy({ ratio($0) != nil }) else { return nil }
        let square = Expr.raise(old, 2), size = new.number()
        let expected: Expr
        switch (g, f) {
        case (.tan, .sin): expected = square / (1 + square)
        case (.tan, .cos): expected = 1 / (1 + square)
        case (_, .tan): expected = g == .sin ? square / (1 - square) : (1 - square) / square
        default: expected = 1 - square
        }
        let target = expected.number()
        guard target.isFinite, target >= 0, let form = algebra.form(.sqrt(expected)) else { return nil }
        let right = algebra.expr(form), sign = size < 0 ? right.negated : right
        if measure(sign, new).isEqual || new.hasDecimals && abs(target.squareRoot() - abs(size)) < 0.006 { return .correct() }
        // \cos x = \frac{1}{2} and \sin x = \frac{1}{2} may be two cases of an equation that is not on the page.
        let known = [0, 0.5, 0.5.squareRoot(), 0.75.squareRoot(), 1]
        if known.contains(where: { abs($0 - abs(old.number())) < 1e-3 }), known.contains(where: { abs($0 - abs(size)) < 1e-3 }) { return nil }
        let angle = u.terms.count > 1 ? "(\(u.latex))" : " " + u.latex, rule = "$\\sin^{2}\(angle)+\\cos^{2}\(angle)=1$"
        let given = "$\(first.latex)$"
        let hint = f != .tan && g != .tan && abs(1 - abs(old.number()) - abs(size)) < 1e-9 ? "It is the squares that add up to $1$, not the values: \(rule)."
            : f == .tan || g == .tan ? "This does not fit \(given). Use \(rule) and $\\tan\(angle)=\\frac{\\sin\(angle)}{\\cos\(angle)}$." : "This does not fit \(given): \(rule) has to hold."
        let shown = old.hasDecimals ? "\\approx " + String(format: "%.3g", target.squareRoot()) : "=" + right.latex
        return .wrong(Mistake(.trigIdentity, hint, weight: 7), correction: Expr.function(f, u).latex + (size < 0 ? shown.replacingOccurrences(of: "=", with: "=-").replacingOccurrences(of: "\\approx ", with: "\\approx -") : shown))
    }

    /// `x^{2}+y^{2}+2ixy = 5+12i` below `(x+iy)^{2} = 5+12i`: one side stays, the other is worked out with a slip.
    func complexSquare(_ claim: Claim, _ before: Derivation) -> Finding? {
        // The line above may count as two equations by now, one for the real parts and one for the imaginary parts.
        guard let new = claim.chain, new.isEquation, new.exprs.count == 2, case let old = before.sides + [before.lastExpr].compactMap({ $0 }), old.count == 2 else { return nil }
        for i in 0...1 where old[1 - i] == new.exprs[1 - i] && old[i].isComplex && !old[i].variables.isEmpty {
            guard case .different(let found?) = identity.compare(old[i], new.exprs[i]), found.mistake.weight >= 5, let right = found.right ?? identity.result(old[i]) else { continue }
            return .wrong(found.mistake, correction: i == 0 ? Chain(right, .equal, new.exprs[1]).latex : Chain(new.exprs[0], .equal, right).latex)
        }
        return nil
    }

    /// `F = 3a` below `F = ma` where the page says `m = 2`
    private func valuePutIn(_ claim: Claim, _ before: Derivation) -> Finding? {
        guard let new = claim.chain, new.isEquation, let name = new.solvedName, let e = new.exprs.last, !e.variables.isEmpty, !e.hasPlusMinus, let old = before.claim?.written.chain, old.isEquation, old.solvedName == name, let formula = old.right?.expr,
              !formula.usesCalculus, !formula.hasPlusMinus, !formula.hasMatrix, !e.usesCalculus else { return nil }
        let values = before.found.merging(before.scope.values) { $1 }.filter { $0.value.variables.isEmpty && !$0.value.hasPlusMinus && formula.depends(on: $0.key) }
        let known = formula.replacing(values)
        guard !values.isEmpty, e.variables == known.variables, case .different = measure(known, e), !measure(formula, e).isEqual, let form = algebra.form(known), case let parts = known.terms.map(algebra.neat) else { return nil }
        // 12+b in the order of the formula
        let result = form.isPolynomial && form.top.terms.count == parts.count ? Expr.total(parts) : algebra.neat(known)
        let correction = Chain(.variable(name), .equal, result).latex
        var numbers: Set<Rational> = []
        _ = e.contains { if let value = $0.rational { numbers.insert(value.magnitude) }; return false }
        for x in values.keys.sorted() {
            guard let value = values[x], let right = value.rational else { continue }
            let open = formula.replacing(values.filter { $0.key != x })
            for n in numbers.sorted() where n != right && measure(open.replacing(x, with: algebra.number(n)), e).isEqual {
                return .wrong(Mistake(.substitution, "Above it says $\(x)=\(value.latex)$, but here it is \(algebra.number(n).inline) that is put in for $\(x)$.", weight: 7), correction: correction)
            }
            // P = 20+b for P = 4a+b: the value cannot be seen any more.
            guard let slope = algebra.form(open.replacing(x, with: .one) - open.replacing(x, with: .zero)), !slope.isZero, let gap = algebra.form(.quotient(e - open.replacing(x, with: .zero), algebra.expr(slope)))?.constant, gap != right else { continue }
            // 5t^{2} for 4.905t^{2}
            if known.hasDecimals, abs(gap.double - right.double) < 0.03 * abs(right.double) { return nil }
            return .wrong(Mistake(.substitution, "Put in $\(x)=\(value.latex)$ again: \(formula.inline) becomes \(result.inline).", weight: 5), correction: correction)
        }
        // P = 12+b for P = 4a^{2}+b: only the number is another one.
        guard !known.hasDecimals, !e.hasDecimals, let gap = algebra.form(e - known)?.constant, !gap.isZero else { return nil }
        let given = values.keys.sorted().map { "$\($0)=\(values[$0]!.latex)$" }.joined(separator: " and ")
        return .wrong(Mistake(.substitution, "Put in \(given) again: \(formula.inline) becomes \(result.inline).", weight: 5), correction: correction)
    }

    /// `-3 < x < 3` for `x^{2} = 9`, and `x\in\{-3, 3\}` for `x^{2} < 9`
    private func betweenSolutions(_ claim: Claim, _ step: Step, _ before: Derivation) -> Finding? {
        guard let old = before.claim?.written, let x = single(old), single(claim) == x, !isSolved(old), let chain = old.chain, case let region = region(x), let known = region.stretches(old), let new = region.stretches(claim), !new.isEmpty else { return nil }
        func ends(_ all: [Stretch]) -> [Double] {
            all.flatMap { stretch -> [Double] in
                switch stretch {
                case .point(let root): return [root.value]
                case .open(let a, let b): return [a, b].compactMap { $0?.value }
                }
            }.sorted().reduce(into: []) { result, value in if result.last.map({ abs($0 - value) < 1e-9 * max(1, abs(value)) }) != true { result.append(value) } }
        }
        func areSame(_ a: [Double], _ b: [Double]) -> Bool { a.count == b.count && zip(a, b).allSatisfy { abs($0 - $1) < 1e-9 * max(1, abs($0)) } }
        let isOpen = { (stretch: Stretch) in stretch.root == nil }
        // x^{2} = 9 for the ends of x^{2} < 9, or for the zeros of a function
        let isOnlyEquation = !before.hasBounds && before.scope.functions.isEmpty && before.scope.values.isEmpty && before.trail.claims.allSatisfy { single($0.written) == x && $0.written.chains.allSatisfy(\.isEquation) }
        if chain.isEquation, isOnlyEquation, claim.isAnswer, known.count > 1, !known.contains(where: isOpen), new.contains(where: isOpen), areSame(ends(known), ends(new)) || known.count == 2 && areSame(ends(known), ends(new)) {
            return .wrong(Mistake(.differentSolution, "An equation has single solutions here. The values between them do not solve it.", weight: 7), correction: solutions(old, x, like: nil))
        }
        // x = \pm 3 may only say where the sides are equal, but a set is the answer.
        guard chain.relations.allSatisfy(\.isInequality), known.contains(where: isOpen), !new.contains(where: isOpen), areSame(ends(known), ends(new)) else { return nil }
        switch step.claim {
        case .member(_, _, isNot: false), .solutionSet: break
        default: return nil
        }
        return .wrong(Mistake(.inequalityRegion, "These are only the places where both sides are equal. The solution of an inequality is made of whole intervals: try a value between them.", weight: 7), correction: solutions(old, x, like: nil))
    }
}

extension String {
    /// `f\circ g`, but not `30^{\circ}`
    var hasComposition: Bool { replacingOccurrences(of: "\\^ *\\{? *\\\\circ", with: "", options: .regularExpression).contains("\\circ") }
}
