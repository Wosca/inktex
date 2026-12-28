import Foundation

/// `\frac{3x+5}{(x+1)(x+2)} = \frac{A}{x+1}+\frac{B}{x+2}`, and the search for its numbers.
struct PartialFractions: Equatable {
    var x: String
    /// The fraction, and the sum with the letters.
    var fraction: Expr
    var sum: Expr
    var letters: [String]
    /// What the letters are.
    var values: [String: Expr]
    /// What the student has for them.
    var found: [String: Expr] = [:]
    /// The line with a wrong value.
    var fault: Int?
    /// All numbers are known.
    var isDone = false
    /// `x = -1` was put in last.
    var point: Expr?
}

extension Judge {
    /// Judges a line about the numbers in partial fractions; `nil` leaves it to the other rules.
    mutating func partialFractions(_ claim: Claim, _ step: Step) -> Finding? {
        if let chain = claim.chain {
            if let finding = split(chain) { return finding }
            if compare(chain) { return nil }
        }
        guard let ansatz = state.ansatz else { return nil }
        if let chain = claim.chain, chain.left == nil, let finding = integrated(chain, ansatz) { return finding }
        let chains: [Chain]
        switch claim {
        case .chain(let chain): chains = [chain]
        case .all(let all): chains = all.compactMap(\.chain); if chains.count != all.count { return nil }
        default: return nil
        }
        guard chains.count < 7, chains.allSatisfy({ $0.modulus == nil && $0.sides.count > 1 && $0.left != nil && $0.relations.allSatisfy { $0 == .equal } }) else { return nil }
        // x = -1: A = 2
        var point = ansatz.point
        for case .chain(let chain) in step.conditions + chains.map(Claim.chain) where chain.solvedName == ansatz.x && chain.right?.expr.variables.isEmpty == true { point = chain.right?.expr }
        let rest = chains.filter { $0.solvedName != ansatz.x }
        if rest.isEmpty {
            guard ansatz.found.count < ansatz.letters.count else { return nil }
            state.ansatz!.point = point
            return .silent
        }
        guard rest.allSatisfy({ $0.variables.isSubset(of: ansatz.fraction.variables.union(ansatz.letters)) }) else { return nil }
        var result: Finding?
        for chain in rest {
            guard let finding = chain.variables.isDisjoint(with: ansatz.letters) ? filled(chain, ansatz) : numbers(chain, at: point) else { return nil }
            result = result.map { .worse($0, finding) } ?? finding
        }
        return result
    }

    // MARK: The parts

    /// Whether the parts can give the fraction at all.
    private mutating func split(_ chain: Chain) -> Finding? {
        guard chain.isEquation || chain.sides.count > 2 && chain.relations.allSatisfy({ $0 == .equal }), let right = chain.right?.expr, let left = chain.sides[chain.sides.count - 2]?.expr, right.terms.count > 1, case .quotient(let top, let bottom) = left, left.variables.count < 4, bottom.variables.count > 0, !left.usesCalculus else { return nil }
        let letters = right.variables.subtracting(left.variables).sorted()
        guard !letters.isEmpty, letters.count < 6, letters.allSatisfy({ $0.utf8.count == 1 || $0.hasPrefix("A_{") || $0 == "\\alpha" || $0 == "\\beta" }) else { return nil }
        let parts = right.terms.compactMap { term -> (Expr, Expr)? in if case .quotient(let p, let q) = term.unsigned.1 { return (p, q) } else { return nil } }
        guard parts.count > 0, let x = bottom.variables.sorted().first(where: { x in parts.allSatisfy { $0.1.depends(on: x) } }), right.terms.allSatisfy({ !$0.variables.isDisjoint(with: letters) || !$0.depends(on: x) }) else { return nil }
        // Every denominator divides the one on the left.
        guard let whole = algebra.form(bottom), parts.allSatisfy({ part in algebra.form(part.1).flatMap { try? algebra.divide(whole, $0) }?.isPolynomial == true }) else { return nil }
        switch algebra.unknowns(letters, cancelling: [left - right], by: x) {
        case .values(let values): state.ansatz = PartialFractions(x: x, fraction: left, sum: right, letters: letters, values: values)
        case .impossible: return impossible(top, bottom, parts, x).map { .wrong($0) }
        case .open: break
        }
        return nil
    }

    /// `3x+5 = A(x+1)+B` without the fractions that it comes from
    private mutating func compare(_ chain: Chain) -> Bool {
        guard state.ansatz?.isDone ?? true, !state.hasMatrixLetters, chain.isEquation, chain.sides.count == 2 else { return false }
        for (left, right) in [(chain.exprs[0], chain.exprs[1]), (chain.exprs[1], chain.exprs[0])] {
            let letters = right.variables.filter { ["A", "B", "C", "D", "E"].contains($0) }.sorted(), names = right.variables.subtracting(letters)
            guard letters.count > 1, letters.first == "A", letters[1] == "B", names.count == 1, let x = names.first, left.variables.isSubset(of: names), !left.isZero else { continue }
            let hasProduct = right.terms.contains { term in term.factors.count > 1 && term.factors.contains { $0.terms.count > 1 && $0.variables == [x] } }
            guard hasProduct, algebra.form(left)?.isPolynomial == true, algebra.form(right)?.isPolynomial == true, case .values(let values) = algebra.unknowns(letters, cancelling: [left - right], by: x) else { continue }
            state.ansatz = PartialFractions(x: x, fraction: left, sum: right, letters: letters, values: values)
            return true
        }
        return false
    }

    private func impossible(_ top: Expr, _ bottom: Expr, _ parts: [(Expr, Expr)], _ x: String) -> Mistake? {
        func degree(_ e: Expr) -> Int? { algebra.form(e).flatMap { $0.isPolynomial ? $0.top.degree(in: algebra.atom(.variable(x))) : nil } }
        guard let above = degree(top), let below = degree(bottom) else { return nil }
        if above >= below { return Mistake(.addedFractions, "The degree of the numerator has to be smaller than that of the denominator. Divide first.", weight: 6) }
        for factor in bottom.factors where factor.depends(on: x) {
            let (base, n) = factor.base
            guard let d = degree(base) else { return nil }
            let own = parts.filter { part in part.1.factors.contains { $0.base.0 == base } }
            if n > 1, own.count < n { return Mistake(.addedFractions, "The factor \(base.inline) comes \(n == 2 ? "twice" : "\(n) times"), so there has to be a fraction for every power: \((1...n).map { Expr.raise(base, Expr($0)).inline }.joined(separator: ", ")).", weight: 6) }
            if own.isEmpty { return Mistake(.addedFractions, "There is no fraction with the denominator \(base.inline).", weight: 6) }
            if d == 2, let form = algebra.form(base), algebra.factored(form) == nil, own.allSatisfy({ !$0.0.depends(on: x) }) { return Mistake(.addedFractions, "Above the quadratic \(base.inline) there has to be a term with \(Expr.variable(x).inline) as well: $B\(x)+C$.", weight: 6) }
        }
        return nil
    }

    // MARK: The numbers

    /// `3x+5 = A(x+2)+B(x+1)`, `A+B = 3`, `A = 2`
    private mutating func numbers(_ chain: Chain, at point: Expr?) -> Finding? {
        guard let ansatz = state.ansatz, chain.sides.count == 2, chain.exprs.count == 2 else { return nil }
        let whole = chain.exprs[0] - chain.exprs[1], isValue = chain.solvedName.map { ansatz.letters.contains($0) && !chain.right!.expr.depends(on: ansatz.x) && chain.right!.expr.variables.isDisjoint(with: ansatz.letters) } ?? false
        func holds(_ values: [String: Expr]) -> Bool? {
            let e = whole.replacing(values), at = point.map { e.replacing(ansatz.x, with: $0) } ?? e
            return algebra.form(at)?.isZero
        }
        guard let isRight = holds(ansatz.values) else { return nil }
        if isRight {
            if isValue, let name = chain.solvedName {
                if state.ansatz!.found[name] != nil, state.ansatz!.found[name] != chain.right!.expr { state.ansatz!.fault = nil }
                state.ansatz!.found[name] = chain.right!.expr
                state.found[name] = chain.right!.expr
                if state.ansatz!.found.count == ansatz.letters.count, state.ansatz!.fault == nil { state.ansatz!.isDone = true }
            }
            return .correct()
        }
        // With the wrong value from above
        if let fault = ansatz.fault, holds(ansatz.values.merging(ansatz.found) { $1 }) == true {
            if isValue, let name = chain.solvedName { state.ansatz!.found[name] = chain.right!.expr }
            return .correct(follows: fault)
        }
        if ansatz.isDone { return nil }
        if isValue, let name = chain.solvedName { return value(name, chain, ansatz, at: point) }
        guard chain.exprs.contains(where: { $0.variables.isDisjoint(with: ansatz.letters) }) else { return nil }
        if whole.depends(on: ansatz.x), point == nil { return cleared(chain, ansatz) }
        guard !whole.depends(on: ansatz.x) || point != nil else { return nil }
        let hint = point.map { "Put $\(ansatz.x)=\($0.latex)$ into both sides again." } ?? "Compare the coefficients of both sides again: those of \(Expr.variable(ansatz.x).inline), and the terms without it."
        return .wrong(Mistake(.addedFractions, hint, weight: 5))
    }

    private mutating func value(_ name: String, _ chain: Chain, _ ansatz: PartialFractions, at point: Expr?) -> Finding {
        let follows = ansatz.fault
        (state.ansatz!.fault, state.ansatz!.found[name], state.found[name]) = (ansatz.fault ?? line, chain.right!.expr, chain.right!.expr)
        // The place where all the other parts are gone
        var hint = "Put the numbers back into the fractions to check: together they do not give \(ansatz.fraction.inline)."
        if let part = ansatz.sum.terms.first(where: { $0.depends(on: name) }), case .quotient(let top, let bottom) = part.unsigned.1, top.name == name, case let (base, _) = bottom.base, let root = solver.solve(base, .zero, for: ansatz.x).roots.first?.expr, let rest = rest(of: ansatz, without: bottom), rest.depends(on: ansatz.x), algebra.form(rest.replacing(ansatz.x, with: root))?.isZero == false {
            hint = "Multiply both sides by \(bottom.inline) and put in $\(ansatz.x)=\(root.latex)$: only $\(name)$ is left on the right."
        }
        // 3x+5 = A(x+1)+B: at x = -1 only B is left.
        if case .quotient = ansatz.fraction {} else {
            let factors = ansatz.sum.terms.flatMap(\.factors).filter { $0.variables == [ansatz.x] }
            let roots = factors.flatMap { solver.solve($0, .zero, for: ansatz.x).roots.map(\.expr) }, whole = ansatz.sum
            let root = roots.first { root in ansatz.letters.allSatisfy { $0 == name || tidy(whole.replacing(ansatz.x, with: root)).depends(on: $0) == false } }
            hint = root.map { "Put $\(ansatz.x)=\($0.latex)$ into both sides: only the term with $\(name)$ is left on the right." } ?? "Put the numbers in to check: the right side does not become \(ansatz.fraction.inline)."
        }
        return .wrong(Mistake(.addedFractions, hint, weight: 5), correction: "\(name)=\(ansatz.values[name]!.latex)", follows: follows)
    }

    /// `3x+5 = A(x+1)+B(x+2)`
    private func cleared(_ chain: Chain, _ ansatz: PartialFractions) -> Finding? {
        guard case .quotient(let top, let bottom) = ansatz.fraction, let i = chain.exprs.firstIndex(where: { $0.variables.isDisjoint(with: ansatz.letters) }), chain.exprs[i].usesCalculus == false else { return nil }
        // Only if the left side is the numerator: it may have been multiplied by something else.
        guard algebra.form(chain.exprs[i]) == algebra.form(top) else { return nil }
        var right: [Expr] = [], rule: String?
        for term in ansatz.sum.terms {
            let (isNegative, size) = term.unsigned
            guard case .quotient(let p, let q) = size, let rest = rest(of: ansatz, without: q) else { return nil }
            let product = Expr.multiply(p.factors + rest.factors)
            right.append(isNegative ? .negative(product) : product)
            if rule == nil, rest.depends(on: ansatz.x) { rule = "Multiply every fraction by \(bottom.inline): \(size.inline) becomes \(product.inline)." }
        }
        return .wrong(Mistake(.addedFractions, rule ?? "Multiply every fraction by \(bottom.inline).", weight: 5), correction: top.latex + "=" + Expr.total(right).latex)
    }

    /// `x+2` for `\frac{A}{x+1}` in the parts of `\frac{3x+5}{(x+1)(x+2)}`
    private func rest(of ansatz: PartialFractions, without bottom: Expr) -> Expr? {
        guard case .quotient(_, let whole) = ansatz.fraction, let a = algebra.form(whole), let b = algebra.form(bottom), let rest = try? algebra.divide(a, b) else { return nil }
        return algebra.factored(rest) ?? algebra.expr(rest)
    }

    // MARK: Afterwards

    /// `\frac{3x+5}{(x+1)(x+2)} = \frac{2}{x+1}+\frac{1}{x+2}`
    private mutating func filled(_ chain: Chain, _ ansatz: PartialFractions) -> Finding? {
        guard chain.sides.count == 2, chain.exprs.count == 2, chain.variables.contains(ansatz.x), algebra.form(chain.exprs[0]) == algebra.form(ansatz.fraction), let own = algebra.form(chain.exprs[1]) else { return nil }
        if own == algebra.form(ansatz.fraction) { return .correct() }
        if let fault = ansatz.fault, own == algebra.form(ansatz.sum.replacing(ansatz.values.merging(ansatz.found) { $1 })) { return .correct(follows: fault) }
        guard chain.exprs[1].terms.count == ansatz.sum.terms.count else { return nil }
        let shown = algebra.factored(own) ?? algebra.expr(own)
        return .wrong(Mistake(.addedFractions, "Put the fractions back together to check: they give \(shown.inline).", weight: 5), correction: ansatz.fraction.latex + "=" + ansatz.sum.replacing(ansatz.values).neat.latex)
    }

    /// `= \int(\frac{1}{x+1}+\frac{1}{x+2})\,dx` and `= \ln|x+1|+\ln|x+2|+C` with a wrong number from above
    private mutating func integrated(_ chain: Chain, _ ansatz: PartialFractions) -> Finding? {
        guard let fault = ansatz.fault, chain.sides.count > 1, let new = chain.sides[1]?.expr, let strand = state.integration.strand ?? state.expression, strand.fault == nil, !identity.compare(strand.written, new, explains: false).isEqual else { return nil }
        let fraction = ansatz.sum.replacing(ansatz.values.merging(ansatz.found) { $1 })
        let old = strand.written.map { node -> Expr in
            switch node {
            case .integral(let a, ansatz.x, let from, let to) where algebra.form(a) == algebra.form(ansatz.fraction): return .integral(fraction, by: ansatz.x, from: from, to: to)
            case .integral(.quotient(let top, let bottom), ansatz.x, let from, let to) where algebra.form(top) == algebra.form(ansatz.fraction): return .integral(.quotient(fraction, bottom), by: ansatz.x, from: from, to: to)
            default: return node
            }
        }
        guard old != strand.written, identity.compare(old, new, explains: false).isEqual else { return nil }
        state.expression = Strand(written: new, truth: strand.written, fault: fault, line: line)
        state.integration.strand = state.expression
        return .correct(follows: fault)
    }
}

extension Expr {
    /// `x+1` and 2 for `(x+1)^{2}`
    fileprivate var base: (Expr, Int) {
        if case .power(let base, let n) = self, let n = n.int, n > 1 { return (base, n) }
        return (self, 1)
    }
}
