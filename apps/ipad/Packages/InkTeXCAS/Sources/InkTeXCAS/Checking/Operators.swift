import Foundation

/// The operator `\frac{d}{dx}` in front of an expression with letters that depend on x: `\frac{d}{dx}(y^{2}) = 2y\frac{dy}{dx}`.
extension Judge {
    /// Judges a line that starts with such a derivative, or goes on from one.
    mutating func operation(_ claim: Claim, _ step: Step) -> Finding? {
        guard case .chain(let chain) = claim, chain.sides.count > 1, chain.modulus == nil, state.flow == nil, !state.hasMatrixLetters else { return nil }
        if chain.left != nil { state.slopes.isPartial = step.latex.contains("\\partial") }
        guard !state.slopes.isPartial, let old = chain.left?.expr ?? state.expression?.written, case .derivative(let a, let x, 1) = old, a.name == nil, let side = chain.sides[1], chain.relations[0] == .equal else { return nil }
        let others = a.variables.subtracting([x])
        guard !others.isEmpty, !a.hasOpenPart, !a.usesCalculus, !a.hasMatrix, others.allSatisfy({ state.scope.values[$0] == nil && state.scope.functions[$0] == nil }) else { return nil }
        let varying = others.subtracting(Self.constants)
        guard x == "t" || varying.contains("y") || !side.expr.variables.isEmpty && side.expr.usesCalculus, let line = RateLine(Chain(old, .equal, inner(side.expr, x)), latex: step.latex, varying: x == "t" ? varying : ["y"]), line.x == x, line.second == nil else { return nil }
        guard let right = line.chain.left?.expr, let new = line.chain.right?.expr, !right.isUndefined, !new.hasOpenPart else { return nil }
        var result: Finding
        if Compare.values(right, new).isEqual {
            result = .correct()
            state.expression = Strand(written: side.expr, line: self.line)
        } else {
            // With y as a constant: the old rules know best.
            let fixed = right.replacing(Dictionary(uniqueKeysWithValues: line.rates.map { ($0, Expr.zero) }))
            if !new.variables.contains(where: line.rates.contains), Compare.values(fixed, new).isEqual { return nil }
            guard let mistake = slip(line, a, right, new) else { return nil }
            result = .wrong(mistake, correction: DerivativeDiagnosis(algebra: algebra, budget: budget).opened(right).latex)
            state.expression = Strand(written: side.expr, truth: line.closed(right), fault: self.line, line: self.line)
        }
        if chain.sides.count > 2 { result = .worse(result, links(chain, from: 1, step)) }
        return result
    }

    /// `\frac{d}{dy}(y^{2})\cdot\frac{dy}{dx}` with the first part worked out
    private func inner(_ e: Expr, _ x: String) -> Expr {
        e.map { node in
            guard case .derivative(let b, let z, 1) = node, z != x, b.variables == [z], b.name == nil else { return node }
            return b.differentiated(by: z)
        }
    }

    private func slip(_ line: RateLine, _ a: Expr, _ right: Expr, _ new: Expr) -> Mistake? {
        guard let target = ExpressionDiagnosis.Fingerprint(new, names: right.variables.union(new.variables), integers: []) else { return nil }
        var best: Mistake?
        func offer(_ e: Expr, _ mistake: Mistake) {
            guard mistake.weight > best?.weight ?? Int.min, budget.check(), !e.isUndefined, target.matches(e), Compare.values(e, new).isEqual else { return }
            best = mistake
        }
        let letters = line.names
        for name in letters.sorted() { offer(right.replacing(line.rate(name), with: .one), forgotten(name, line)) }
        offer(right.replacing(Dictionary(uniqueKeysWithValues: letters.map { (line.rate($0), Expr.one) })), forgotten(letters.sorted()[0], line))
        for (wrong, mistake) in misdifferentiated(line.open(a, letters), line, letters) {
            offer(line.plain(wrong), Mistake(mistake.kind, line.worded(mistake.hint, letters), weight: mistake.weight))
        }
        for (k, term) in right.terms.enumerated() {
            for name in letters.sorted() where term.depends(on: line.rate(name)) {
                var parts = right.terms
                parts[k] = term.replacing(line.rate(name), with: .one)
                offer(.add(parts), forgotten(name, line))
            }
        }
        if let best { return best }
        guard !new.variables.isDisjoint(with: line.rates), new.variables.isSubset(of: right.variables.union(a.variables)), let name = letters.sorted().first(where: { a.depends(on: $0) }) else { return nil }
        return Mistake(.implicitDerivative, "Differentiate \(a.inline) again. Every part with $\(name)$ brings a factor $\(line.rate(name))$.", weight: 3)
    }
}
