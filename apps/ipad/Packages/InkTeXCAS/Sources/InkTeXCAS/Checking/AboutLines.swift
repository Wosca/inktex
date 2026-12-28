import Foundation

extension StepChecker {
    /// What an unmarked line is, in one or two sentences with maths between dollar signs, so that an app never has to answer with nothing:
    /// an exercise to go on from, an equation that only holds for some values, a rounded number, or something that cannot be read yet.
    /// Only true statements: nothing here says that the line is wrong.
    public func about(_ line: MathLine) -> String {
        Worker.shared.run { Deadline.limited(milliseconds: 4 * limit) { described(line) }.value }
    }

    private func described(_ line: MathLine) -> String {
        let next = "Write the next step below it."
        switch line.obstacle {
        case .incomplete?: return "This line is not finished yet."
        case .unsupported?:
            if case .remark = read(line.latex, from: Derivation(), []) { return "There is nothing to calculate in this line." }
            return "I can't read this notation yet."
        case nil: break
        }
        guard case .line(let parsed) = read(line.latex, from: Derivation(), []), let claim = parsed.steps.last?.claim else { return "There is nothing to calculate in this line." }
        guard let chain = claim.chain, chain.sides.count > 1 else { return claim.chain == nil ? "I have nothing to compare this with yet. \(next)" : "This is an expression. \(next)" }
        guard chain.isEquation, let a = chain.left?.expr, let b = chain.right?.expr else { return "I have nothing to compare this with yet. \(next)" }
        let judge = Judge(Derivation(), line: 0, budget: Budget(milliseconds: limit))
        /// Numbers, functions and letters as in the line
        func written(_ text: String) -> String {
            var page = PageStyle(), mark = CheckMark(level: .correct, note: text)
            page.note(parsed, line.latex)
            mark.adapt(to: page, line: line.latex)
            return mark.note ?? text
        }
        // 0.3+0.01 = 0.3
        if a.variables.isEmpty, b.variables.isEmpty {
            guard parsed.units == nil, a.steps > 0, !a.usesCalculus, !a.hasMatrix, let exact = judge.algebra.form(a)?.constant, exact != judge.algebra.form(b)?.constant, let places = exact.decimalPlaces, places <= 8 else { return "I have nothing to compare this with yet. \(next)" }
            return written("Exactly, the left side is $\(Printer.decimal(exact, places: places))$.")
        }
        if chain.solvedName != nil { return "This says what $\(chain.solvedName!)$ is. \(next)" }
        if case .apply(let f, 0, let places) = a, !places.isEmpty, places.allSatisfy({ $0.name != nil }), !b.hasUnknownFunction { return "This defines $\(f)$. \(next)" }
        guard !a.usesCalculus, !b.usesCalculus, !a.hasMatrix, !b.hasMatrix, !a.hasOpenPart, !b.hasOpenPart, a.variables.union(b.variables).count == 1, let x = a.variables.union(b.variables).first else { return "I have nothing to compare this with yet. \(next)" }
        let found = judge.solver.solve(a, b, for: x)
        guard !found.isEverything else { return "This holds for every $\(x)$." }
        // \sin 2x = 2\sin x
        var rule = ""
        if a.variables == b.variables, case .different(let slip?) = judge.identity.compare(a, b), slip.isExplained, slip.mistake.weight >= 4, let right = slip.right, right != a, !right.isUndefined { rule = " As a rule, it would be $\(chain.left!.latex)=\(right.neat.latex)$." }
        if !found.hasMany, found.isComplete, found.roots.isEmpty { return written("No $\(x)$ makes this true." + rule) }
        // The solution of an exercise is not given away.
        return rule.isEmpty ? "This is an equation for $\(x)$. \(next)" : written("This is only true for some $\(x)$.\(rule)")
    }
}
