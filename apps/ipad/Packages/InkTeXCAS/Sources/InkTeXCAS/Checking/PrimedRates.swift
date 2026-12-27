import Foundation

/// Primes that mean change with time: `A' = 2\pi rr'` for `A = \pi r^{2}`, and `2xx'+2yy' = 0`.
extension Judge {
    /// Judges a line about calculus. After `A' = 2\pi rr'`, the line `A' = 30\pi` is a rate as well, and not the derivative by r.
    mutating func calculus(_ chain: Chain, _ step: Step) -> Finding? {
        guard step.latex.contains("'") || step.latex.contains("\\prime"), !step.latex.contains("{dx}") else { return slopes(chain, step) }
        let chain = byX(chain, step)
        let primed = Self.primed(chain)
        // x' is always read as change with time, so the other primes are as well.
        if Self.primed(chain, by: "t").contains("x") || hasInnerRate(primed) {
            let result = slopes(Self.timed(chain), step)
            if result != nil { state.slopes.timed = .init(names: Self.primed(Self.timed(chain), by: "t"), line: line) }
            return result
        }
        guard !primed.isEmpty, let page = state.slopes.timed else { return slopes(chain, step) }
        if let above = state.claim, above.line > page.line, let equation = above.written.chain, equation.variables.count > 1, !equation.exprs.contains(where: \.usesCalculus) {
            // Another curve, so another exercise.
            state.slopes.timed = nil
            return slopes(chain, step)
        }
        return slopes(primed.isSubset(of: page.names) || page.names.contains("x") ? Self.timed(chain) : chain, step)
    }

    /// `y' = 6u^{2}` below `y = (2x-1)^{3} = u^{3}` is still the slope by `x`, although there is no other letter on this line.
    private func byX(_ chain: Chain, _ step: Step) -> Chain {
        guard case .apply(let name, 1..., let arguments)? = chain.left?.expr, arguments.count == 1, let u = arguments[0].name, !["x", "t"].contains(u), !step.latex.contains("(\(u)"), !step.latex.contains("{d\(u)}"), state.scope.values["x"] == nil, formula(of: name, by: "x") != nil else { return chain }
        return chain.map { side in
            side.map { node in
                if case .apply(name, let order, arguments) = node, order > 0 { return .apply(name, primes: order, [.variable("x")]) }
                return node
            }
        }
    }

    /// Whether a letter in the formula of another one has a prime: `V' = 3x^{2}x'`. With `u = 2x+1` on the page, `y' = 5u^{4}u'` is the chain rule.
    private func hasInnerRate(_ primed: Set<String>) -> Bool {
        guard primed.count > 1 else { return false }
        func isPlain(_ name: String) -> Bool { state.scope.functions[name] == nil && curveValue(name)?.variables.isEmpty != false }
        // p'V+pV' = 0 for pV = 600
        let above = [state.claim?.written.chain, state.slopes.source].compactMap { $0 }
        if primed.allSatisfy(isPlain), above.contains(where: { $0.isEquation && !$0.variables.contains("x") && primed.isSubset(of: $0.variables) && !$0.exprs.contains(where: \.usesCalculus) }) { return true }
        return primed.contains { name in
            guard let body = curveValue(name), !body.depends(on: "x") else { return false }
            return primed.contains { inner in inner != name && body.depends(on: inner) && isPlain(inner) }
        }
    }

    /// The letters with a prime.
    private static func primed(_ chain: Chain, by x: String = "x") -> Set<String> {
        var names = Set<String>()
        for e in chain.exprs {
            e.visit { node in
                if case .apply(let name, let order, let arguments) = node, order > 0, arguments == [.variable(x)] { names.insert(name) }
            }
        }
        return names
    }

    private static func timed(_ chain: Chain) -> Chain {
        chain.map { side in
            side.map { node in
                if case .apply(let name, let order, let arguments) = node, order > 0, arguments == [.variable("x")] { return .apply(name, primes: order, [.variable("t")]) }
                return node
            }
        }
    }
}
