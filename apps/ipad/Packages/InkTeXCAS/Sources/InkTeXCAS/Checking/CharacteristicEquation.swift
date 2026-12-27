import Foundation

/// The characteristic equation `r^{2}-3r+2 = 0` of `y''-3y'+2y = 0` and its roots, which may be complex.
extension Judge {
    private static let rootNames: Set<String> = ["r", "\\lambda", "m", "k", "s", "p", "q", "D"]

    /// The left side in the letter r. Terms without y belong to the other part of the solution.
    private func characteristicForm(_ flow: Flow, _ r: String) -> Expr? {
        guard flow.equation.exprs.count == 2, !flow.parameters.contains(r), !flow.families.contains(where: { $0.constant == r }), !flow.equation.variables.contains(where: MatrixLetters.isName) else { return nil }
        let y = Expr.variable(r), terms = (flow.equation.exprs[0] - flow.equation.exprs[1]).terms.filter { $0.depends(on: flow.y) || $0.hasUnknownFunction }
        let form = Expr.total(terms.map { term in
            term.map { node -> Expr in
                switch node {
                case .apply(flow.y, let n, _): return .raise(y, Expr(n))
                case .variable(flow.y): return .one
                default: return node
                }
            }
        })
        guard !form.depends(on: flow.x), !form.isUndefined, let degree = algebra.form(form)?.top.coefficients(in: algebra.atom(y)).count, degree == flow.order + 1 else { return nil }
        return form
    }

    private var isBelowFlow: Bool { state.claim?.written.chain.map { $0.exprs.contains(where: \.hasUnknownFunction) } == true }

    /// `r^{2}-3r+2 = 0` or `\chi(r) = r^{2}-3r+2` for `y''-3y'+2y = 0`
    mutating func characteristic(_ chain: Chain) -> Finding? {
        guard let flow = state.flow, chain.variables.count == 1, let r = chain.variables.first, Self.rootNames.contains(r), isBelowFlow else { return nil }
        // m = 4 for the mass in E' = mvv', also next to v' = 2
        guard !flow.equation.variables.contains(r), chain.solvedName == nil || flow.equation.exprs.contains(where: { $0.depends(on: flow.y) }) else { return nil }
        // y(0) = p is a value, and A in \dot{x} = Ax may be a matrix.
        var isNamed = false
        if case .apply(_, 0, [.variable(r)])? = chain.left?.expr { isNamed = true }
        guard chain.exprs.dropFirst(isNamed ? 1 : 0).allSatisfy({ !$0.hasUnknownFunction }), let right = characteristicForm(flow, r) else { return nil }
        if Solver.isMultiple(Chain(right, .equal, .zero), isNamed ? Chain(chain.exprs[1], .equal, .zero) : chain) { return .correct() }
        // y'' = 6x is only integrated twice.
        guard right.terms.count > 1, let own = algebra.form(isNamed ? chain.exprs[1] : chain.exprs[0] - chain.exprs[1]), own.isPolynomial, own.top.coefficients(in: algebra.atom(.variable(r))).count > 1 else { return nil }
        let rule = "For $\(flow.y)=\(Expr.power(.e, .multiply([.variable(r), .variable(flow.x)])).latex)$ every derivative brings a factor $\(r)$: $\(flow.y)^{\\prime\\prime}$ becomes $\(r)^{2}$, $\(flow.y)^{\\prime}$ becomes $\(r)$ and $\(flow.y)$ becomes $1$."
        return .wrong(Mistake(.differentialEquation, rule, weight: 4), correction: isNamed ? chain.left!.latex + "=" + right.neat.latex : right.neat.latex + "=0")
    }

    /// `r^{2}-3r+2 = 0`, where another equation in r stands
    func characteristicTruth(_ chain: Chain) -> Claim? {
        guard let flow = state.flow, chain.variables.count == 1, let r = chain.variables.first, Self.rootNames.contains(r) else { return nil }
        return characteristicForm(flow, r).map { .chain(Chain($0.neat, .equal, .zero)) }
    }

    // MARK: Roots

    /// The letter and the values of `r = 1, 2`, `r_{1} = 1, r_{2} = 2` or `r = \pm 2i`
    private func roots(_ claim: Claim, _ names: Set<String>) -> (name: String, values: [Expr])? {
        var name: String?, values: [Expr] = []
        let chains = claim.chains
        guard chains.count < 5 else { return nil }
        for chain in chains {
            guard chain.sides.count > 1, chain.modulus == nil, chain.relations.allSatisfy(\.claimsEquality), let own = chain.left?.expr.name, let value = chain.right?.expr, !value.usesCalculus, !value.hasUnknownFunction else { return nil }
            let base = own.range(of: "_{").map { String(own[..<$0.lowerBound]) } ?? own
            guard names.contains(base), name == nil || name == base, !value.depends(on: own) else { return nil }
            name = base
            values += value.branches
        }
        return name.map { ($0, values) }
    }

    /// `r = 1, 2` straight below `y''-3y'+2y = 0`: the equation in between was left out.
    mutating func rootsBelowFlow(_ claim: Claim) -> Chain? {
        guard let flow = state.flow, isBelowFlow, let (r, values) = roots(claim, Self.rootNames), claim.chains.allSatisfy({ $0.left?.expr.name.map(flow.equation.variables.contains) != true }), values.variables.isSubset(of: flow.parameters), let form = characteristicForm(flow, r) else { return nil }
        let isRoot = values.contains { Compare.complex(form.replacing(r, with: $0), .zero).isEqual }
        guard isRoot || flow.order > 1 && ["r", "\\lambda"].contains(r) else { return nil }
        let equation = Chain(form.neat, .equal, .zero)
        state.claim = Strand(written: .chain(equation), line: state.claim!.line)
        state.known = [equation]
        return equation
    }

    /// The numbers of the quadratic formula for an equation with complex roots, and `x = -1\pm 2i`
    func formula(_ equation: Chain, _ x: String) -> (a: Expr, b: Expr, c: Expr, d: Expr, front: Expr, root: Expr, solution: Chain)? {
        guard equation.isEquation, equation.exprs.count == 2, let f = algebra.form(equation.exprs[0] - equation.exprs[1]), f.isPolynomial, case let parts = f.top.coefficients(in: algebra.atom(.variable(x))), parts.count == 3, let c = parts[0].constant.map(Expr.number), let b = parts[1].constant.map(Expr.number), let a = parts[2].constant.map(Expr.number) else { return nil }
        let d = tidy(.multiply([b, b]) - .multiply([Expr(4), a, c]))
        guard number(d) < 0 else { return nil }
        let double = tidy(.multiply([.two, a])), front = tidy(.quotient(.negative(b), double)), root = tidy(.root(.negative(d), index: .two)), pair = Expr.product([.plusMinus, tidy(.quotient(root, double)), .i])
        return (a, b, c, d, front, root, Chain(.variable(x), .equal, front.isZero ? pair : .sum([front, pair])))
    }

    /// `r = \pm 2` or `r = -1\pm 4i` for `r^{2}+2r+5 = 0`, whose roots are complex
    mutating func complexRoots(_ claim: Claim) -> Finding? {
        guard let current = state.claim, current.fault == nil, let equation = current.written.chain, equation.isEquation, equation.variables.count == 1, let x = equation.variables.first, let (_, values) = roots(claim, [x]), values.variables.isEmpty,
              state.flow?.order == 2 && Self.rootNames.contains(x) || values.contains(where: \.isComplex),
              let (a, b, c, d, front, root, right) = formula(equation, x) else { return nil }
        let own = values.map { (expr: $0, number: $0.complex([:])) }
        func value(_ z: Complex) -> Double { (Complex(number(a)) * z * z + Complex(number(b)) * z + Complex(number(c))).size }
        guard let wrong = own.first(where: { value($0.number) > ($0.expr.hasDecimals ? 0.1 : 1e-6) }), wrong.number.isFinite else { return nil }
        let under = "The number under the root is $b^{2}-4ac=\(d.latex)$"
        let hint: String
        if b.isZero {
            hint = "$\(Expr.power(wrong.expr, .two).latex)$ is \(tidy(.power(wrong.expr, .two)).inline), but $\(x)^{2}$ has to be \(tidy(.quotient(.negative(c), a)).inline)." + (abs(wrong.number.im) < 1e-9 ? " The root of a negative number is imaginary, because $i^{2}=-1$." : "")
        } else if abs(wrong.number.im) < 1e-9 {
            hint = under + ". It is negative, so the solutions are complex: $\\sqrt{\(d.latex)}=\(Expr.product([root, .i]).neat.latex)$."
        } else if abs(wrong.number.re - number(front)) > 1e-6 {
            hint = "The part in front of $\\pm$ is $-\\frac{b}{2a}$, here with $a=\(a.latex)$ and $b=\(b.latex)$."
        } else {
            hint = under + ", and $\\sqrt{\(d.latex)}=\(Expr.product([root, .i]).neat.latex)$. Divide that by $2a=\(tidy(.multiply([.two, a])).latex)$."
        }
        state.claim = Strand(written: claim, truth: .chain(right), fault: line, line: line)
        return .wrong(Mistake(.quadraticFormula, hint, weight: 5), correction: right.latex)
    }

    /// The line with the slip, if a formula fits the equation in r or the roots that the student has, although those are wrong.
    func ownRoots(_ value: Expr, _ flow: Flow) -> Int? {
        guard flow.order == 2, let claim = state.claim, let fault = claim.fault else { return nil }
        let factors: [Expr]
        if let (_, values) = roots(claim.written, Self.rootNames) {
            guard values.count < 3, let first = values.first, let last = values.last else { return nil }
            factors = [.multiply([first, last]), .negative(first + last), .one].map(tidy)
        } else {
            guard let chain = claim.written.chain, chain.isEquation, chain.exprs.count == 2, chain.variables.count == 1, let r = chain.variables.first, Self.rootNames.contains(r), let f = algebra.form(chain.exprs[0] - chain.exprs[1]), f.isPolynomial else { return nil }
            factors = f.top.coefficients(in: algebra.atom(.variable(r))).compactMap(\.constant).map(Expr.number)
        }
        guard factors.count == 3, let own = left(LinearFlow(factors: factors, right: .zero), value, flow.x), isSame(own, .zero) == true else { return nil }
        return fault
    }
}
