import Foundation

/// The sum and the product of the solutions of `ax^{2}+bx+c = 0`, and what is worked out with them: `x_{1}^{2}+x_{2}^{2}`, `\frac{1}{\alpha}+\frac{1}{\beta}`, or a new equation with the solutions `\alpha^{2}` and `\beta^{2}`.
extension Judge {
    /// The usual names of the coefficients, the highest power first
    private static let letters = ["a", "b", "c", "d"]

    /// An equation of degree 2 or 3 on the page with names for all its solutions.
    private struct Solutions {
        var names: [String]
        /// Its coefficients, the highest power first
        var c: [Expr]
        var fault: Int?
        /// Each way to give the solutions their names, together with `a`, `b`, `c` for the coefficients
        var orders: [[String: Complex]] = []

        /// `x_{1}+x_{2}`, `x_{1}x_{2}` for a quadratic equation, and the products of two between them for a cubic one
        var plain: [Expr] {
            let all = names.map(Expr.variable)
            return [.sum(all)] + (all.count == 3 ? [.sum([.product([all[0], all[1]]), .product([all[0], all[2]]), .product([all[1], all[2]])])] : []) + [.product(all)]
        }

        /// What `plain[i]` is: `-\frac{b}{a}`, `\frac{c}{a}`
        func value(_ i: Int) -> Expr { i % 2 == 0 ? .negative(.quotient(c[i + 1], c[0])) : .quotient(c[i + 1], c[0]) }
        func rule(_ i: Int) -> String { (i % 2 == 0 ? "-" : "") + "\\frac{\(letters[i + 1])}{a}" }
        func said(_ i: Int) -> String { i == 0 ? "The sum of the solutions is $\(rule(i))$" : i == names.count - 1 ? "The product of the solutions is $\(rule(i))$" : "The products of two solutions each add up to $\(rule(i))$" }
    }

    /// The letters that look like names of solutions: `x_{1}` and `x_{2}`, or `\alpha` and `\beta`
    private func numbered(_ names: Set<String>) -> Set<String> {
        let all = names.filter { name in ["_{1}", "_{2}", "_{3}"].contains { name.hasSuffix($0) } }
        return all.isEmpty ? names.intersection(["\\alpha", "\\beta", "\\gamma"]) : all
    }

    /// `x_{1}x_{2} = 12` belongs to `x^{2}+px+12 = 0`.
    func isAboutSolutions(_ new: Claim) -> Bool { solutions(numbered(new.variables)) != nil }

    /// The last equation on the page whose solutions could have these names.
    private func solutions(_ names: Set<String>) -> Solutions? {
        guard names.count == 2 || names.count == 3 else { return nil }
        let own = names.sorted(), greek = Array(["\\alpha", "\\beta", "\\gamma"].prefix(names.count))
        let x = own.enumerated().allSatisfy { $1.hasSuffix("_{\($0 + 1)}") } ? String(own[0].dropLast(4)) : nil
        guard x != nil && own.allSatisfy({ $0.dropLast(4) == x! }) || own == greek else { return nil }
        let lines = [state.claim].compactMap { $0 } + state.trail.claims.reversed() + state.known.reversed().map { Strand(written: .chain($0), line: line) }
        for strand in lines {
            guard let chain = strand.written.chain, chain.isEquation, chain.solvedName == nil, !chain.exprs.contains(where: \.hasPlusMinus), let y = x ?? unknown(chain.variables), chain.variables.contains(y), !names.contains(y), let f = algebra.form(chain.exprs[0] - chain.exprs[1]) else { continue }
            let c = f.top.coefficients(in: algebra.atom(.variable(y))).map(algebra.expr)
            guard c.count == names.count + 1, !c.contains(where: { $0.depends(on: y) }) else { continue }
            var result = Solutions(names: own, c: c.reversed(), fault: strand.fault)
            result.orders = orders(own, c.map(number))
            return result
        }
        return nil
    }

    /// - Parameter c: The coefficients, the constant first
    private func orders(_ names: [String], _ c: [Double]) -> [[String: Complex]] {
        guard c.allSatisfy(\.isFinite), case let roots = Roots.all(c), roots.count == names.count else { return [] }
        let known = Dictionary(uniqueKeysWithValues: zip(Self.letters, c.reversed().map { Complex($0) }))
        return permutations(Array(names.indices)).map { order in known.merging(zip(names, order.map { roots[$0] })) { $1 } }
    }

    /// The solutions of an equation with the sum and the product that the student has, if one of them is wrong.
    private func misjudged(_ s: Solutions) -> (orders: [[String: Complex]], fault: Int)? {
        guard s.names.count == 2, let sum = state.trail.helpers["+"], let product = state.trail.helpers["\\cdot"], let fault = [sum.fault, product.fault].compactMap({ $0 }).min() else { return nil }
        return (orders(s.names, [number(product.written), -number(sum.written), 1]), fault)
    }

    /// The values of an expression, one for each way to name the solutions. They are the same for `\alpha^{2}+\beta^{2}` and differ for `\alpha-\beta`.
    private func values(_ e: Expr, _ orders: [[String: Complex]]) -> [Complex]? {
        let all = orders.map { e.complex($0) }
        return all.isEmpty || !all.allSatisfy(\.isFinite) ? nil : all
    }

    private func isShared(_ all: [Complex]) -> Bool { all.allSatisfy { Self.isClose($0, all[0]) } }
    private static func isClose(_ a: Complex, _ b: Complex) -> Bool { (a - b).size <= 1e-6 * max(1, a.size, b.size) }

    /// `x_{1}+x_{2} = -\frac{b}{a}`, `-\frac{b}{a} = \frac{6}{2}`, `(\alpha+\beta)^{2}-2\alpha\beta = 25-4`: one link of a line about the solutions.
    /// - Parameter left: What the line starts with
    mutating func sumsLink(_ a: Expr, _ b: Expr, _ left: Expr?) -> Finding? {
        let names = numbered([a, b, left ?? a].variables)
        guard ![a, b].contains(where: { $0.usesCalculus || $0.hasMatrix || $0.hasOpenPart }), !(a.variables.isEmpty && b.variables.isEmpty), let s = solutions(names) else { return nil }
        if s.orders.isEmpty { return b.variables.isDisjoint(with: names) ? plainSum(a, b, s, nil) : nil }
        // 9 = \alpha^{2}+1+\beta^{2}
        if a.variables.isEmpty { return sumsLink(b, a, left) }
        guard let first = values(a, s.orders), let second = values(b, s.orders) else { return nil }
        let own = misjudged(s)
        func note(_ value: Complex, _ fault: Int?) { if !a.variables.isDisjoint(with: names), abs(value.im) < 1e-9 { state.trail.sums.append(.init(value: value.re, isPlain: s.plain.contains { Compare.values(a, $0) == .equal }, isProduct: a.terms.count == 1, fault: fault)) } }
        guard isShared(first) else {
            // \alpha-\beta = \pm 3
            let signs = b.hasPlusMinus ? [1.0, -1] : [1]
            return b.variables.isEmpty && signs.allSatisfy { sign in first.contains { Self.isClose($0, b.complex([:], sign: sign)) } } ? .correct(follows: s.fault) : nil
        }
        guard isShared(second), !b.hasPlusMinus else { return nil }
        if b.variables.isDisjoint(with: names), let result = plainSum(a, b, s, first[0]) { return result }
        if Self.isClose(first[0], second[0]) || b.hasDecimals && (first[0] - second[0]).size < 0.004 * first[0].size {
            note(second[0], s.fault)
            return .correct(follows: s.fault)
        }
        if let own, let p = values(a, own.orders), let q = values(b, own.orders), isShared(p), isShared(q), Self.isClose(p[0], q[0]) {
            note(q[0], own.fault)
            return .correct(follows: own.fault)
        }
        guard own == nil, b.variables.isEmpty, isOff(b, first[0].re), !s.plain.contains(where: { Compare.values(a, $0) == .equal }), let mistake = misplaced(a, names) else { return nil }
        note(second[0], line)
        let value = first[0].re, whole = value.rounded()
        return .wrong(mistake, correction: abs(value - whole) < 1e-7 && abs(whole) < 1e9 ? "\(a.latex)=\(Int(whole))" : nil)
    }

    /// `\frac{c}{a}` or `-\frac{b}{a}`
    private static func isRatio(_ e: Expr) -> Bool {
        guard case .quotient(let top, let bottom) = e.unsigned.1 else { return false }
        return bottom.name == letters[0] && letters.dropFirst().contains(top.unsigned.1.name ?? "")
    }

    /// The sum and the product themselves. `nil` leaves the link to others.
    /// - Parameter value: What `a` really is, if that is a number
    private mutating func plainSum(_ a: Expr, _ b: Expr, _ s: Solutions, _ value: Complex?) -> Finding? {
        let plain = s.plain
        guard let i = plain.indices.first(where: { Compare.values(a, plain[$0]) == .equal }) else {
            // -\frac{b}{a} = -\frac{6}{2}
            guard let value, !a.variables.isEmpty, a.variables.isSubset(of: Self.letters), s.c.variables.isEmpty, b.variables.isEmpty, a != b, case let written = b.complex([:]), !Self.isClose(value, written), Self.isClose(value, -written) || !b.hasDecimals && Self.isRatio(a) else { return nil }
            let put = zip(Self.letters, s.c).filter { a.depends(on: $0.0) }.map { "$\($0.0)=\(tidy($0.1).latex)$" }
            return .wrong(Mistake(Self.isClose(value, -written) ? .wrongSign : .substitution, "Here \(put.joined(separator: " and ")). Put them into \(a.inline) with their signs.", weight: 6), correction: "\(a.latex)=\(tidy(a.replacing(Dictionary(uniqueKeysWithValues: zip(Self.letters, s.c)))).latex)")
        }
        let isOpen = !b.variables.isEmpty && b.variables.isSubset(of: Self.letters) && s.c.variables.isEmpty, key = i == 0 ? "+" : i == plain.count - 1 ? "\\cdot" : nil
        func own(_ e: Expr) -> Expr { isOpen ? e : tidy(e) }
        let right = isOpen ? Expr.quotient(.variable(Self.letters[i + 1]), .variable("a")) : tidy(.quotient(s.c[i + 1], s.c[0])), signed = i % 2 == 0 ? right.negated : right
        func remember(_ fault: Int?) { if let key, !isOpen, value != nil { state.trail.helpers[key] = Strand(written: b, fault: fault, line: line) } }
        if Compare.values(own(signed), b).isEqual {
            remember(nil)
            // With a parameter, the line is still needed to find it.
            guard value != nil else { return nil }
            if !isOpen, let value { state.trail.sums.append(.init(value: value.re, isPlain: true, isProduct: i == plain.count - 1, fault: s.fault)) }
            return .correct(follows: s.fault)
        }
        let others = plain.indices.filter { $0 != i }.map { j in isOpen ? Expr.quotient(.variable(Self.letters[j + 1]), .variable("a")) : tidy(.quotient(s.c[j + 1], s.c[0])) }
        let coefficient = isOpen ? Expr.variable(Self.letters[i + 1]) : s.c[i + 1], isDivided = !s.c[0].isOne && [coefficient, coefficient.negated].contains { Compare.values($0, b).isEqual }
        // With the other one or with both solutions on the page, any other number is wrong as well.
        let isSettled = value != nil && b.variables.isEmpty && !b.hasDecimals && s.names[0].hasSuffix("_{1}") && (key.map { state.trail.helpers[$0 == "+" ? "\\cdot" : "+"].map { $0.fault == nil } ?? false } ?? false || s.names.allSatisfy { state.trail.values[$0] != nil })
        guard isSettled || isDivided || ([signed.negated] + others + others.map(\.negated) + (signed.isZero ? [] : [.quotient(1, signed)])).contains(where: { Compare.values($0, b).isEqual }) else { return nil }
        remember(line)
        // Later lines go on with it.
        if value == nil { state.known.append(Chain(a, .equal, b)) }
        let hint = isDivided ? s.said(i) + ". Divide by $a\(isOpen ? "" : "=" + s.c[0].latex)$ as well." : s.said(i) + "." + (Compare.values(signed.negated, b).isEqual ? " Check the sign." : "")
        return .wrong(Mistake(isDivided ? .quadraticFormula : .wrongSign, hint, weight: 6), correction: "\(a.latex)=\(isOpen ? s.rule(i) : tidy(s.value(i)).latex)")
    }

    /// What to say about a wrong value, once the sum and the product stand on the page.
    private func misplaced(_ e: Expr, _ names: Set<String>) -> Mistake? {
        guard !e.variables.isDisjoint(with: names), let sum = state.trail.helpers["+"], let product = state.trail.helpers["\\cdot"], case let own = names.sorted().map(Expr.variable), own.count == 2 else { return nil }
        let (u, v) = (Expr.sum(own), Expr.product(own)), facts = "$\(u.latex)=\(sum.written.latex)$ and $\(v.latex)=\(product.written.latex)$"
        if e.contains(where: { $0 != e && Compare.values($0, u) == .equal }) { return Mistake(.notEqual, "Put \(facts) into \(e.inline) again.", weight: 6) }
        return Mistake(.notEqual, "This does not fit \(facts). First write \(e.inline) with \(u.inline) and \(v.inline).", weight: 6)
    }

    /// `x^{2}-21x+4 = 0` for the solutions `\alpha^{2}` and `\beta^{2}`, once `\alpha^{2}+\beta^{2} = 21` and `\alpha^{2}\beta^{2} = 4` are known, or for solutions that were given. It is no step from the equation above.
    mutating func newEquation(_ new: Claim) -> Finding? {
        guard var chain = new.chain, chain.isEquation else { return nil }
        if chain.exprs[0].isZero { chain = Chain(chain.exprs[1], .equal, .zero) }
        guard chain.exprs[1].isZero, chain.exprs[0].terms.count > 1 else { return nil }
        let given = state.trail.sums.isEmpty ? givenSums() : []
        guard !state.trail.sums.isEmpty || !given.isEmpty else { return nil }
        // x^{2}-(\alpha^{2}+\beta^{2})x+\alpha^{2}\beta^{2} = 0
        if given.isEmpty, new.variables.count == 3 || new.variables.count == 4, let x = new.variables.subtracting(numbered(new.variables)).first, solutions(new.variables.subtracting([x])) != nil { return .silent }
        guard let x = single(new), let c = solver.polynomial(chain, x), c.count == 3 else { return nil }
        // The same equation with a slip, or a step to its solutions
        if let above = state.trail.claims.first?.written, let y = single(above), let old = above.chain.flatMap({ solver.polynomial($0, y) }), old.count == 3, old.indices.allSatisfy({ abs(abs(old[$0] * c[2]) - abs(c[$0] * old[2])) < 1e-9 * max(1, abs(old[$0] * c[2])) }) { return nil }
        let (sum, product) = (-c[1] / c[2], c[0] / c[2]), all = given + state.trail.sums, fault = all.compactMap(\.fault).min()
        func isPair(_ s: Double, _ p: Double) -> Bool {
            // 5 for \alpha+\beta is no product.
            let found = [(s, false), (p, true)].map { value, isProduct in all.filter { abs($0.value - value) <= 1e-7 * max(1, abs(value)) && !($0.isPlain && $0.isProduct != isProduct) } }
            return !found.contains(where: \.isEmpty) && (!given.isEmpty || found.contains { !$0.contains(where: \.isPlain) })
        }
        defer { begin(new) }
        if isPair(sum, product) { return .correct(follows: fault) }
        // On its own, x_{1} = 2, x_{2} = 5 may be the answer to one problem, and the next one starts here.
        guard sum != 0, isPair(-sum, product), given.isEmpty || given.contains(where: { sum in state.expression.map { abs(number($0.written) - sum.value) < 1e-9 } ?? false }) else {
            // \alpha^{2}+\beta^{2} = 21 and \alpha^{2}\beta^{2} = 4 stand on the page, and only one of them is used.
            if given.isEmpty, let u = all.last(where: { !$0.isPlain && !$0.isProduct }), let v = all.last(where: { !$0.isPlain && $0.isProduct }), case let fits = [abs(sum - u.value) < 1e-7 * max(1, abs(sum)), abs(product - v.value) < 1e-7 * max(1, abs(product))], fits.contains(true) {
                let right = "\(x)^{2}\(u.value > 0 ? "-" : "+")\(Solver.written(abs(u.value)).latex)\(x)\(v.value < 0 ? "-" : "+")\(Solver.written(abs(v.value)).latex)=0"
                return .wrong(Mistake(.notEqual, fits[0] ? "The number at the end is the product of the new solutions, $\(Solver.written(v.value).latex)$." : "The number in front of $\(x)$ is minus the sum of the new solutions, $\(Solver.written(u.value).latex)$.", weight: 6), correction: right, follows: fault)
            }
            return .silent
        }
        let right = chain.exprs[0].terms.map { term in algebra.form(term)?.top.coefficients(in: algebra.atom(.variable(x))).count == 2 ? term.negated : term }
        return .wrong(Mistake(.wrongSign, "The number in front of \(Expr.variable(x).inline) is minus the sum of the solutions. Check its sign.", weight: 6), correction: Chain(.sum(right), .equal, .zero).latex, follows: fault)
    }

    /// `p = -7` for `x^{2}+px+12 = 0` with the solutions 3 and 4
    func parameter(_ new: Claim) -> Finding? {
        guard let chain = new.chain, chain.isEquation, let name = chain.solvedName, state.given[name] == nil, !state.known.contains(where: { $0.solvedName == name }), case let names = numbered(Set(state.trail.values.keys)), !names.contains(name), let s = solutions(names), names.count == 2, s.c[0].variables.isEmpty,
              let i = [1, 2].first(where: { s.c[$0] == .variable(name) }), chain.exprs[1].variables.isSubset(of: names) else { return nil }
        let (u, v) = (number(state.trail.values[s.names[0]]!), number(state.trail.values[s.names[1]]!)), right = (i == 1 ? -(u + v) : u * v) * number(s.c[0]), value = number(chain.exprs[1].replacing(state.trail.values))
        guard right.isFinite, value.isFinite else { return nil }
        if abs(value - right) <= 1e-7 * max(1, abs(right)) { return .correct() }
        guard abs(value + right) <= 1e-7 * max(1, abs(right)) else {
            // p = -(2+3) for 2 and -3
            guard chain.exprs[1].steps > 0, !chain.exprs[1].hasDecimals else { return nil }
            let put = s.names.map { "$\(Expr.variable($0).latex)=\(state.trail.values[$0]!.latex)$" }
            return .wrong(Mistake(.notEqual, s.said(i - 1) + ". Put \(put[0]) and \(put[1]) in with their signs.", weight: 6), correction: "\(chain.exprs[0].latex)=\(Solver.written(right).latex)")
        }
        let hint = i == 1 && s.c[0].isOne ? "Here \(Expr.variable(name).inline) is minus the sum of the solutions." : s.said(i - 1) + ". Check the sign of \(Expr.variable(name).inline)."
        return .wrong(Mistake(.wrongSign, hint, weight: 6), correction: "\(chain.exprs[0].latex)=\(Solver.written(right).latex)")
    }

    /// The sum and the product of `x_{1} = 2` and `x_{2} = 5`, if the page starts with them.
    private func givenSums() -> [Trail.Sum] {
        let names = numbered(state.given.keys.reduce(into: []) { $0.insert($1) }).sorted()
        guard names.count == 2, state.given.count == 2, state.known.allSatisfy({ $0.variables.isSubset(of: names) }), case let values = names.map({ number(state.given[$0]!) }), values.allSatisfy(\.isFinite) else { return [] }
        return [Trail.Sum(value: values[0] + values[1], isPlain: true), Trail.Sum(value: values[0] * values[1], isPlain: true, isProduct: true)]
    }
}
