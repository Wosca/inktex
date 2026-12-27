import Foundation

/// Rules for any function, as they stand on a formula sheet: `f'(x) = \lim_{h\to 0}\frac{f(x+h)-f(x)}{h}`, `\int uv'\,dx = uv-\int u'v\,dx`,
/// `\int_{a}^{b}f(x)\,dx = F(b)-F(a)`. They are tried with functions that stand for all others.
extension Judge {
    /// `nil` if the line is no such rule: `f'(x) = 2f(x)` is a fact about one function.
    func generalRule(_ left: Expr, _ right: Expr) -> Finding? {
        if let finding = partsInShort(left, right) { return finding }
        guard left.usesCalculus || right.usesCalculus || Self.functions(in: left).contains(where: { $0.primes > 0 }) else { return nil }
        let (a, b) = Self.opened(left, right), names = Set((Self.functions(in: a) + Self.functions(in: b)).map(\.name))
        // \delta(x-x') is no product.
        guard !names.isEmpty, !(a + b).variables.contains("\\delta"), names.count < 4, names.allSatisfy({ state.scope.functions[$0] == nil && state.scope.values[$0] == nil }), !(a + b).contains(where: { if case .derivative(_, _, let n) = $0 { return n > 1 } else { return false } }) else { return nil }
        var verdicts: [Identity.Verdict] = []
        for example in 0..<2 where budget.check() {
            let bodies = Dictionary(uniqueKeysWithValues: names.map { ($0, Self.example(for: $0, among: names, example)) })
            verdicts.append(identity.compare(Self.put(bodies, into: a), Self.put(bodies, into: b), explains: false))
        }
        guard verdicts.count == 2 else { return nil }
        /// Whether another right side would hold for both functions.
        func fits(_ c: Expr) -> Bool {
            (0..<2).allSatisfy { example in
                let bodies = Dictionary(uniqueKeysWithValues: names.map { ($0, Self.example(for: $0, among: names, example)) })
                return identity.compare(Self.put(bodies, into: a), Self.put(bodies, into: c), explains: false).isEqual
            }
        }
        if verdicts.allSatisfy(\.isEqual) { return .correct() }
        if verdicts.allSatisfy({ $0 == .missingConstant }) { return .incomplete(Mistake(.missingConstant, "Add the constant: $+\\,C$."), correction: Printer.join(right.latex, "+C")) }
        let isDifferent = verdicts.allSatisfy { if case .different = $0 { return true } else { return false } }
        guard isDifferent || verdicts.allSatisfy({ $0 == .unknown }), let (mistake, correction) = definition(a, b, isSure: isDifferent) ?? (isDifferent ? parts(a, b, left, right) ?? sign(a, b, fits) ?? factor(a, b) ?? area(a, b) ?? slope(a, b) ?? antiderivative(a, b) : nil) else { return nil }
        return mistake.isNotation ? .incomplete(mistake, correction: correction) : .wrong(mistake, correction: correction)
    }

    /// `= xf'(x)+f(x)+C` below `xf'(x)-\int f'(x)\,dx`: only the terms that change count.
    mutating func withUnknownFunction(_ old: Expr, _ new: Expr) -> Finding? {
        guard old.hasIntegral, old.hasUnknownFunction, new.hasUnknownFunction else { return nil }
        var (left, right) = (old.terms, new.terms)
        for term in old.terms {
            guard let i = left.firstIndex(of: term), let j = right.firstIndex(of: term) else { continue }
            left.remove(at: i)
            right.remove(at: j)
        }
        guard left.count == 1, !right.isEmpty, left[0].hasIntegral else { return nil }
        let (isNegative, integral) = left[0].unsigned, value = Expr.total(right), kept = old.terms.filter { $0 != left[0] }
        guard case .wrong(let mistake, let rule, _)? = generalRule(integral, isNegative ? value.negated : value) else { return nil }
        state.expression = Strand(written: new, line: line)
        func isConstant(_ e: Expr) -> Bool { e.name.map(Expr.isConstantOfIntegration) == true }
        let main = right.filter { !isConstant($0) }.map { $0.negated }
        if isNegative, !new.hasIntegral, !main.isEmpty, case let turned = main + right.filter(isConstant), case .correct? = generalRule(integral, Expr.total(turned).negated) {
            let whole = Expr.total(kept + turned)
            state.expression = Strand(written: new, truth: whole, fault: line, line: line)
            return .wrong(Mistake(.integral, "The minus in front of the integral also counts for its result: \(left[0].inline) is \(Expr.total(main).inline).", weight: 6), correction: whole.latex)
        }
        // The rule reads \int xf'(x)\,dx = ..., and the line starts with =.
        let start = integral.latex + "="
        return .wrong(mistake, correction: kept.isEmpty && !isNegative && rule?.hasPrefix(start) == true ? String(rule!.dropFirst(start.count)) : nil)
    }

    // MARK: Functions that stand for all others

    private struct Call {
        var name: String
        var primes: Int
        var argument: Expr
    }

    private static func functions(in e: Expr) -> [Call] {
        var result: [Call] = []
        e.visit { if case .apply(let name, let primes, let arguments) = $0, name.utf8.count == 1, arguments.count == 1 { result.append(.init(name: name, primes: primes, argument: arguments[0])) } }
        return result
    }

    /// `u(x)v'(x)` for `uv'`, if both letters have a prime somewhere.
    private static func opened(_ a: Expr, _ b: Expr) -> (Expr, Expr) {
        let primed = (functions(in: a) + functions(in: b)).filter { $0.primes > 0 && $0.argument.name != nil }
        var values = Dictionary(primed.map { ($0.name, Expr.apply($0.name, primes: 0, [$0.argument])) }) { first, _ in first }
        // The first letter in \int uv'\,dx = uv-\int uv'\,dx
        if case .integral(let body, let x, nil, nil) = a, b.hasIntegral, body.factors.count == 2, let other = body.factors.lazy.compactMap(\.name).first, other != x, values[other] == nil, !values.isEmpty { values[other] = .apply(other, primes: 0, [.variable(x)]) }
        return (a.replacing(values), b.replacing(values))
    }

    /// A polynomial in `t`. `F` is an antiderivative if there is an `f`.
    private static func example(for name: String, among names: Set<String>, _ index: Int) -> Expr {
        let small = name.lowercased(), isIntegral = name != small && names.contains(small), t = Expr.variable("t")
        let place = Int(small.utf8.first! % 5) + index * 2
        let numbers: [Int] = [2 + place, 3 - index * 7, 1 + place % 3, 5 - place]
        return isIntegral
            ? .add(numbers.enumerated().map { .multiply([.quotient(Expr($0.element), Expr($0.offset + 1)), .raise(t, Expr($0.offset + 1))]) })
            : .add(numbers.enumerated().map { $0.offset == 0 ? Expr($0.element) : .multiply([Expr($0.element), .raise(t, Expr($0.offset))]) })
    }

    private static func put(_ bodies: [String: Expr], into e: Expr) -> Expr {
        e.map { node in
            guard case .apply(let name, let primes, let arguments) = node, arguments.count == 1, let body = bodies[name] else { return node }
            return (0..<primes).reduce(body) { result, _ in result.differentiated(by: "t") }.replacing("t", with: arguments[0])
        }
    }

    // MARK: Why it is wrong

    /// `f'(x) = \lim_{h\to 0}\frac{f(x)-f(x+h)}{h}`
    private func definition(_ a: Expr, _ b: Expr, isSure: Bool) -> (Mistake, String?)? {
        guard case .apply(let name, 1, let arguments) = a, arguments.count == 1 else { return nil }
        let point = arguments[0], f = { (e: Expr) in Expr.apply(name, primes: 0, [e]) }
        guard let (body, h, to, _) = b.asLimit else {
            // f'(x) = \frac{f(x+h)-f(x)}{h}
            guard case .quotient(let top, let h) = b, top.terms.count == 2, h.name != nil, top == f(point + h) - f(point) else { return nil }
            return (Mistake(.limit, "This is the slope of a secant. The derivative is its limit: write $\\lim_{\(h.latex)\\to 0}$ in front.", weight: 5, isNotation: true), "\(a.latex)=\\lim_{\(h.latex)\\to 0}\(b.latex)")
        }
        guard Self.functions(in: body).contains(where: { $0.name == name && $0.primes == 0 && $0.argument.depends(on: h) }) else { return nil }
        let step = Expr.variable(h), isStep = to.isZero, new = isStep ? f(point + step) : f(step), right = Expr.quotient(new - f(point), isStep ? step : step - to)
        guard isStep || to == point else { return nil }
        let general = "The derivative is the limit of the slope \(right.inline)."
        var hint = general
        if case .quotient(let top, let bottom) = body {
            if algebra.form(top + (new - f(point)))?.isZero == true { hint = "The numerator is the wrong way round: the new value \(new.inline) comes first, then minus \(f(point).inline)." }
            else if algebra.form(top - (new + f(point)))?.isZero == true { hint = "The slope needs the difference of the two values: \((new - f(point)).inline), with a minus." }
            else if top == new { hint = "The slope needs the difference of two values: \(f(point).inline) has to be subtracted above." }
            else if algebra.form(top - (new - f(point)))?.isZero == true { hint = "The denominator is the distance between the two places: \((isStep ? step : step - to).inline), not \(bottom.inline)." }
        }
        guard isSure || hint != general else { return nil }
        return (Mistake(.derivative, hint, weight: 6), "\(a.latex)=\\lim_{\(h)\\to \(to.latex)}\(right.latex)")
    }

    /// `\int uv'\,dx = uv+\int u'v\,dx`
    private func parts(_ a: Expr, _ b: Expr, _ left: Expr, _ right: Expr) -> (Mistake, String?)? {
        guard case .integral(let body, let x, nil, nil) = a, body.factors.count == 2, body.factors.allSatisfy({ if case .apply(_, 0...1, [.variable(x)]) = $0 { return true } else { return false } }) else { return nil }
        let calls = Self.functions(in: body), product = Expr.multiply(calls.map { .apply($0.name, primes: 0, [.variable(x)]) })
        guard calls.count == 2 else { return nil }
        // \int f(x)g(x)\,dx = \int f(x)\,dx\cdot\int g(x)\,dx
        if case .product(let all) = b, all.filter({ if case .integral(_, x, nil, nil) = $0 { return true } else { return false } }).count == 2 {
            return (Mistake(.integral, "The integral of a product is not the product of the integrals.", weight: 6), nil)
        }
        guard Set(calls.map(\.primes)) == [0, 1], b.hasIntegral, b.terms.contains(where: { algebra.form($0) == algebra.form(product) }), let u = calls.first(where: { $0.primes == 0 }), let v = calls.first(where: { $0.primes == 1 }) else { return nil }
        let isShort = left.variables.contains(u.name)
        func written(_ name: String, _ primes: Int) -> String { isShort ? name + (primes > 0 ? "^{\\prime}" : "") : Expr.apply(name, primes: primes, [.variable(x)]).latex }
        let rest = written(u.name, 1) + written(v.name, 0), right = "\(written(u.name, 0))\(written(v.name, 0))-\\int \(rest)\\,d\(x)"
        let isSign = b.terms.filter(\.hasIntegral).allSatisfy { !$0.unsigned.isNegative } && Self.functions(in: b).contains { $0.name == u.name && $0.primes == 1 }
        return (Mistake(.byParts, isSign ? "Integration by parts has a minus in front of the new integral." : "Integration by parts: the new integral has the derivative of the other factor, $\(rest)$.", weight: 6), "\(left.latex)=\(right)")
    }

    /// `\int xf'(x)\,dx = xf(x)+\int f(x)\,dx`
    private func sign(_ a: Expr, _ b: Expr, _ fits: (Expr) -> Bool) -> (Mistake, String?)? {
        guard case .integral = a, b.terms.count == 2, let i = b.terms.firstIndex(where: \.hasIntegral), !b.terms[1 - i].hasIntegral else { return nil }
        var terms = b.terms
        terms[i] = terms[i].negated
        guard fits(.total(terms)) else { return nil }
        let hint = terms[i].unsigned.isNegative ? "Integration by parts has a minus in front of the new integral." : "The minus from integration by parts and the one in the new integral make a plus here."
        return (Mistake(.byParts, hint, weight: 6), "\(a.latex)=\(Expr.total(terms).latex)")
    }

    /// `\int f(x)f'(x)\,dx = f(x)^{2}+C`
    private func factor(_ a: Expr, _ b: Expr) -> (Mistake, String?)? {
        guard case .integral(let body, let x, nil, nil) = a, !b.hasIntegral, case let main = b.terms.filter({ $0.depends(on: x) }), !main.isEmpty else { return nil }
        let whole = Expr.total(main), slope = whole.differentiated(by: x)
        guard !slope.isUndefined, let f = algebra.form(.quotient(slope, body)), !f.isZero, f.constant?.isOne != true, case let ratio = algebra.expr(f), !ratio.depends(on: x), !ratio.hasUnknownFunction else { return nil }
        let right = tidy(.quotient(whole, ratio)) + .total(b.terms.filter { !$0.depends(on: x) })
        return (Mistake(.integral, "Differentiate to check: the derivative of \(whole.inline) is \(tidy(slope).inline). A constant factor is missing or too much.", weight: 6), "\(a.latex)=\(right.latex)")
    }

    /// `\int u\,dv = uv+\int v\,du`
    private func partsInShort(_ left: Expr, _ right: Expr) -> Finding? {
        guard case .integral(.variable(let u), let v, nil, nil) = left, u != v, right.terms.count == 2, let product = right.terms.first(where: { !$0.hasIntegral }), let rest = right.terms.first(where: \.hasIntegral) else { return nil }
        let (isNegative, integral) = rest.unsigned
        guard case .integral(.variable(let a), let b, nil, nil) = integral, Set([a, b]) == [u, v], algebra.form(product) == algebra.form(.variable(u) * .variable(v)) else { return nil }
        let rule = "\\int \(u)\\,d\(v)=\(u)\(v)-\\int \(v)\\,d\(u)"
        if a == u { return .wrong(Mistake(.byParts, "Integration by parts: the two letters change places in the new integral, $\\int \(v)\\,d\(u)$.", weight: 6), correction: rule) }
        return isNegative ? .correct() : .wrong(Mistake(.byParts, "Integration by parts has a minus in front of the new integral.", weight: 6), correction: rule)
    }

    /// `\frac{d}{dx}\int_{a}^{x}f(t)\,dt = f(x)-f(a)`
    private func slope(_ a: Expr, _ b: Expr) -> (Mistake, String?)? {
        guard case .derivative(let integral, let x, 1) = a, case .integral(let body, let t, let from?, let to?) = integral, !b.usesCalculus, Self.functions(in: b).contains(where: { $0.name == Self.functions(in: body).first?.name }) else { return nil }
        let right = integral.differentiated(by: x).neat
        guard !right.isUndefined else { return nil }
        let isWithStart = !from.depends(on: x) && algebra.form(b - right + body.replacing(t, with: from))?.isZero == true
        let hint = isWithStart ? "The lower bound \(from.inline) is a constant, so nothing comes from it."
            : !to.depends(on: x) ? "\(from.inline) is the lower bound here, so the derivative gets a minus sign."
            : from.depends(on: x) ? "Both bounds go into the function, each one times its own derivative: the upper one minus the lower one."
            : "Differentiating undoes the integral: put the bound \(to.inline) into the function\(to.name == x ? "" : " and multiply by its derivative")."
        return (Mistake(.derivative, hint, weight: 6), "\(a.latex)=\(right.latex)")
    }

    /// `\int f'(x)\,dx = f'(x)+C`
    private func antiderivative(_ a: Expr, _ b: Expr) -> (Mistake, String?)? {
        guard case .integral(let body, let x, nil, nil) = a, case .apply(let name, let primes, [.variable(x)]) = body, !b.hasIntegral, let written = Self.functions(in: b).first, Self.functions(in: b).count == 1, written.argument.name == x else { return nil }
        let right = Expr.apply(primes > 0 ? name : name.uppercased(), primes: max(0, primes - 1), [.variable(x)])
        guard b.terms.contains(where: { if case .apply = $0 { return $0 != right } else { return false } }), written.name.lowercased() == name.lowercased() else { return nil }
        let hint = written.primes > primes ? "This differentiates \(body.inline). The integral goes the other way: its derivative has to be \(body.inline)." : "The integral undoes a derivative: \(right.inline) is the function with the derivative \(body.inline)."
        return (Mistake(.integral, hint, weight: 6), "\(a.latex)=\(right.latex)+C")
    }

    /// `\int_{a}^{b}f(x)\,dx = F(a)-F(b)`
    private func area(_ a: Expr, _ b: Expr) -> (Mistake, String?)? {
        guard case .integral(let body, _, let from?, let to?) = a, case .apply(let name, let primes, _) = body, b.terms.count == 2 else { return nil }
        let above = primes > 0 ? name : name.uppercased()
        func value(_ e: Expr) -> Expr { .apply(above, primes: max(0, primes - 1), [e]) }
        guard Self.functions(in: b).allSatisfy({ $0.name == above }) else { return nil }
        let right = value(to) - value(from)
        let isTurned = algebra.form(b + right)?.isZero == true
        return (Mistake(.boundsSwapped, isTurned ? "The upper bound comes first: \(right.inline)." : "The area is the value at the upper bound minus the value at the lower one: \(right.inline).", weight: 6), "\(a.latex)=\(right.latex)")
    }
}
