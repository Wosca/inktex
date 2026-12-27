import Foundation

/// Numbers that come from a function on the page: the test for a saddle point, and the next step of Newton's method.
extension Judge {
    /// `D = f_{xx}f_{yy}-f_{xy}^{2} = 2\cdot (-2)-0^{2}`, `D(1,1) = 6\cdot 6-9`
    func secondPartials(_ chain: Chain, _ before: Derivation) -> [KnownValue] { mixedTest(chain, before).map { [$0] } ?? [] }

    /// `D = 36xy-9` with the letters in it
    func secondPartialsFormula(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard let written = chain.exprs.last, !written.variables.isEmpty, !written.usesCalculus, !written.hasUnknownFunction, !written.variables.contains(where: { $0.contains("_") }), let known = mixedTest(chain, before), written.variables.isSubset(of: known.right.variables) else { return nil }
        if Compare.values(known.right, written).isEqual { return .correct() }
        guard let slip = known.slips.first(where: { Compare.values($0.value, written).isEqual }) else { return .silent }
        return .wrong(slip.mistake, correction: chain.left!.latex + "=" + tidy(known.right).latex)
    }

    /// `H = \begin{pmatrix}2&3\\3&0\end{pmatrix}` for `f(x,y) = x^{2}+3xy`
    func hessian(_ chain: Chain, _ before: Derivation) -> Finding? {
        let several = before.scope.functions.filter { $0.value.parameters.count == 2 && !$0.value.body.usesCalculus && !$0.value.body.hasMatrix }
        guard several.count == 1, let (f, function) = several.first, chain.exprs.count == 2, case .matrix(let rows) = chain.exprs[1], rows.count == 2, rows.allSatisfy({ $0.count == 2 }), case let names = function.parameters, let left = chain.left?.expr else { return nil }
        let isNamed = ["H", "H_{\(f)}"].contains { left.name == $0 || left == .apply($0, primes: 0, names.map(Expr.variable)) }
        guard isNamed else { return nil }
        let right = names.map { x in names.map { y in tidy(function.body.differentiated(by: x).differentiated(by: y)) } }
        for i in 0..<2 {
            for j in 0..<2 where !Compare.values(rows[i][j], right[i][j]).isEqual {
                // The values at a point may stand there.
                if !right[i][j].variables.isEmpty, rows[i][j].variables.isEmpty { return nil }
                let steps = i == j ? "$\(names[i])$ twice" : "$\(names[i])$ and then by $\(names[j])$"
                return .wrong(Mistake(.derivative, "Check row \(i + 1), column \(j + 1). It holds $\(f)_{\(names[i])\(names[j])}$: differentiate $\(f)$ by \(steps).", weight: 7), correction: "\(left.latex)=\(Expr.matrix(right).latex)")
            }
        }
        return .correct()
    }

    private func mixedTest(_ chain: Chain, _ before: Derivation) -> KnownValue? {
        guard let f = before.scope.functions.first(where: { !["D", "\\Delta", "H", "d"].contains($0.key) && $0.value.parameters.count == 2 && !$0.value.body.usesCalculus }), case let names = f.value.parameters, let left = chain.left?.expr else { return nil }
        var name = left.name ?? "", place: [String: Expr] = [:]
        if case .apply(let d, 0, let point) = left, point.count == 2 { (name, place) = (d, Dictionary(uniqueKeysWithValues: zip(names, point))) }
        // D(1,1) may be read as a letter in front of a column.
        if case .product(let all) = left, all.count == 2, let d = all[0].name, case .matrix(let rows) = all[1], rows.count == 2 { (name, place) = (d, Dictionary(uniqueKeysWithValues: zip(names, rows.map { $0[0] }))) }
        func symbol(_ i: Int, _ j: Int) -> Expr { .variable("\(f.key)_{\(names[i])\(names[j])}") }
        let formula = symbol(0, 0) * symbol(1, 1) - .power(symbol(0, 1), .two), isWritten = chain.exprs.prefix(2).contains { $0.depends(on: symbol(0, 1).name!) && Compare.values($0, formula).isEqual }
        guard isWritten || ["D", "\\Delta", "H", "d"].contains(name) && (before.scope.functions[name] == nil || !place.isEmpty) else { return nil }
        if isWritten, name.isEmpty { name = left.depends(on: symbol(0, 1).name!) ? "" : left.latex }
        func partial(_ x: String, _ y: String) -> Expr { tidy(f.value.body.differentiated(by: x).differentiated(by: y).replacing(place)) }
        let (a, b, c) = (partial(names[0], names[0]), partial(names[1], names[1]), partial(names[0], names[1]))
        guard ![a, b, c].contains(where: { $0.isUndefined || $0.size(limit: 40) == 40 }) else { return nil }
        let square = Expr.power(c, .two), rule = "$\(name.isEmpty ? "" : name + "=")\(f.key)_{\(names[0])\(names[0])}\(f.key)_{\(names[1])\(names[1])}-\(f.key)_{\(names[0])\(names[1])}^{2}$"
        var slips: [KnownValue.Slip] = []
        if (a * b).variables.isEmpty, let e = [a, b].first(where: { $0.number() < 0 }), a.number() * b.number() < 0 { slips.append(.init(.negative(a * b) - square, .wrongSign, "One of the second derivatives is $\(e.latex)$: do not lose its minus sign.")) }
        slips += [
            .init(a * b + square, .wrongSign, "The square of the mixed derivative is subtracted: \(rule)."), .init(a * b - c, .missingTerm, "The mixed derivative is squared: \(rule)."), .init(a * b + c, .missingTerm, "The mixed derivative is squared: \(rule)."),
            .init(square - a * b, .wrongSign, "The order is the other way round: \(rule)."), .init(a + b - square, .arithmetic, "The first two are multiplied: \(rule)."), .init(a * b, .missingTerm, "The square of the mixed derivative is missing: \(rule).")
        ]
        return KnownValue(right: a * b - square, way: a * b - square, slips: slips)
    }

    /// `x_{1} = 1-\frac{-1}{2}` for `f(x) = x^{2}-2` and `x_{0} = 1`
    func newton(_ chain: Chain, _ first: Expr, _ before: Derivation) -> [KnownValue] {
        guard let name = chain.left?.expr.name, let (base, index) = Scope.term(name), let k = Int(index), k > 0, case let last = "\(base)_{\(k - 1)}", let x = before.scope.values[last] ?? before.trail.values[last] ?? before.slopes.values[last], x.fractionValue != nil,
              before.scope.functions.count == 1, let f = before.scope.functions.first, f.value.parameters == [String(base)] || f.value.parameters == ["x"] && base == "x",
              first.terms.count == 2, first.terms[0] == x, case .quotient = first.terms[1].unsigned.1 else { return [] }
        let letter = f.value.parameter, value = tidy(f.value.body.replacing(letter, with: x)), slope = tidy(f.value.body.differentiated(by: letter).replacing(letter, with: x))
        guard value.variables.isEmpty, slope.variables.isEmpty, value.number().isFinite, slope.number().isFinite, abs(slope.number()) > 1e-12 else { return [] }
        let step = value / slope, rule = "$\(base)_{\(k)}=\(base)_{\(k - 1)}-\\frac{\(f.key)(\(base)_{\(k - 1)})}{\(f.key)^{\\prime}(\(base)_{\(k - 1)})}$"
        let sign = value.number() < 0 || slope.number() < 0 ? "Mind the signs: here $\(f.key)(\(x.latex))=\(value.latex)$ and $\(f.key)^{\\prime}(\(x.latex))=\(slope.latex)$, and the fraction is subtracted." : "Newton's method subtracts the fraction: \(rule)."
        return [KnownValue(right: x - step, way: x - step, slips: [.init(x + step, .wrongSign, sign), .init(x - slope / value, .invertedWrongFraction, "The fraction is upside down: \(rule).")], numbers: [x, value, slope, x * x])]
    }
}
