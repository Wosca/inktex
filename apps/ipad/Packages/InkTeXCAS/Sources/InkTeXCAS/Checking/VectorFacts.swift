import Foundation

/// What a line says about vectors, planes and determinants that stand further up on the page.
extension Judge {
    func vectorFact(_ claim: Claim, _ step: Step, _ before: Derivation) -> Finding? {
        guard let chain = claim.chain, chain.sides.count > 1, chain.relations.allSatisfy({ $0 == .equal || $0 == .approximately }), let left = chain.left?.expr, let right = chain.exprs.last else { return nil }
        let above = before.trail.claims.flatMap(\.written.chains) + before.known + (before.claim?.written.chains ?? [])
        if case .determinant(let inner) = left { return determinant(inner, right, above) }
        // |AB| = |A|\cdot|B| holds for numbers as well.
        if case .function(.abs, let inner) = left, case .product(let all) = inner, all.allSatisfy({ $0.name.map(MatrixLetters.isName) == true }) { return determinant(inner, right, above) }
        if let name = left.name, let new = numbers(right) ?? numbers(state.scope.values[name] ?? right) { return normal(name, new, above, before) ?? unitVector(name, new, before) }
        if case .function(.cos, let angle) = left, angle.name != nil { return cosine(left, right, before) }
        return nil
    }

    /// The entries of a column of numbers.
    private func numbers(_ e: Expr) -> [Expr]? {
        // \frac{1}{9}(2,1,2)
        if case .product = e, e.hasMatrix, case .matrix(let rows)? = try? algebra.value(e) { return numbers(.matrix(rows.map { $0.map(algebra.expr) })) }
        guard case .matrix(let rows) = e, rows.count > 1, rows.count < 5, rows.allSatisfy({ $0.count == 1 && $0[0].variables.isEmpty }) else { return nil }
        return rows.map { $0[0] }
    }

    private func isParallel(_ a: [Expr], _ b: [Expr]) -> Bool {
        let (p, q) = (a.map(number), b.map(number))
        guard p.count == q.count, let k = p.indices.max(by: { abs(p[$0]) < abs(p[$1]) }), p[k] != 0, q[k] != 0 else { return false }
        return p.indices.allSatisfy { abs(p[$0] * q[k] - q[$0] * p[k]) < 1e-9 * abs(p[k] * q[k]) }
    }

    private func column(_ all: [Expr]) -> Expr { .matrix(all.map { [algebra.neat($0)] }) }

    // MARK: Planes

    /// `\vec{n} = (2,1,2)` for the plane `2x-y+2z = 6`
    private func normal(_ name: String, _ new: [Expr], _ above: [Chain], _ before: Derivation) -> Finding? {
        guard name.hasPrefix("\\vec{n"), new.count == 3, before.scope.values.values.allSatisfy({ numbers($0)?.count != 3 }) else { return nil }
        var planes: [(chain: Chain, normal: [Expr])] = []
        for chain in above where chain.isEquation && chain.sides.count == 2 && !planes.contains(where: { $0.chain == chain }) {
            // y = x+1 is a line in the plane of x and y.
            if chain.solvedName != nil, chain.variables.count < 3 { continue }
            for names in [["x", "y", "z"], ["x_{1}", "x_{2}", "x_{3}"]] where chain.variables.isSubset(of: names) && chain.variables.count > 1 {
                guard let whole = algebra.form(chain.exprs[0] - chain.exprs[1]), whole.isPolynomial else { continue }
                let all = names.map { whole.top.coefficients(in: algebra.atom(.variable($0))) }
                guard all.allSatisfy({ $0.count < 3 && ($0.count < 2 || $0[1].constant != nil) }) else { continue }
                planes.append((chain, all.map { $0.count > 1 ? algebra.expr($0[1]) : .zero }))
            }
        }
        guard let plane = planes.first else { return nil }
        if planes.contains(where: { isParallel($0.normal, new) }) { return .correct() }
        guard planes.count == 1 else { return nil }
        let letters = plane.chain.variables.contains("x_{1}") ? "$x_{1}$, $x_{2}$ and $x_{3}$" : "$x$, $y$ and $z$"
        return .wrong(Mistake(.vectors, "The normal vector is made of the numbers in front of \(letters) in $\(plane.chain.latex)$, with their signs.", weight: 7), correction: "\(name)=\(column(plane.normal).latex)")
    }

    /// `\vec{e} = \frac{1}{9}(2,1,2)` for `\vec{v} = (2,1,2)`
    private func unitVector(_ name: String, _ new: [Expr], _ before: Derivation) -> Finding? {
        guard name.hasPrefix("\\vec{e") || name.hasPrefix("\\hat{") || name.hasSuffix("_{0}") || name.hasSuffix("_{0}}"), name != "\\vec{e_{1}}" else { return nil }
        let size = new.map(number).reduce(0) { $0 + $1 * $1 }.squareRoot()
        guard let (v, own) = before.scope.values.sorted(by: { $0.key < $1.key }).lazyCompactMap({ key, value in numbers(value).map { (key, $0) } }).first(where: { key, value in key != name && isParallel(value, new) }) else { return nil }
        if abs(size - 1) < 1e-9 || new.contains(where: \.hasDecimals) && abs(size - 1) < 0.02 { return .correct() }
        let length = own.map(number).reduce(0) { $0 + $1 * $1 }.squareRoot()
        // With the length from above, which was wrong
        if let old = before.carried.last(where: { if case .function(.abs, .variable(v)) = $0.whole { return true } else { return false } }), abs(size * number(old.value) - length) < 1e-9 * length { return .correct(follows: old.line) }
        guard abs(size - length) > 1e-9 * length, let form = algebra.form(.sqrt(.sum(own.map { .power($0, .two) }))) else { return nil }
        let root = algebra.expr(form)
        return .wrong(Mistake(.vectorLength, "A unit vector has the length $1$: divide $\(v)$ by its length $\\left|\(v)\\right|=\(root.latex)$.", weight: 7), correction: "\(name)=\(Expr.quotient(.one, root).latex)\(column(own).latex)")
    }

    // MARK: Angles

    /// `\cos\varphi = \frac{5}{14\cdot 5}` where the lengths are `\sqrt{14}` and `\sqrt{5}`
    private func cosine(_ left: Expr, _ right: Expr, _ before: Derivation) -> Finding? {
        let all = before.scope.values.sorted { $0.key < $1.key }.compactMap { key, value in numbers(value).map { (name: key, entries: $0) } }
        guard all.count == 2, all[0].entries.count == all[1].entries.count, right.variables.isEmpty, case let value = number(right), value.isFinite else { return nil }
        let (a, b) = (all[0].entries.map(number), all[1].entries.map(number)), dot = zip(a, b).reduce(0) { $0 + $1.0 * $1.1 }
        let (p, q) = (a.reduce(0) { $0 + $1 * $1 }, b.reduce(0) { $0 + $1 * $1 }), size = (p * q).squareRoot()
        let tolerance = right.hasDecimals ? 0.006 : 1e-9
        func isValue(_ other: Double) -> Bool { abs(abs(value) - abs(other)) < tolerance }
        guard size > 0 else { return nil }
        if isValue(dot / size) { return .correct() }
        if !before.carried.isEmpty {
            let names = all.map { Expr.variable($0.name) }, own = withCarried(.product(names) / .product(names.map { .function(.abs, $0) }), before)
            guard let source = own.line, case .scalar(let ratio)? = try? algebra.value(state.scope.resolve(own.value)) else { return nil }
            return isValue(number(algebra.expr(ratio))) ? .correct(follows: source) : nil
        }
        guard dot != 0 else { return nil }
        let rule = "$\(left.latex)=\\frac{\(all[0].name)\\cdot \(all[1].name)}{\\left|\(all[0].name)\\right|\\left|\(all[1].name)\\right|}$"
        func whole(_ value: Double) -> Expr? { abs(value - value.rounded()) < 1e-9 ? Expr(Rational(Int(clamped: value.rounded()))) : nil }
        let roots = [p, q].compactMap { whole($0).map { algebra.neat(.sqrt($0)) } }
        let lengths = roots.count == 2 ? " Here $\\left|\(all[0].name)\\right|=\(roots[0].latex)$ and $\\left|\(all[1].name)\\right|=\(roots[1].latex)$." : ""
        let correction = roots.count == 2 ? whole(dot).map { "\(left.latex)=\(Expr.quotient($0, .multiply(roots)).latex)" } : nil
        func wrong(_ hint: String) -> Finding { .wrong(Mistake(.dotProduct, hint + lengths, weight: 7), correction: correction) }
        if p != 1 || q != 1, isValue(dot / (p * q)) { return wrong("A length is the root of the sum of the squares: \(rule).") }
        if isValue(dot / (p.squareRoot() + q.squareRoot())) { return wrong("Multiply the two lengths, do not add them: \(rule).") }
        if isValue(dot / p.squareRoot()) && q != 1 || isValue(dot / q.squareRoot()) && p != 1 || isValue(dot) { return wrong("Divide by both lengths: \(rule).") }
        return nil
    }

    // MARK: Determinants of letters

    /// `\det(AB) = 5` where `\det A = 2` and `\det B = 3`
    private func determinant(_ inner: Expr, _ right: Expr, _ above: [Chain]) -> Finding? {
        guard inner.name == nil, let value = algebra.form(right)?.constant else { return nil }
        var known: [Expr: Rational] = [:]
        for chain in above { if let a = chain.left?.expr.sizedLetter, let size = chain.exprs.last.flatMap(algebra.form)?.constant { known[a] = size } }
        guard !known.isEmpty else { return nil }
        /// The determinant and the numbers in front, which count once for every row.
        func size(_ e: Expr) -> (value: Rational, front: Rational)? {
            if let found = known[e] { return (found, .one) }
            switch e {
            case .negative(let a): return size(a).map { ($0.value, -$0.front) }
            case .transpose(let a): return size(a)
            case .power(let a, let n):
                guard let n = n.int, let a = size(a), !a.value.isZero || n > 0, let value = a.value.raised(to: n), let front = a.front.raised(to: n) else { return nil }
                return (value, front)
            case .product(let all):
                var result = (value: Rational.one, front: Rational.one)
                for factor in all {
                    if let c = factor.rational { result.front = result.front * c } else if let own = size(factor) { result = (result.value * own.value, result.front * own.front) } else { return nil }
                }
                return result
            default: return nil
            }
        }
        func wrong(_ hint: String, _ correction: Rational? = nil) -> Finding { .wrong(Mistake(.determinant, hint, weight: 7), correction: correction.map { (above.contains { if case .function(.abs, _)? = $0.left?.expr { return true } else { return false } } ? Expr.function(.abs, inner) : .determinant(inner)).latex + "=" + Expr($0).latex }) }
        if case .sum(let all) = inner {
            let sizes = all.map { term in known[term.unsigned.1].map { term.unsigned.isNegative ? -$0 : $0 } }
            guard !sizes.contains(nil), sizes.compactMap({ $0 }).reduce(.zero, +) == value else { return nil }
            return wrong("The determinant of a sum is not the sum of the determinants. Work out the sum first.")
        }
        guard let own = size(inner) else { return nil }
        if own.front == .one {
            if own.value == value { return .correct() }
            let names = inner.factors
            if case .product = inner, names.count > 1, names.compactMap({ known[$0] }).count == names.count {
                let isSum = names.compactMap { known[$0] }.reduce(.zero, +) == value
                return wrong("$\\det(AB)=\\det A\\cdot\\det B$: multiply the two\(isSum ? ", do not add them" : "").", own.value)
            }
            if case .power(let a, let n) = inner, let n = n.int, known[a] != nil { return wrong(n == -1 ? "$\\det A^{-1}=\\frac{1}{\\det A}$." : "$\\det A^{\(n)}=(\\det A)^{\(n)}$.", own.value) }
            if case .transpose = inner { return wrong("$\\det A^{T}=\\det A$, with the same sign.", own.value) }
            return nil
        }
        if (2...6).contains(where: { own.front.raised(to: $0).map { $0 * own.value } == value }) { return .correct() }
        guard own.front * own.value == value, own.front.magnitude != .one else { return nil }
        return wrong("$\\det(cA)=c^{n}\\det A$: each of the $n$ rows brings the factor with it, not only one.")
    }
}

extension Expr {
    /// `A` for `\det A` and `|A|`
    fileprivate var sizedLetter: Expr? {
        switch self {
        case .determinant(let a) where a.name != nil: return a
        case .function(.abs, let a) where a.name.map(MatrixLetters.isName) == true: return a
        default: return nil
        }
    }
}
