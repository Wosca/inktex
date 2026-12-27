import Foundation

/// A result that the student got wrong, such as `\det A = 14`, or `A^{2} = \begin{pmatrix}...`. The lines below go on with it.
struct Carried: Equatable {
    /// `\det A`, `A^{2}`, `|\vec{a}|`, `z_{1}z_{2}`
    var whole: Expr
    var value: Expr
    var line: Int
}

extension Judge {
    /// Accepts a line that is right with the wrong results from further up, and notes what goes wrong here.
    ///
    /// - Parameter before: The state in which the claim was judged.
    mutating func carry(_ finding: Finding, _ claim: Claim, from before: Derivation) -> Finding {
        guard state.scope.values.values.contains(where: { $0.hasMatrix || $0.isComplex }) else { return finding }
        let chains = claim.map(withDeterminants).chains.filter { $0.sides.count > 1 && !$0.relations.contains { !$0.claimsEquality } }
        state.lastSide = nil
        var result = finding
        if !before.carried.isEmpty, !chains.isEmpty {
            switch finding {
            case .wrong(let mistake, _, _): result = carried(chains, before, mistake.weight) ?? finding
            case .silent: if case .correct(let note, let source)? = carried(chains, before, .max) { result = .correct(note: note, follows: source) }
            default: break
            }
        }
        for chain in chains { noteResult(chain, isRight: result == .silent ? nil : { if case .correct(_, nil) = result { return true } else { return false } }()) }
        state.lastSide = chains.last?.sides.last ?? nil
        return result
    }

    /// `|A|` is a determinant if the letter stands for a matrix.
    private func withDeterminants(_ e: Expr) -> Expr {
        e.map { node in
            guard case .function(.abs, let inner) = node, case .matrix(let rows)? = try? algebra.value(state.scope.resolve(inner)), rows[0].count > 1 else { return node }
            return .determinant(inner)
        }
    }

    /// `nil` if the wrong results from above do not explain this line either.
    private func carried(_ chains: [Chain], _ before: Derivation, _ weight: Int) -> Finding? {
        var line: Int?, isExplained = false
        for chain in chains {
            var sides = chain.sides
            if sides[0] == nil { sides[0] = before.lastSide }
            // X = A^{-1}B gives X its meaning, and \cos\theta = \frac{\vec a\cdot\vec b}{|\vec a||\vec b|} is an equation for \theta.
            if let first = sides[0]?.expr, first.name.map({ before.scope.values[$0] == nil }) ?? !values(sides)[0].variables.isEmpty { sides.removeFirst() }
            guard sides.count > 1, !sides.contains(nil) else { return nil }
            let world = World(before.carried, algebra) { state.scope.resolve($0) }, other = sides.map { world.value(of: $0!.expr) }
            let plain = values(sides), carried = values(zip(sides, other).map { Side($1.value, latex: $0!.latex) })
            for i in sides.indices.dropFirst() {
                if identity.compare(plain[i - 1], plain[i], explains: false).isEqual { continue }
                guard let source = [line, other[i - 1].line, other[i].line].compactMap({ $0 }).max() else { return nil }
                line = source
                let inner = identity.compare(carried[i - 1], carried[i])
                if inner.isEqual {
                    isExplained = true
                    continue
                }
                // The slip is easier to see next to what the student went on with.
                guard case .different(let diagnosis?) = inner, diagnosis.mistake.weight > weight else { return nil }
                return .wrong(diagnosis.mistake, correction: correction(diagnosis, carried[i - 1], carried[i]), follows: source)
            }
        }
        return isExplained ? .correct(follows: line) : nil
    }

    /// `e` with the wrong results from above in it, and the line that they come from
    func withCarried(_ e: Expr, _ before: Derivation) -> (value: Expr, line: Int?) { World(before.carried, algebra) { state.scope.resolve($0) }.value(of: e) }

    /// With everything put in that the page knows.
    private func values(_ sides: [Side?]) -> [Expr] {
        let numbers = state.scope.values.filter { !$0.value.hasMatrix && $0.value.variables.isEmpty }
        return resolved(Chain(sides, Array(repeating: .equal, count: max(0, sides.count - 1)))).exprs.map { $0.variables.isEmpty ? $0 : $0.replacing(numbers) }
    }

    /// Notes the results in `\det A = 12+2 = 14`, if they are not what they should be.
    private mutating func noteResult(_ chain: Chain, isRight: Bool?) {
        guard let isRight, let last = chain.sides.last, last?.expr.size(limit: 200) ?? 200 < 200 else { return }
        for case let side? in chain.sides.dropLast() where side.expr.name == nil && !side.expr.variables.isEmpty && side.expr.size(limit: 30) < 30 {
            let both = values([side, last])
            guard both.allSatisfy(\.variables.isEmpty) else { continue }
            state.carried.removeAll { $0.whole == side.expr }
            if !isRight, case .different = identity.compare(both[0], both[1], explains: false) { state.carried.append(Carried(whole: side.expr, value: both[1], line: line)) }
        }
    }
}

/// The page as it would be if the wrong results were right.
private struct World {
    let carried: [Carried]
    let algebra: Algebra
    /// Puts in what the letters stand for.
    let known: (Expr) -> Expr

    init(_ carried: [Carried], _ algebra: Algebra, known: @escaping (Expr) -> Expr) { (self.carried, self.algebra, self.known) = (carried.reversed(), algebra, known) }

    /// `\frac{1}{\det A}B` with the student's `\det A`, and the line that comes from.
    func value(of e: Expr) -> (value: Expr, line: Int?) {
        for result in carried {
            if let new = value(of: e, result) { return (new, result.line) }
        }
        var line: Int?
        let children = e.children.map { child -> Expr in
            let (new, from) = value(of: child)
            line = [line, from].compactMap { $0 }.max()
            return new
        }
        return line == nil ? (e, nil) : (e.with(children), line)
    }

    private func value(of e: Expr, _ result: Carried) -> Expr? {
        if e == result.whole { return result.value }
        switch (e, result.whole) {
        // A^{3} is A^{2}A.
        case (.power(let base, let n), .power(let same, let m)):
            guard base == same, let n = n.int, let m = m.int, m > 1, n > m else { return nil }
            return .product([result.value, n == m + 1 ? base : .power(base, Expr(n - m))])
        // ABC is (AB)C.
        case (.product(let all), .product(let part)):
            guard all.count > part.count, let i = (0...(all.count - part.count)).first(where: { Array(all[$0..<($0 + part.count)]) == part }) else { return nil }
            return .product(Array(all[..<i]) + [result.value] + Array(all[(i + part.count)...]))
        // The formula with the determinant works for any number in its place.
        case (.power(let base, let n), .determinant(let same)):
            guard base == same, n.int == -1, case .matrix(let rows)? = try? algebra.value(known(base)), let turned = try? algebra.adjugate(rows), let size = number(result.value) else { return nil }
            return .matrix(turned.map { $0.map { algebra.expr($0) / size } })
        // \det A^{2} = (\det A)^{2}
        case (.determinant(let inner), .determinant(let base)):
            guard inner.contains(where: { $0 == base }) else { return nil }
            return scaled(base, result).map { .determinant(inner.replacing(part: base, with: $0)) }
        case (.function(.abs, let inner), .function(.abs, let base)):
            guard inner.variables == base.variables, inner.contains(where: { $0 == base }), let new = scaled(base, result) else { return nil }
            return .function(.abs, inner.replacing(part: base, with: new))
        default: return nil
        }
    }

    /// A number other than 0
    private func number(_ e: Expr) -> Expr? { if case .scalar(let value)? = try? algebra.value(e), !value.isZero { return algebra.expr(value) } else { return nil } }

    /// A matrix with the student's determinant, or a vector with the student's length.
    private func scaled(_ base: Expr, _ result: Carried) -> Expr? {
        guard case .matrix(let rows)? = try? algebra.matrix(known(base)), let old = number(known(result.whole)), let new = number(result.value) else { return nil }
        let isVector = rows[0].count == 1
        return .matrix(rows.enumerated().map { i, row in i == 0 || isVector ? row.map { new / old * $0 } : row })
    }
}
