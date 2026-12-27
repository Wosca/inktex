import Foundation

/// Equations with solutions that are not real.
extension Judge {
    /// Several letters and an imaginary unit: only what can be shown to follow is marked.
    mutating func complexStep(_ new: Claim, _ current: Strand<Claim>) -> Finding {
        guard let a = current.written.chain, let b = new.chain, a.isEquation, b.isEquation else { return fresh(new, current) }
        func fits(_ solved: Chain, _ other: Chain) -> Bool {
            guard let name = solved.solvedName, other.variables.contains(name) else { return false }
            return Compare.values(other.exprs[0].replacing(name, with: solved.exprs[1]), other.exprs[1].replacing(name, with: solved.exprs[1])).isEqual
        }
        var follows = Solver.isMultiple(a, b) || fits(b, a) || fits(a, b)
        // |Z| = \omega L from Z = i\omega L
        if !follows, case .function(.abs, let u) = b.exprs[0], u == a.exprs[0] { follows = [.equal, .equalInPart].contains(Compare.values(.function(.abs, a.exprs[1]), b.exprs[1])) }
        guard follows else { return fresh(new, current) }
        advance(new, current)
        return .correct(follows: current.fault)
    }

    /// `x = -2+3i` once more, now below `x+2 = -3i`
    func isRepeated(_ new: Claim, _ current: Strand<Claim>, _ x: String) -> Bool {
        guard current.line >= line - 1, current.fault == nil, !isSolved(current.written), current.written.exprs.contains(where: \.isComplex), state.trail.claims.contains(where: { $0.written == new && isSolved(new) }),
              let own = solver.complexValues(current.written, x), let found = solver.complexValues(new, x), !own.isEmpty else { return false }
        return !own.contains { z in found.contains { Solver.isNear(z, $0) } }
    }

    /// Whether the page works with complex numbers: `z` is their usual letter, or `i` stands in one of the lines.
    func isComplexPage(_ x: String) -> Bool { link(x) == nil && (["z", "w"].contains(x) || state.trail.claims.contains { $0.written.exprs.contains(where: \.isComplex) }) }

    /// `z=-2\pm 3i` for `z^{2}+4z+13 = 0`, if the page works with complex numbers
    func complexPair(_ claim: Claim, _ x: String) -> String? {
        isComplexPage(x) ? claim.chain.flatMap { formula($0, x) }?.solution.latex : nil
    }

    /// `z^{2} = -1` after `z^{4}+5z^{2}+4 = 0`: the others are still missing.
    func lostComplex(_ new: Claim, _ current: Strand<Claim>, _ x: String) -> Finding? {
        guard isComplexPage(x), let whole = solver.complexValues(current.written, x), let own = solver.complexValues(new, x), own.count < whole.count else { return nil }
        let degree = current.written.chain.flatMap { solver.polynomial($0, x) }.map { $0.count - 1 } ?? whole.count
        let start = degree == whole.count ? "An equation of degree $\(degree)$ has $\(degree)$ solutions" : "This equation has $\(whole.count)$ different solutions"
        return .incomplete(Mistake(.lostSolution, start + " among the complex numbers. Some of them are still missing here."))
    }

    /// `z+1 = 3i` for `(z+1)^{2} = -9`: one of two roots.
    mutating func oneComplexRoot(_ new: Claim, _ current: Strand<Claim>, _ x: String) -> Finding? {
        guard !isSolved(new), new.exprs.contains(where: { $0.variables.isEmpty && !number($0).isFinite }), solver.overlap(current.written, new, x) == .narrower else { return nil }
        advance(new, current)
        state.pending.append(.init(line: line, x: x, values: [], parent: current.written, parts: [new]))
        return .incomplete(Mistake(.missingPlusMinus, "The negative root solves it as well. Write $\\pm$ in front of the root."))
    }

    /// `z+1 = -3i` after `z+1 = 3i` and `z = -1+3i`: the root of `(z+1)^{2} = -9` that was still missing.
    mutating func otherComplexRoot(_ new: Claim) -> Finding? {
        guard let x = single(new), !isSolved(new), let own = solver.complexValues(new, x), !own.isEmpty, let i = state.pending.lastIndex(where: { !$0.isExtra && $0.x == x && $0.values.isEmpty }) else { return nil }
        let pending = state.pending[i]
        guard let whole = solver.complexValues(pending.parent, x), own.allSatisfy({ z in whole.contains { Solver.isNear(z, $0) } }), let found = solver.complexValues(.any(pending.parts + [new]), x), whole.allSatisfy({ z in found.contains { Solver.isNear(z, $0) } }) else { return nil }
        cleared.insert(pending.line)
        state.pending.remove(at: i)
        advance(new, Strand(written: pending.parent, line: pending.line))
        return .correct()
    }

    /// `z = -1\pm 2` for `z^{2}+2z+5 = 0`
    private func missingUnit(_ new: Claim, _ current: Strand<Claim>, _ x: String) -> (Mistake, String)? {
        guard let chain = new.chain, chain.solvedName == x, let value = chain.right?.expr, value.hasPlusMinus, value.variables.isEmpty, !value.isComplex, let whole = solver.complexValues(current.written, x), whole.count == 2 else { return nil }
        let middle = tidy((value.branch(1) + value.branch(-1)) / 2), size = tidy((value.branch(1) - value.branch(-1)) / 2), (a, b) = (number(middle), number(size))
        guard b != 0, a.isFinite, b.isFinite, whole.allSatisfy({ abs($0.re - a) < 1e-9 * max(1, abs(a)) && abs(abs($0.im) - abs(b)) < 1e-9 * max(1, abs(b)) }) else { return nil }
        let root = Expr.product([.plusMinus, tidy(.multiply([size, .i]))])
        return (Mistake(.imaginarySquare, "The number under the root is negative, so its root has a factor $i$.", weight: 8), Chain(.variable(x), .equal, middle.isZero ? root : .sum([middle, root])).latex)
    }

    /// `z+1 = \pm 3` for `(z+1)^{2} = -9`, or `z = \pm 1, z = \pm 2` for `z^{2} = -1, z^{2} = -4`
    mutating func imaginarySlip(_ new: Claim, _ current: Strand<Claim>) -> Finding? {
        guard let x = single(new), isComplexPage(x), let squares = view(current.written, x)?.chains, !squares.isEmpty else { return nil }
        var mistake: Mistake?, right: [String] = []
        for chain in new.chains {
            guard chain.isEquation, chain.exprs[1].variables.isEmpty, case let root = chain.exprs[1].withSign(1), number(root).isFinite else { return nil }
            var line = chain.latex
            if let value = squares.compactMap({ negativeSquare($0, chain.exprs[0], root) }).first {
                mistake = mistake ?? Mistake(.imaginarySquare, "The square of \(root.inline) is \(tidy(value.negated).inline), not \(value.inline). The root of a negative number has a factor $i$.", weight: 8)
                line = Chain(chain.exprs[0], .equal, .product([.plusMinus, tidy(.multiply([.sqrt(value.negated), .i]))])).latex
            }
            if !right.contains(line) { right.append(line) }
        }
        if mistake == nil, let found = missingUnit(new, current, x) { (mistake, right) = (found.0, [found.1]) }
        guard let mistake else { return nil }
        fail(new, current)
        return .wrong(mistake, correction: right.joined(separator: "\\text{ or }"), follows: current.fault)
    }

    /// `-9` from `(z+1)^{2} = -9`, if `z+1` was set to its root without the sign.
    private func negativeSquare(_ chain: Chain, _ base: Expr, _ root: Expr) -> Expr? {
        guard chain.isEquation else { return nil }
        return zip(chain.exprs, chain.exprs.reversed()).first { l, r in
            guard case .power(let u, .number(2)) = l, r.variables.isEmpty, number(r) < 0, algebra.form(u) == algebra.form(base) else { return false }
            return abs(number(root) * number(root) + number(r)) < 1e-9 * abs(number(r))
        }?.1
    }

    /// `z_{2} = 1-3i` after `z_{1} = -1+3i`: only the sign in front of `i` changes.
    private mutating func conjugateSlip(_ new: Claim, _ values: [Expr], _ x: String) -> Finding? {
        guard values.count == 1, let i = state.pending.indices.last, case let pending = state.pending[i], pending.line == state.claim?.line, !pending.isExtra, pending.x == x, let first = state.claim?.written.chain?.right?.expr, first.isComplex, case let mate = Expr.total(first.terms.map { $0.isComplex ? $0.negated : $0 }),
              pending.parent.chain.flatMap({ solver.polynomial($0, x) }) != nil, allows(pending.parent, x, mate), !allows(pending.parent, x, values[0]) else { return nil }
        cleared.insert(pending.line)
        state.pending.remove(at: i)
        fail(new, Strand(written: pending.parent, line: pending.line))
        return .wrong(Mistake(.differentSolution, "The other solution is the conjugate of \(first.inline): only the sign in front of $i$ changes.", weight: 6), correction: Chain(.variable(x), .equal, mate).latex)
    }

    /// `z_{2} = 1-2i` after `z = -1\pm 2i` and `z_{1} = -1+2i`: the other solution went wrong, it is not another form of the first one.
    private mutating func mateSlip(_ new: Claim, _ value: Expr, _ current: Strand<Claim>, _ x: String) -> Finding? {
        guard isSolved(current.written), current.fault == nil, let first = current.written.chain?.right?.expr, first.variables.isEmpty, !first.hasPlusMinus, first == tidy(first) else { return nil }
        let own = first.complex([:])
        for old in state.trail.claims.reversed() where old.line != current.line {
            guard let whole = solver.complexValues(old.written, x), whole.count > 1, whole.contains(where: { Solver.isNear(own, $0) }) else { continue }
            if let i = state.pending.lastIndex(where: { !$0.isExtra && $0.x == x && $0.line == current.line }) {
                cleared.insert(current.line)
                state.pending.remove(at: i)
            }
            fail(new, Strand(written: old.written, truth: old.truth, fault: old.fault, line: old.line))
            var others: [Expr] = []
            if case .values(_, let all) = target(old.written).asValues { others = all.flatMap(\.branches).map(tidy).filter { !Solver.isNear(own, $0.complex([:])) } }
            let right = others.count == 1 ? Chain(.variable(x), .equal, others[0]).latex : nil
            if right != nil, case .wrong(let mistake, _, _) = finding(measure(others[0], value), others[0], value, isCertain: true), mistake.weight >= 3 { return .wrong(mistake, correction: right, follows: old.fault) }
            return .wrong(Mistake(.differentSolution, "This does not solve the equation. Put it in to check."), correction: right, follows: old.fault)
        }
        return nil
    }

    /// Whether a value solves an equation, or one of several, with complex numbers as well.
    func allows(_ claim: Claim, _ x: String, _ value: Expr) -> Bool {
        claim.chains.contains { chain in
            guard chain.isEquation, let l = chain.left?.expr, let r = chain.right?.expr else { return false }
            return (chain.exprs.contains(where: \.hasPlusMinus) ? [1, -1] : [1]).contains { Compare.complex(l.withSign($0).replacing(x, with: value), r.withSign($0).replacing(x, with: value)).isEqual }
        }
    }

    /// `z^{3} = 8e^{i\frac{\pi}{2}}` for `z^{3} = 8e^{i(\frac{\pi}{2}+2k\pi)}`: whole turns change nothing. `nil` if there are none.
    func withoutTurns(_ claim: Claim) -> Claim? {
        guard case .chain(let chain) = claim, chain.solvedName == nil, chain.exprs.contains(where: \.isComplex), let k = ["k", "n", "m", "j", "l"].first(where: { k in chain.exprs.contains { $0.depends(on: k) } }), chain.exprs.contains(where: { $0.variables.subtracting([k]).count == 1 }) else { return nil }
        var isTurn = true
        func plain(_ e: Expr) -> Expr {
            guard e.depends(on: k) else { return e }
            let start = tidy(e.replacing(k, with: .zero))
            guard e.variables == [k], case let first = start.complex([:]), first.isFinite, (-1...4).allSatisfy({ Solver.isNear(e.complex([k: Complex(Double($0))]), first) }) else {
                if e.name == k { isTurn = false }
                return e.with(e.children.map(plain))
            }
            return start
        }
        let new = claim.map(plain)
        return isTurn ? new : nil
    }

    /// `z_{k} = 2e^{i(\frac{\pi}{6}+\frac{2k\pi}{3})}` for `z^{3} = 8i`: all roots in one formula.
    mutating func rootFormula(_ claim: Claim) -> Finding? {
        // with k = 0, 1, 2 behind it
        var parts = [claim]
        if case .all(let all) = claim { parts = all }
        guard let current = state.claim, let new = parts.first, let chain = new.chain, chain.isEquation, chain.sides.count == 2, chain.sides[0] != nil, let name = chain.exprs[0].name,
              case let value = chain.exprs[1], value.variables.count == 1, let k = value.variables.first, ["k", "n", "m", "j", "l"].contains(k), parts.dropFirst().allSatisfy({ $0.variables == [k] }),
              let x = single(current.written), k != x, name == x || name == "\(x)_{\(k)}",
              case let numbers = (-1...13).map({ value.complex([k: Complex(Double($0))]) }), numbers.allSatisfy(\.isFinite), numbers.contains(where: { abs($0.im) > 1e-9 }),
              let whole = solver.complexValues(current.written, x), (2...12).contains(whole.count) else { return nil }
        let isRoot = numbers.map { z in whole.contains { Solver.isNear(z, $0) } }
        let turn = "\\frac{2\\pi}{\(whole.count)}", turning = "The $\(whole.count)$ roots are a turn of $\(turn)$ apart, so $\(k)\\cdot\(turn)$ has to be added to the angle."
        if isRoot.allSatisfy({ $0 }) {
            guard whole.allSatisfy({ z in numbers.contains { Solver.isNear(z, $0) } }) else { return .incomplete(Mistake(.lostSolution, turning)) }
            let all = Claim.any(whole.indices.map { .chain(Chain(.variable(x), .equal, value.replacing(k, with: Expr($0)))) })
            advance(all, current)
            settle(all)
            return .correct(follows: current.fault)
        }
        fail(new, current)
        return .wrong(Mistake(.complexNumber, isRoot[1] ? turning : "For $\(k)=0$ this does not solve the line above. Take the root of the length, and divide the angle by $\(whole.count)$.", weight: 6), follows: current.fault)
    }

    /// Solutions that are not real: `x = \pm 2i`, or `x = \frac{-2\pm\sqrt{-16}}{2}`.
    mutating func complex(_ new: Claim, _ above: Strand<Claim>) -> Finding? {
        var current = above
        // z = \pm i for u = -1 with u = z^{2}
        if let z = single(new), let u = single(above.written), z != u, link(u)?.variables == [z], let seen = view(above.written, z) { current.written = seen }
        guard let x = single(current.written), !new.exprs.contains(where: { $0.depends(on: x) && $0.name == nil }), case .values(let name, let values) = target(new).asValues, name == x || name == "", !values.isEmpty else { return nil }
        let all = values.flatMap { value in (value.hasPlusMinus ? [1, -1] : [1]).map { value.withSign($0) } }
        guard all.contains(where: { !number($0).isFinite }) || current.written.exprs.contains(where: \.isComplex), all.allSatisfy({ $0.variables.isEmpty && $0.complex([:]).isFinite }) else { return nil }
        if let result = negativeLogarithm(new, all, current, x) { return result }
        for old in [current] + state.trail.claims.reversed() {
            guard let seen = view(old.written, x), all.allSatisfy({ allows(seen, x, $0) }) else { continue }
            // x = -2+3i below x+2 = -3i
            if old.line < current.line, leavesAbove(new, x) || isRepeated(new, current, x) { continue }
            if isOneOfMany(seen, x, all[0]) { return .silent }
            let isKnown = state.pending.contains { !$0.isExtra && $0.parent == seen }
            // x = 1 was found before.
            let before = state.trail.claims.filter { isSolved($0.written) && single($0.written) == x && $0.fault == nil }.map(\.written)
            advance(new, Strand(written: seen, truth: old.truth, fault: old.fault, line: old.line))
            settle(new)
            guard !isKnown, let whole = solver.complexValues(seen, x), let found = solver.complexValues(.any(before + [new]), x) else { return .correct(follows: old.fault) }
            let missing = whole.filter { z in !found.contains { Solver.isNear(z, $0) } }
            if missing.isEmpty { return .correct(follows: old.fault) }
            state.pending.append(.init(line: line, x: x, values: [], parent: seen, parts: before + [new]))
            let isConjugate = missing.contains { z in found.contains { Solver.isNear(z, Complex(re: $0.re, im: -$0.im)) } }
            return .incomplete(Mistake(isConjugate ? .missingPlusMinus : .lostSolution, isConjugate ? "The conjugate solves it as well: complex solutions of a real equation come in pairs." : "There are more solutions. An equation of degree $\(whole.count)$ has $\(whole.count)$ of them among the complex numbers."))
        }
        let coefficients = current.written.chain.flatMap { solver.polynomial($0, x) } ?? []
        if isSolved(current.written) {
            if let result = conjugateSlip(new, values, x) { return result }
            if let found = current.written.chain.flatMap({ branchSlip($0, new) }), found.mistake.weight >= 3 {
                fail(new, current)
                return .wrong(found.mistake, correction: found.latex, follows: current.fault)
            }
        }
        let wrong = all.filter { !allows(current.written, x, $0) }
        if values.count == 1, let result = mateSlip(new, values[0], current, x) { return result }
        // z = (2+3i)(1-4i) in one line, and z = -10-5i in the next
        if values.count == 1, let chain = current.written.chain, chain.solvedName == x, let old = chain.right?.expr, old.variables.isEmpty, !old.hasPlusMinus {
            let verdict = measure(old, values[0])
            if !verdict.isEqual, case .wrong(let mistake, let correction, _) = finding(verdict, old, values[0], isCertain: true).naming(x) {
                fail(new, current)
                return .wrong(mistake, correction: correction, follows: current.fault)
            }
        }
        let hasOthers = solver.complexValues(current.written, x)?.contains { abs($0.im) > 1e-9 } == true
        let right = hasOthers ? nil : solutions(current.written, x)
        fail(new, current)
        if let mistake = factorSign(current.written, wrong, x) { return .wrong(mistake, follows: current.fault) }
        if let found = movedSlip(current.written, x, values) { return .wrong(found.mistake, correction: found.latex, follows: current.fault) }
        guard coefficients.count == 3 else { return .wrong(Mistake(.differentSolution, isSolved(current.written) ? "This is not the same as in the line above." : "Put $\(x)=\(tidy(wrong[0]).latex)$ into the line above to check. The two sides differ."), correction: right, follows: current.fault) }
        if values.count == 1, let chain = current.written.chain, let found = equations.formulaPart(values[0], chain, x) { return .wrong(found.mistake, correction: found.latex, follows: current.fault) }
        let d = coefficients[1] * coefficients[1] - 4 * coefficients[2] * coefficients[0]
        return .wrong(Mistake(.quadraticFormula, "Check the formula $x=\\frac{-b\\pm\\sqrt{b^{2}-4ac}}{2a}$: here $b^{2}-4ac=\(Difference.text(d))$, $-b=\(Difference.text(-coefficients[1]))$ and $2a=\(Difference.text(2 * coefficients[2]))$."), follows: current.fault)
    }

    /// `z = 2` for `z+\overline{z} = 4` is one of many solutions.
    func isExample(_ new: Claim, of old: Claim) -> Bool {
        guard old.contains(where: { (e: Expr) in if case .function(let name, _) = e { return [.conjugate, .re, .im].contains(name) } else { return false } }),
              let x = single(old), case .values(x, let values) = target(new).asValues, values.count == 1, values[0].variables.isEmpty, !values[0].hasPlusMinus else { return false }
        return allows(old, x, values[0]) && isOneOfMany(old, x, values[0])
    }

    /// `z = 2` for `z+\overline{z} = 4`: every number next to it on some line solves the equation as well.
    private func isOneOfMany(_ claim: Claim, _ x: String, _ value: Expr) -> Bool {
        guard let chain = claim.chain, chain.isEquation, chain.sides.count == 2 else { return false }
        func gap(_ step: Complex) -> Complex { let z = [x: value.complex([:]) + step]; return chain.exprs[0].complex(z) - chain.exprs[1].complex(z) }
        // How the difference of the sides changes with the real and with the imaginary part
        let size = 1e-4, a = gap(Complex(re: size, im: 0)), b = gap(Complex(re: 0, im: size))
        return a.isFinite && b.isFinite && abs(a.re * b.im - a.im * b.re) < 1e-3 * size * size
    }

    /// `z = 3+2i` from `z+2i = 3`: with a letter for `i` it is like any other equation.
    private func movedSlip(_ claim: Claim, _ x: String, _ values: [Expr]) -> EquationDiagnosis.Found? {
        guard values.count == 1, let chain = claim.chain, chain.isEquation, chain.sides.count == 2 else { return nil }
        let old = Chain(spelled(chain.exprs[0]), .equal, spelled(chain.exprs[1])), new = Chain(.variable(x), .equal, spelled(values[0]))
        guard var found = equations.explain(old, .relation(new)), found.mistake.weight >= 5 else { return nil }
        found.mistake = Mistake(found.mistake.kind, restored(found.mistake.hint), weight: found.mistake.weight)
        found.right = found.right.map { right in
            let value = tidy(restored(right.exprs[1]))
            return Chain(restored(right.exprs[0]), .equal, .total(value.terms.filter { !$0.isComplex } + value.terms.filter(\.isComplex)))
        }
        return found
    }

    /// `z = -2i` from `(z-2i)(z+1) = 0`
    private func factorSign(_ claim: Claim, _ wrong: [Expr], _ x: String) -> Mistake? {
        guard let chain = claim.chain, chain.isEquation, let side = chain.exprs.firstIndex(where: \.isZero) else { return nil }
        let factors = chain.exprs[1 - side].unsigned.1.factors.filter { $0.depends(on: x) }
        guard factors.count > 1, let value = wrong.first else { return nil }
        for factor in factors where allows(.chain(Chain(factor, .equal, .zero)), x, value.negated) {
            return Mistake(.zeroProduct, "$\(x)=\(tidy(value).latex)$ does not make \(factor.inline) zero. Solve $\(factor.latex)=0$: the sign turns around.", weight: 8)
        }
        return Mistake(.zeroProduct, "A product is zero only if one of its factors is. Set each factor to $0$ on its own.", weight: 5)
    }

    /// `x = \ln(-2)` for `e^{x} = -2`: not a number, as long as nothing on the page is complex.
    private mutating func negativeLogarithm(_ new: Claim, _ values: [Expr], _ current: Strand<Claim>, _ x: String) -> Finding? {
        guard !["z", "w"].contains(x), !(values + state.trail.claims.flatMap(\.written.exprs)).contains(where: \.isComplex) else { return nil }
        var found: Expr?
        for value in values {
            value.visit { e in
                switch e {
                case .function(let name, let a) where name == .ln || name == .log: if number(a) < 0 { found = e }
                case .log(_, let a): if number(a) < 0 { found = e }
                default: break
                }
            }
        }
        guard let found else { return nil }
        let right = solutions(current.truth ?? current.written, x)
        fail(new, current)
        return .wrong(Mistake(.noSolution, "\(found.inline) is not a real number. A logarithm only takes positive numbers.", weight: 6), correction: right, follows: current.fault)
    }
}
