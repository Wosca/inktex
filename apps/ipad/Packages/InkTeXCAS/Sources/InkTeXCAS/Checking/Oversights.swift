import Foundation

/// Slips that leave an equation behind which could be true on its own, so that only the line above, or the letters below a fraction bar, tell that something went wrong.
extension Judge {
    func oversight(_ claim: Claim, _ before: Derivation, latex: String = "") -> Finding? {
        guard var chain = claim.chain else { return nil }
        if let finding = otherCount(latex, chain) { return finding }
        // = \frac{2xh+h^{2}}{h} = 2x
        if chain.sides.count > 2, chain.sides[0] == nil { chain = Chain(Array(chain.sides.dropFirst()), Array(chain.relations.dropFirst())) }
        guard chain.sides.allSatisfy({ $0 != nil }), chain.relations.allSatisfy({ $0 == .equal || $0 == .approximately }), chain.exprs.count == chain.relations.count + 1, chain.exprs.count > 1 else { return nil }
        return neverEqual(chain) ?? stillInside(chain, before) ?? onlyFactors(chain, before) ?? movedPoint(chain, before) ?? sameLetters(chain, before) ?? openCalculation(chain, before)
    }

    private func isPlain(_ f: Fraction) -> Bool { (Array(f.top.atoms) + Array(f.bottom.atoms)).allSatisfy { algebra.atoms[$0].name != nil } }

    /// `\frac{2xh+h^{2}}{h} = 2x`: the sides differ by `h`, and `h` is not zero.
    private func neverEqual(_ chain: Chain) -> Finding? {
        for (i, relation) in chain.relations.enumerated() where relation == .equal {
            let (a, b) = (chain.exprs[i], chain.exprs[i + 1]), whole = a - b
            // \frac{x^{2}}{x} = 0 is a question.
            guard !a.isZero, !b.isZero, !whole.usesCalculus, !whole.hasPlusMinus, !whole.hasMatrix, !whole.isComplex, !whole.hasUnknownFunction, !whole.hasDecimals, let form = algebra.form(whole), isPlain(form), form.top.terms.count == 1, form.top.constant == nil else { continue }
            // Every letter of the difference stands below a fraction bar.
            let letters = algebra.expr(form.top).variables, below = whole.divisors.flatMap(\.factors).compactMap { factor -> String? in if case .power(let base, _) = factor { return base.name } else { return factor.name } }
            guard letters.isSubset(of: below), case .different(let found) = identity.compare(a, b) else { continue }
            let right = tidy(a), correction = chain.exprs.count == 2 ? Chain(a, .equal, right).latex : right.latex
            if letters.count == 1, let h = letters.first, h == "h" || h.hasPrefix("\\Delta"), b == tidy(right.replacing(h, with: .zero)) {
                return .incomplete(Mistake(.limit, "This is only so in the limit for $\(h)\\to0$. Write $\\lim_{\(h)\\to0}$ in front, or keep the \(Expr.variable(h).inline).", weight: 6), correction: correction)
            }
            if let found, found.mistake.weight >= 3 { return .wrong(found.mistake, correction: found.right.map { chain.exprs.count == 2 ? Chain(a, .equal, $0).latex : $0.latex } ?? correction) }
            return .wrong(Mistake(.notEqual, "Both sides differ by \(tidy(whole).inline), and that is never $0$ here.", weight: 4), correction: correction)
        }
        return nil
    }

    /// `x = \frac{c-b}{x}` for `ax+b = c`: the letter that the line is solved for stands on the right again.
    private func stillInside(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard chain.isEquation, chain.exprs.count == 2, let x = chain.exprs[0].name, chain.exprs[1].depends(on: x), let old = before.claim?.written.chain, old.isEquation, old.exprs.count == 2, old.variables.contains(x), old.variables.count > 1,
              !old.exprs.contains(where: { $0.usesCalculus || $0.hasUnknownFunction || $0.hasMatrix }), case let new = chain.exprs[1], !new.usesCalculus else { return nil }
        for a in old.variables.sorted() where a != x && !new.depends(on: a) {
            let value = new.replacing(x, with: .variable(a))
            guard algebra.form((old.exprs[0] - old.exprs[1]).replacing(x, with: value))?.isZero == true else { continue }
            return .wrong(Mistake(.substitution, "You solve for \(Expr.variable(x).inline), so it cannot stand on the right side. It should be \(Expr.variable(a).inline) there.", weight: 7), correction: Chain(chain.exprs[0], .equal, value).latex)
        }
        return nil
    }

    /// `y' = 1\cdot 1` for `y = (x+2)(x-3)`
    private func onlyFactors(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard case .apply(let name, 1, let arguments) = chain.exprs[0], arguments.count == 1, let x = arguments[0].name, case .product(let work) = chain.exprs[1], work.allSatisfy({ $0.variables.isEmpty }) else { return nil }
        let above = before.claim?.written.chain.flatMap { $0.solvedName == name ? $0.exprs[1] : nil }
        guard let body = before.scope.functions[name]?.body ?? before.scope.values[name] ?? above, case let factors = body.factors.filter({ $0.depends(on: x) }), factors.count > 1, factors.count == work.count else { return nil }
        var open = work.compactMap { algebra.form($0) }
        for factor in factors {
            guard let own = algebra.form(factor.differentiated(by: x)), let i = open.firstIndex(of: own) else { return nil }
            open.remove(at: i)
        }
        let right = tidy(body.differentiated(by: x)), shown = chain.sides[0]?.latex ?? "\(name)^{\\prime}"
        return .wrong(Mistake(.productRule, "Product rule: $(uv)^{\\prime}=u^{\\prime}v+uv^{\\prime}$. The derivative of a product is not the product of the derivatives.", weight: 8), correction: "\(shown)=\(right.latex)")
    }

    /// `E = 3.75\cdot 10^{4}` below `E = 375000`
    private func movedPoint(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard let name = chain.exprs[0].name, let new = chain.exprs.last, new.isScientific, let old = before.claim?.written.chain, old.isEquation, old.exprs[0].name == name, let last = old.exprs.last, last.variables.isEmpty,
              let a = algebra.form(last)?.constant, let b = algebra.form(new)?.constant, !a.isZero, let ratio = b.divided(by: a), ratio != .one, let places = (-30...30).first(where: { Rational(10).raised(to: $0) == ratio }), places != 0 else { return nil }
        let value = Expr(b)
        return .wrong(Mistake(.arithmetic, "Count how many places the point moves: \(new.inline) is \(value.inline).", weight: 6), correction: new.shifted(by: -places).map { Chain(chain.exprs[0], .equal, $0).latex })
    }

    /// `F = 5` below `F = ma = 2\cdot 3`
    private func openCalculation(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard chain.exprs.count == 2, let name = chain.exprs[0].name, before.claim?.line == line - 1, case let new = chain.exprs[1], new.variables.isEmpty, !new.hasPlusMinus, !new.hasMatrix,
              let formula = before.known.last(where: { $0.isEquation && $0.exprs.count == 2 && $0.exprs[0].name == name })?.exprs[1], !formula.variables.isEmpty,
              let work = before.known.last(where: { $0.isEquation && $0.exprs.count == 2 && $0.exprs[0] == formula })?.exprs[1], work.variables.isEmpty, work.steps > 0, work.rational == nil, !work.hasPlusMinus, !work.hasMatrix, !work.usesCalculus else { return nil }
        let isApproximate = chain.relations[0] == .approximately, verdict = identity.compare(work, new, isApproximate: isApproximate)
        if verdict.isEqual { return .correct() }
        guard case .different(let found?) = verdict else { return nil }
        let value = number(work), isRounded = isApproximate || new.hasDecimals
        return .wrong(found.mistake, correction: isRounded && value.isFinite ? "\(chain.exprs[0].latex)\\approx \(Difference.text(value))" : Chain(chain.exprs[0], .equal, tidy(work)).latex)
    }

    /// `v = \frac{12a}{b}` below `v = \frac{100a}{8b}`: only the numbers can have been worked out.
    private func sameLetters(_ chain: Chain, _ before: Derivation) -> Finding? {
        guard chain.exprs.count == 2, let name = chain.solvedName, let old = before.claim?.written.chain, old.solvedName == name, before.claim?.line == line - 1, case let (a, b) = (old.exprs[1], chain.exprs[1]), !b.variables.isEmpty, a.variables == b.variables, !a.usesCalculus, !b.usesCalculus,
              a.numbers > 1, b.numbers < 2, let p = algebra.form(a), let q = algebra.form(b), isPlain(p), isPlain(q), p.top.terms.count == 1, q.top.terms.count == 1, let c = algebra.form(a / b)?.constant, c != .one, c != Rational(-1),
              case .different(let found?) = identity.compare(a, b) else { return nil }
        var mistake = found.mistake
        mistake.weight = max(mistake.weight, 5)
        return .wrong(mistake, correction: Chain(chain.exprs[0], .equal, found.right ?? tidy(a)).latex)
    }
}

private extension Expr {
    /// Everything that stands below a fraction bar.
    var divisors: [Expr] {
        var all: [Expr] = []
        if case .quotient(_, let below) = self { all.append(below) }
        return all + children.flatMap(\.divisors)
    }

    /// `3.75\cdot 10^{4}`
    var isScientific: Bool {
        guard case .product(let all) = self, all.count == 2, all[0].rational != nil, case .power(let ten, let n) = all[1] else { return false }
        return ten == .number(10) && n.int != nil
    }

    func shifted(by places: Int) -> Expr? {
        guard case .product(let all) = self, all.count == 2, case .power(let ten, let n) = all[1], let n = n.int else { return nil }
        return .product([all[0], .power(ten, Expr(n + places))])
    }

    /// How many numbers stand in a product or fraction, apart from exponents.
    var numbers: Int {
        switch self {
        case .number, .decimal: return 1
        case .power(let base, _): return base.numbers
        default: return children.reduce(0) { $0 + $1.numbers }
        }
    }
}

extension Finding {
    /// Something is wrong, but nobody knows what.
    var isVague: Bool { if case .wrong(let mistake, _, _) = self { return mistake.kind == .differentSolution && mistake.weight < 2 } else { return false } }
    /// A derivative is wrong, and all that can be said is which rule it needs.
    var isVagueSlope: Bool { if case .wrong(let mistake, _, nil) = self { return [.derivative, .productRule, .quotientRule, .chainRule].contains(mistake.kind) && mistake.weight < 3 } else { return false } }
}
