import Foundation

/// Slips next to an identity that was used rightly: `2\sin^{2}x = 2-\cos^{2}x`, `\sin 2x+\sin x = 2\sin x\cos x-\sin x`.
struct IdentitySlips {
    let algebra: Algebra
    let budget: Budget

    func explain(_ old: Expr, _ new: Expr) -> Diagnosis? {
        guard old.hasTrigonometry, new.hasTrigonometry, !old.usesCalculus, !new.usesCalculus, old.size(limit: 60) < 60, new.size(limit: 60) < 60 else { return nil }
        if let found = withoutSquares(old, new) { return found }
        let terms = old.terms
        func isWritten(_ e: Expr) -> Bool { budget.check() && Compare.values(e, new) == .equal }
        for (i, term) in terms.enumerated() where term.hasTrigonometry {
            func line(_ all: [Expr]) -> Expr { .total(Array(terms[..<i]) + all + Array(terms[(i + 1)...])) }
            if terms.count > 1, isWritten(line([term.negated])) { return Diagnosis(mistake: Mistake(.wrongSign, "Check the sign of \(term.unsigned.1.inline).", weight: 5)) }
            let (isNegative, size) = term.unsigned, factors = size.factors
            for (k, factor) in factors.enumerated() {
                let front = Expr.times(factors.indices.filter { $0 != k }.map { factors[$0] }), c = isNegative ? front.negated : front
                for (a, b) in Self.splits(factor) {
                    // \cos 2x = 2\cos^{2}x
                    for (kept, lost) in [(a, b), (b, a)] where lost.unsigned.1.isOne && isWritten(line([.multiply([c, kept])])) {
                        return Diagnosis(mistake: Mistake(.missingTerm, "The \(lost.inline) is missing: $\(factor.latex)=\(Expr.sum([a, b]).latex)$.", weight: 6), right: line([.multiply([c, a]), .multiply([c, b])]))
                    }
                    guard c != .one, isWritten(line([.multiply([c, a]), b])) || isWritten(line([a, .multiply([c, b])])) else { continue }
                    let whole = c == .minusOne ? Expr.negative(.sum([a, b])) : .product([c, .sum([a, b])]), start = c == .minusOne ? "The minus" : "The factor \(c.inline)"
                    return Diagnosis(mistake: Mistake(.partialDistribution, "\(start) belongs to every term: $\(term.latex)=\(whole.latex)$.", weight: 6), right: line([.multiply([c, a]), .multiply([c, b])]))
                }
            }
            if let found = doubled(term, new, { isWritten(line([$0])) }) { return Diagnosis(mistake: found.mistake, right: found.right.map { line([$0]) }) }
        }
        return nil
    }

    /// `\frac{1}{\cos^{2}x}-1 = \tan x` and `1-\sin x = \cos x`, which can also be equations.
    private func withoutSquares(_ old: Expr, _ new: Expr) -> Diagnosis? {
        guard new.terms.count == 1, budget.check() else { return nil }
        let square = Expr.power(new.unsigned.1, .two), size = algebra.form(square).map(algebra.expr) ?? square
        if Compare.values(square, old) == .equal { return Diagnosis(mistake: Mistake(.trigIdentity, "The square is missing: \(old.size(limit: 30) < 24 ? old.inline : "the line above") is \(size.inline).", weight: 5), right: size, isExplained: false) }
        guard old.terms.count == 2, !old.contains(where: { if case .power(.function, _) = $0 { return true } else { return false } }) else { return nil }
        let squares = old.map { node in if case .function(let name, _) = node, name.isTrigonometric { return .power(node, .two) } else { return node } }
        // \sin^{2} 45^{\circ}+\sin^{2} 45^{\circ} = \sin^{2} 90^{\circ} is a coincidence.
        guard Set(old.terms.compactMap { if case .function(let name, _) = $0.unsigned.1 { return name } else { return nil } }).count == old.functions.count, old.functions.count == old.terms.filter({ $0.rational == nil }).count else { return nil }
        guard Compare.values(squares, square) == .equal else { return nil }
        return Diagnosis(mistake: Mistake(.trigIdentity, "That only works with squares: $\(squares.latex)=\(square.latex)$.", weight: 5), isExplained: false)
    }

    /// `6\sin x\cos x = 2\sin 2x` and `3\sin 2x = 3\sin x\cos x`
    private func doubled(_ term: Expr, _ new: Expr, _ isWritten: (Expr) -> Bool) -> Diagnosis? {
        let factors = term.unsigned.1.factors
        for case .function(.sin, let u) in factors {
            let isOpen = factors.contains(.function(.cos, u)), half = Self.half(u)
            let short: Expr, long: Expr
            if isOpen { (short, long) = (.function(.sin, algebra.neat(.multiply([2, u]))), .product([2, .function(.sin, u), .function(.cos, u)])) }
            else if let half { (short, long) = (term, .product([2, .function(.sin, half), .function(.cos, half)])) } else { continue }
            let from = isOpen ? long : .function(.sin, u), to = isOpen ? short : long
            guard let unit = algebra.form(to), let value = algebra.form(term) else { continue }
            for written in new.terms {
                guard let f = algebra.form(written), let c = try? algebra.divide(f, unit), c.constant != nil, isWritten(written) else { continue }
                guard let k = try? algebra.divide(value, algebra.form(from) ?? unit), let right = try? algebra.multiply(k, unit) else { continue }
                let correct = algebra.expr(right)
                return Diagnosis(mistake: Mistake(.trigIdentity, "\(from.inline) is \(to.inline), so \(term.inline) is \(correct.inline).", weight: 5), right: correct)
            }
        }
        return nil
    }

    /// `1` and `-\cos^{2}x` for `\sin^{2}x`: the two terms that a function can be written with.
    private static func splits(_ e: Expr) -> [(Expr, Expr)] {
        func square(_ name: MathFunction, _ u: Expr) -> Expr { .power(.function(name, u), .two) }
        switch e {
        case .power(.function(.sin, let u), .two): return [(.one, .negative(square(.cos, u)))]
        case .power(.function(.cos, let u), .two): return [(.one, .negative(square(.sin, u)))]
        case .power(.function(.tan, let u), .two): return [(square(.sec, u), .minusOne)]
        case .function(.cos, let u):
            guard let half = half(u) else { return [] }
            let (s, c) = (square(.sin, half), square(.cos, half))
            return [(c, .negative(s)), (.product([2, c]), .minusOne), (.one, .negative(.product([2, s])))]
        default: return []
        }
    }

    /// `x` for `2x`, `2t` for `4t`
    private static func half(_ u: Expr) -> Expr? {
        guard case .product(let all) = u, let c = all.first?.int, c % 2 == 0, c != 0 else { return nil }
        return .times((c == 2 ? [] : [Expr(c / 2)]) + all.dropFirst())
    }
}

extension EquationDiagnosis {
    /// `\tan x = \frac{3}{4}` for `3\cos x+4\sin x = 0`, `\tan^{2}x = \frac{1}{3}` for `\sin^{2}x = 3\cos^{2}x`
    func tangent(_ search: Search) {
        var tangent: Expr?
        search.open?.exprs.forEach { $0.visit { if case .function(.tan, _) = $0 { tangent = $0 } } }
        guard case .function(.tan, let u)? = tangent, let tangent, let new = search.open, !search.left.contains(where: { $0 == tangent }), !search.right.contains(where: { $0 == tangent }) else { return }
        let sine = Expr.function(.sin, u), cosine = Expr.function(.cos, u)
        var degree: Int?
        /// `4\tan x+3` for `3\cos x+4\sin x`
        func divided(_ side: Expr) -> Expr? {
            var terms: [Expr] = []
            for term in side.terms where !term.isZero {
                var rest: [Expr] = [], n = 0
                for factor in term.unsigned.1.factors {
                    var (base, m) = (factor, 1)
                    if case .power(let a, let k) = factor, let k = k.int, k > 0 { (base, m) = (a, k) }
                    if base == sine || base == cosine { n += m } else { rest.append(factor) }
                    if base == sine { rest.append(.raise(tangent, Expr(m))) }
                }
                guard n > 0, degree ?? n == n else { return nil }
                degree = n
                terms.append(term.unsigned.isNegative ? .negative(.times(rest)) : .times(rest))
            }
            return .total(terms)
        }
        guard let l = divided(search.left), let r = divided(search.right), let degree, matches(l, r, search) == nil else { return }
        let right: Chain?
        if new.exprs[0] == tangent, let path = Isolation(l.map { $0 == tangent ? .variable("t") : $0 }, r.map { $0 == tangent ? .variable("t") : $0 }, for: "t", algebra), let value = path.rights.last { right = Chain(tangent, .equal, algebra.solved(value)) } else { right = shaped((l, r), search) }
        search.note(Mistake(.wrongInverse, "Divide both sides by \(Expr.raise(cosine, Expr(degree)).inline) first: that gives \(Self.equation(l, r)).", weight: 5), 2, right)
    }

    /// `3x-1 = \pm 4` for `|3x-1| = 5`
    func openedBars(_ search: Search) {
        guard let new = search.open else { return }
        // |x+3| = 5 \to |x| = 2
        for (l, r, other) in [(search.left, search.right, new), (search.right, search.left, new)] {
            guard case .function(.abs, let u) = l, u.terms.count > 1, case .function(.abs, let w)? = other.exprs.first, let t = u.terms.first(where: { form(u - $0) == form(w) }) else { continue }
            let (isNegative, size) = t.unsigned
            guard [r - t, r + t].contains(where: { form($0) == form(other.exprs[1]) }) else { continue }
            search.note(Mistake(.absoluteValue, "The bars hold \(u.inline) together, so \(size.inline) cannot be \(isNegative ? "added" : "subtracted") yet. Take the bars away first: there are two cases.", weight: 7), 3, nil)
        }
        guard new.exprs[1].hasPlusMinus else { return }
        for (l, r) in [(search.left, search.right), (search.right, search.left)] {
            guard case .function(.abs, let u) = l, let inside = form(u), form(new.exprs[0]) == inside, !r.isZero else { continue }
            let right = Chain(new.exprs[0], .equal, .product([.plusMinus, r]))
            search.note(Mistake(.absoluteValue, "The absolute value is \(r.inline), so what stands between the bars is \(Expr.product([.plusMinus, r]).inline).", weight: 5), 2, right)
        }
    }

    /// `\frac{\sin x}{\cos x}-\sin x = 0` for `\tan x = 2\sin x`: a number in front of a function was lost or changed.
    func copiedFactor(_ search: Search) {
        guard search.score < 5, let new = search.open, search.left.hasTrigonometry || search.right.hasTrigonometry else { return }
        let written = new.exprs.flatMap(\.terms).map(\.unsigned.1).filter { !$0.variables.isEmpty }
        for (side, other) in [(search.left, search.right), (search.right, search.left)] {
            let terms = side.terms
            for (i, term) in terms.enumerated() where !term.variables.isEmpty {
                for w in written {
                    guard budget.check(), let q = factor(from: term.unsigned.1, to: w), !q.isOne, !q.isNegative else { continue }
                    let wrong = Expr.total(terms.indices.map { $0 == i ? algebra.neat(.multiply([Expr(q), term])) : terms[$0] })
                    guard let ratio = Self.ratio(wrong, other, new.exprs[0], new.exprs[1]), abs(abs(ratio) - 1) < 1e-9 else { continue }
                    search.note(Mistake(.coefficient, "The line above has \(term.unsigned.1.inline), not \(w.inline).", weight: 5), 2, nil)
                }
            }
        }
    }
}
