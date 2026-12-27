import Foundation

/// What may stand behind the same `\lim` in the next line: the same function, the derivatives of l'Hôpital's rule, the terms that count, or values that were put in for a part.
/// `\lim_{x\to 0}(x^{2}+1)` below `\lim_{x\to 0}\frac{x^{2}+x}{x}` is none of them, although both are 1.
struct LimitReplacement {
    let algebra: Algebra
    let budget: Budget
    let x: String
    let to: Expr
    let side: Int

    func isUsual(_ old: Expr, _ new: Expr, depth: Int = 0) -> Bool {
        if !old.depends(on: x) || !new.depends(on: x) || isSame(old, new) { return true }
        guard depth < 4, budget.check(), !(depth == 0 && isHalfDone(old, new)) else { return false }
        return isInParts(old, new, depth) || isByDerivatives(old, new) || isByTerms(old, new) || isPutIn(old, new)
    }

    private func value(_ e: Expr) -> Expr? { e.depends(on: x) ? e.exactLimit(by: x, to: to, side: side, algebra) : e }
    private func isSame(_ a: Expr, _ b: Expr) -> Bool { a == b || Compare.values(a, b) != .different }
    private func finite(_ e: Expr) -> Expr? { value(e).flatMap { $0.isInfinite ? nil : $0 } }
    private func isFinite(_ e: Expr) -> Bool { finite(e) != nil }
    private func parts(_ e: Expr) -> (above: Expr, below: Expr) { if case .quotient(let p, let q) = e.unsigned.1 { return (e.unsigned.isNegative ? .negative(p) : p, q) } else { return (e, .one) } }

    /// `e^{\frac{\ln x}{x}}` and `e^{\frac{1}{x}}`, or one term or factor after the other
    private func isInParts(_ old: Expr, _ new: Expr, _ depth: Int) -> Bool {
        func all(_ a: [Expr], _ b: [Expr]) -> Bool {
            a.count > 1 && a.count == b.count && a.count < 7 && zip(a, b).allSatisfy { p, q in
                if isSame(p, q) { return true }
                guard let left = finite(p), let right = finite(q) else { return false }
                return Compare.values(left, right).isEqual && isUsual(p, q, depth: depth + 1)
            }
        }
        switch (old, new) {
        case (.sum(let a), .sum(let b)), (.product(let a), .product(let b)): return all(a, b)
        case (.negative(let a), .negative(let b)): return isUsual(a, b, depth: depth + 1)
        case (.quotient(let a, let p), .quotient(let b, let q)): return all([a, p], [b, q])
        case (.function(let f, let a), .function(let g, let b)): return f == g && isUsual(a, b, depth: depth + 1)
        case (.root(let a, let n), .root(let b, let m)) where n == m: return isUsual(a, b, depth: depth + 1)
        case (.power(let a, let n), .power(let b, let m)): return n == m && !n.depends(on: x) && isUsual(a, b, depth: depth + 1) || a == b && !a.depends(on: x) && isUsual(n, m, depth: depth + 1)
        default: return false
        }
    }

    // MARK: L'Hôpital's rule

    /// `\frac{\cos x}{1}` for `\frac{\sin x}{x}`, up to three times, and `\frac{1/x}{-1/x^{2}}` for `x\ln x`
    private func isByDerivatives(_ old: Expr, _ new: Expr) -> Bool {
        var fractions = [parts(old)]
        if case .product(let all) = old.unsigned.1, all.count < 5 {
            for i in all.indices {
                let rest = Expr.multiply(all.enumerated().filter { $0.offset != i }.map(\.element) + [Expr(old.unsigned.isNegative ? -1 : 1)])
                fractions += [(rest, algebra.form(.quotient(.one, all[i])).map(algebra.expr) ?? .quotient(.one, all[i]))]
            }
        }
        if let f = algebra.form(old) { fractions.append((algebra.expr(Fraction(f.top)), algebra.expr(Fraction(f.bottom)))) }
        for (p, q) in fractions where q.depends(on: x) && p.depends(on: x) {
            var (above, below) = (p, q)
            for _ in 0..<3 where budget.check() {
                if let a = value(above), let b = value(below), !(a.isZero && b.isZero || a.isInfinite && b.isInfinite) { break }
                (above, below) = (above.differentiated(by: x), below.differentiated(by: x))
                guard !above.isUndefined, !below.isUndefined, algebra.form(below)?.isZero != true else { break }
                let next = Expr.quotient(above, below)
                if isSame(next, new) || isByTerms(next, new) || isPutIn(next, new) { return true }
                // The next time it starts from what is left after cancelling.
                if let f = algebra.form(.quotient(above, below)), above.size(limit: 40) > 8 { (above, below) = (algebra.expr(Fraction(f.top)), algebra.expr(Fraction(f.bottom))) }
            }
        }
        return false
    }

    /// `\frac{2x}{x}` for `\frac{x^{2}-1}{x-1}`: one of the two derivatives is there, and the other one has a slip or was forgotten.
    private func isHalfDone(_ old: Expr, _ new: Expr) -> Bool {
        guard case .quotient(let p, let q) = old.unsigned.1, case .quotient(let r, let s) = new.unsigned.1, p.depends(on: x), q.depends(on: x) else { return false }
        let (above, below) = (p.differentiated(by: x), q.differentiated(by: x)), isAbove = isSame(above, r)
        guard isAbove != isSame(below, s), !isByTerms(old, new), case let (from, right, now) = isAbove ? (q, below, s) : (p, above, r), !isReplacement(right, now), !isPutIn(right, now) else { return false }
        return isSame(from, now) || DerivativeDiagnosis(algebra: algebra, budget: budget).slip(from, x, now) != nil
    }

    // MARK: The terms that count

    /// `\frac{3x^{2}}{x^{2}}` for `\frac{3x^{2}+x}{x^{2}+1}` far away, and `\frac{x}{x}` for `\frac{\sin x}{x}` near 0
    private func isByTerms(_ old: Expr, _ new: Expr) -> Bool {
        let (p, q) = parts(old), (r, s) = parts(new)
        if isReplacement(p, r) && isReplacement(q, s) || isReplacement(old, new) { return true }
        let above = shortened(p), below = shortened(q)
        guard above.count > 1 || below.count > 1 else { return false }
        return above.contains { a in below.contains { b in budget.check() && isSame(.quotient(a, b), new) } }
    }

    private func isReplacement(_ old: Expr, _ new: Expr) -> Bool {
        if isSame(old, new) { return true }
        guard let value = value(old) else { return false }
        if !new.depends(on: x) { return !value.isInfinite && !value.isZero && Compare.values(value, new).isEqual }
        // x^{3}+x is no way to write x^{2}+x near 0.
        guard value.isZero || value.isInfinite, !old.isRationalFunction || new.size(limit: 60) < old.size(limit: 60) else { return false }
        return self.value(.quotient(new, old)).map { algebra.isSameValue($0, .one) } ?? false
    }

    /// The expression without some of the terms that do not count
    private func shortened(_ e: Expr) -> [Expr] {
        switch e {
        case .sum(let all) where all.count < 7:
            let small = all.indices.filter { i in value(.quotient(all[i], e))?.isZero == true }
            guard !small.isEmpty, small.count < 5 else { return [e] }
            return (0..<(1 << small.count)).map { choice in
                let left = all.indices.filter { i in small.firstIndex(of: i).map { choice >> $0 & 1 == 0 } ?? true }
                return .total(left.map { all[$0] })
            }
        case .root(let a, let n): return shortened(a).map { .root($0, index: n) }
        case .power(let a, let n) where !n.depends(on: x): return shortened(a).map { .power($0, n) }
        case .negative(let a): return shortened(a).map(Expr.negative)
        case .product(let all) where all.count < 5:
            return Array(all.reduce([[]]) { sofar, next in
                let more = shortened(next)
                return Array(sofar.flatMap { before in more.map { before + [$0] } }.prefix(16))
            }.map(Expr.multiply))
        default: return [e]
        }
    }

    // MARK: Values for a part

    /// `\frac{\sin x}{x}` for `\frac{\sin x}{x}\cdot\frac{1}{\cos x}`: a factor that goes to a number other than 0, or a term with a limit
    private func isPutIn(_ old: Expr, _ new: Expr) -> Bool {
        func choices(_ all: [Expr], _ join: ([Expr]) -> Expr, _ isAllowed: (Expr) -> Bool) -> Bool {
            let known = all.indices.compactMap { i in all[i].depends(on: x) ? value(all[i]).flatMap { isAllowed($0) ? (i, $0) : nil } : nil }
            guard all.count > 1, !known.isEmpty, known.count < 6 else { return false }
            return (1..<(1 << known.count)).contains { choice in
                var parts = all
                for (k, (i, value)) in known.enumerated() where choice >> k & 1 == 1 { parts[i] = value }
                return budget.check() && isSame(join(parts), new)
            }
        }
        if case .sum(let all) = old { return choices(all, Expr.total) { !$0.isInfinite } }
        let (sign, plain) = old.unsigned, factors = plain.factors
        func signed(_ e: Expr) -> Expr { sign ? .negative(e) : e }
        if choices(factors, { signed(.multiply($0)) }, { !$0.isInfinite && !$0.isZero }) { return true }
        var above: [Expr] = [], below: [Expr] = []
        for factor in factors { if case .quotient(let p, let q) = factor { (above, below) = (above + p.factors, below + q.factors) } else { above.append(factor) } }
        return !below.isEmpty && choices(above + below, { signed(.quotient(.multiply(Array($0.prefix(above.count))), .multiply(Array($0.dropFirst(above.count))))) }, { !$0.isInfinite && !$0.isZero })
    }
}

extension Identity {
    /// Whether the next line only has the same value by chance: `\lim_{x\to 0}(x^{2}+1)` below `\lim_{x\to 0}\frac{x^{2}+x}{x}`
    func isChance(_ old: Expr, _ new: Expr) -> Bool {
        if old.hasLimit, new.hasLimit, let a = old.insideLimits, let b = new.insideLimits, a.x == b.x, a.to == b.to, a.side * b.side >= 0, !a.body.usesCalculus, !b.body.usesCalculus, !a.body.hasUnknownFunction, !b.body.hasUnknownFunction {
            return !LimitReplacement(algebra: algebra, budget: budget, x: a.x, to: a.to, side: a.side).isUsual(a.body, b.body) && !isCutShort
        }
        if let a = old.insideIntegrals, let b = new.insideIntegrals, a.x == b.x, a.from == b.from, a.to == b.to, !a.body.usesCalculus, !b.body.usesCalculus, !a.body.hasUnknownFunction, !b.body.hasUnknownFunction {
            return !IntegralReplacement(algebra: algebra, budget: budget, x: a.x, from: a.from, to: a.to).isUsual(a.body, b.body) && !isCutShort
        }
        return false
    }

    /// No usual way was found because there was no time to look for one.
    private var isCutShort: Bool { budget.isSpent || Deadline.isOver }
}

extension Judge {
    /// `A = \int_{0}^{1}2x\,dx = \int_{0}^{1}1\,dx = 1`, on one line or on two: the result is right, but one step is not.
    mutating func byChance(_ all: Line, below start: Derivation) -> Finding? {
        func isInside(_ e: Expr) -> Bool { e.hasLimit || e.contains(where: \.hasBounds) }
        for chain in all.steps.compactMap(\.claim.chain) where chain.relations.allSatisfy(\.claimsEquality) && chain.exprs.contains(where: isInside) {
            var links = Array(zip(chain.exprs, chain.exprs.dropFirst()))
            if chain.sides.count == chain.exprs.count, chain.exprs.count > 1, start.sides.first == chain.exprs[0], let old = start.lastExpr { links.insert((old, chain.exprs[1]), at: 0) }
            for (a, b) in links where isInside(a) && isInside(b) && Compare.values(a, b).isEqual && identity.isChance(a, b) {
                switch identity.compare(a, b) {
                case .unknown: return .silent
                case .different(let found?):
                    if state.claim?.line == line { state.claim?.fault = line }
                    return .wrong(found.mistake, correction: found.correction)
                default: continue
                }
            }
        }
        return nil
    }
}

extension Expr {
    /// `3f(x)+g(x)` for `3\lim f(x)+\lim g(x)`, if all of them go to the same place.
    var insideLimits: (body: Expr, x: String, to: Expr, side: Int)? {
        var place: (x: String, to: Expr, side: Int)?, isSame = true
        let body = map { node -> Expr in
            guard case .limit(let a, let x, let to, let side) = node else { return node }
            if let place { isSame = isSame && place.x == x && place.to == to && place.side == side } else { place = (x, to, side) }
            return a
        }
        guard isSame, let place, !body.hasLimit else { return nil }
        return (body, place.x, place.to, place.side)
    }
}
