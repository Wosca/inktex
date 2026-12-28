import Foundation

/// The part of an expression in which a step went wrong. Everything around it is the same on both lines.
struct Part {
    let old: Expr
    let new: Expr
    /// Puts something else in its place on the old line, or on the new one.
    let rebuild: (Expr) -> Expr
    let repair: (Expr) -> Expr

    init(old: Expr, new: Expr, repair: @escaping (Expr) -> Expr, rebuild: @escaping (Expr) -> Expr) {
        (self.old, self.new, self.repair, self.rebuild) = (old, new, repair, rebuild)
    }

    /// Both lines have the same around it.
    init(old: Expr, new: Expr, rebuild: @escaping (Expr) -> Expr) { self.init(old: old, new: new, repair: rebuild, rebuild: rebuild) }
}

/// Compares what stands in the same place: in `\frac{1+2}{5-1} = \frac{3}{3}` the numerator is right, so the slip is in `5-1`.
struct Locator {
    let algebra: Algebra
    let budget: Budget

    func part(_ old: Expr, _ new: Expr) -> Part { descend(old, new, 0) }

    private func descend(_ old: Expr, _ new: Expr, _ depth: Int) -> Part {
        let whole = Part(old: old, new: new) { $0 }
        guard depth < 12, budget.check(), let step = step(old, new) else { return whole }
        let inner = descend(step.old, step.new, depth + 1)
        // A lone number or letter is no calculation that could go wrong.
        if inner.old.unsigned.1.children.isEmpty { return whole }
        // Without its minus alone a part would be quoted with the wrong value.
        if case .negative(let a) = old, inner.old == a { return whole }
        return Part(old: inner.old, new: inner.new, repair: { step.repair(inner.repair($0)) }) { step.rebuild(inner.rebuild($0)) }
    }

    private func isSame(_ a: Expr, _ b: Expr) -> Bool {
        if a == b { return true }
        if let p = algebra.form(a), let q = algebra.form(b), p == q { return true }
        return (a.hasDecimals || b.hasDecimals) && Compare.values(a, b).isEqual
    }

    private func step(_ old: Expr, _ new: Expr) -> Part? {
        switch (old, new) {
        case (.sum, _): return rest(flat(old), flat(new), Expr.total) { all, i, new in .add(all[..<i] + [new] + all[i...]) }
        case (.quotient(let a, let b), .quotient(let p, let q)):
            if isSame(b, q) { return Part(old: a, new: p, repair: { .quotient($0, q) }) { .quotient($0, b) } }
            // 1:\frac{1}{4} = \frac{1}{4} is no slip in \frac{1}{4}.
            if case .quotient = b { return nil }
            return isSame(a, p) ? Part(old: b, new: q, repair: { .quotient(p, $0) }) { .quotient(a, $0) } : nil
        // a:\frac{b}{c} = a\cdot\frac{c}{b}: the second fraction is turned over already.
        case (.quotient(let a, .quotient(let r, let s)), .product(let all)):
            guard let i = all.firstIndex(where: { isSame($0, .quotient(s, r)) }) else { return nil }
            var rest = all
            rest.remove(at: i)
            return Part(old: a, new: .times(rest)) { .product([$0, .quotient(s, r)]) }
        case (.power(let a, let n), .power(let b, let m)):
            if n == m { return Part(old: a, new: b) { .power($0, n) } }
            // e^{\ln 3} = e^{3} is no slip in \ln 3, and in x^{-\frac{1}{2}} nothing is left to work out.
            return a == b && !n.hasLogarithm && !(n.rational != nil && algebra.form(n).map(algebra.expr) == n) ? Part(old: n, new: m) { .power(a, $0) } : nil
        case (.root(let a, let n), .root(let b, let m)): return n == m ? Part(old: a, new: b) { .root($0, index: n) } : nil
        case (.function(let f, let a), .function(let g, let b)): return f == g ? Part(old: a, new: b) { .function(f, $0) } : nil
        case (.log(let p, let a), .log(let q, let b)): return p == q ? Part(old: a, new: b) { .log(base: p, $0) } : nil
        case (.degrees(let a), .degrees(let b)): return Part(old: a, new: b) { .degrees($0) }
        default: break
        }
        let (isNegative, a) = old.unsigned, (isMinus, b) = new.unsigned
        if case .product(let all) = a {
            // \frac{1}{3}\pi\cdot 9\cdot 4 is not worked out yet.
            let isLoose = b.hasLooseFactors
            guard let part = rest(all, b.factors, Expr.times, { all, i, new in
                let factors = all[..<i] + [new] + all[i...]
                // \frac{4}{\sqrt{x}}, not 4\frac{1}{\sqrt{x}}
                if case .quotient(let above, let below) = new, above.isOne, !below.variables.isEmpty, factors.filter(\.isFractional).count == 1 { return .quotient(.multiply(Array(all[..<i]) + Array(all[i...])), below) }
                if isLoose, factors.allSatisfy({ $0.terms.count == 1 && !$0.unsigned.isNegative && !$0.isOne }) { return .product(factors.flatMap(\.factors)) }
                return factors[0] == .plusMinus || factors.allSatisfy { $0.rational != nil } ? .product(Array(factors)) : .multiply(Array(factors))
            }), !splitsPowers(all, part.old.factors) else { return nil }
            if isNegative == isMinus { return isNegative ? Part(old: part.old, new: part.new, repair: { .negative(part.repair($0)) }) { .negative(part.rebuild($0)) } : part }
            return Part(old: isNegative ? .negative(part.old) : part.old, new: isMinus ? .negative(part.new) : part.new, repair: part.repair, rebuild: part.rebuild)
        }
        return isNegative && isMinus ? Part(old: a, new: b) { .negative($0) } : nil
    }

    /// The exponents in `2x^{2}\cdot 3x = 6x^{2}` belong together, though both lines have an `x^{2}`.
    private func splitsPowers(_ all: [Expr], _ left: [Expr]) -> Bool {
        func bases(_ factors: [Expr]) -> [Expr] {
            factors.map(\.unsigned.1).compactMap { factor in
                switch factor {
                case .power(let a, _), .root(let a, _): return a
                case .function: return factor
                default: return factor.name == nil ? nil : factor
                }
            }
        }
        let whole = bases(all), some = bases(left)
        return some.contains { x in some.filter { $0 == x }.count < whole.filter { $0 == x }.count }
    }

    private func flat(_ e: Expr) -> [Expr] { if case .sum(let all) = e { return all.flatMap(flat) } else { return [e] } }

    /// Strikes out what both have. `nil` if that is nothing, or everything of one of them.
    private func rest(_ old: [Expr], _ new: [Expr], _ join: ([Expr]) -> Expr, _ insert: @escaping ([Expr], Int, Expr) -> Expr) -> Part? {
        guard old.count > 1, old.count <= 12, new.count <= 12 else { return nil }
        var left = Array(old.indices), wrong: [Int] = []
        for (k, e) in new.enumerated() {
            guard budget.check() else { return nil }
            if let i = left.firstIndex(where: { old[$0] == e }) ?? left.firstIndex(where: { isSame(old[$0], e) }) { left.remove(at: i) } else { wrong.append(k) }
        }
        guard let first = left.first, !wrong.isEmpty, left.count < old.count else { return nil }
        let kept = old.indices.filter { !left.contains($0) }, place = kept.filter { $0 < first }.count, others = kept.map { old[$0] }
        let right = new.indices.filter { !wrong.contains($0) }, spot = right.filter { $0 < wrong[0] }.count
        return Part(old: join(left.map { old[$0] }), new: join(wrong.map { new[$0] }), repair: { insert(right.map { new[$0] }, spot, $0) }) { insert(others, place, $0) }
    }
}
