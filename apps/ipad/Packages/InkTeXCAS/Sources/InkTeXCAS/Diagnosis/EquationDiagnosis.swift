import Foundation

/// Explains why an equation or inequality does not follow from the one above.
struct EquationDiagnosis {
    let algebra: Algebra
    let solver: Solver
    let budget: Budget

    /// What the student wrote, in a form that is quick to compare with.
    enum Target {
        case relation(Chain)
        /// `x = 2, x = 3`, `x = \pm 2`
        case values(String, [Expr])

        /// `x = 3` as a list of one value
        var asValues: Target {
            if case .relation(let chain) = self, let name = chain.solvedName, let value = chain.right?.expr { return .values(name, [value]) }
            return self
        }
    }

    struct Found {
        var mistake: Mistake
        /// The same step done right.
        var right: Chain?
    }

    private typealias Report = (_ left: Expr, _ right: Expr, _ correct: (Expr, Expr)?, _ mistake: Mistake) -> Void

    func explain(_ old: Chain, _ target: Target) -> Found? {
        guard old.sides.count == 2, let left = old.left?.expr, let right = old.right?.expr, let relation = old.relations.first else { return nil }
        var best: Found?, score = Int.min
        let likeness: ExpressionDiagnosis.Likeness? = { if case .relation(let new) = target, new.solvedName == nil { return .init(new.exprs, algebra) } else { return nil } }()
        let isSingle = left.variables.union(right.variables).count == 1
        func matches(_ l: Expr, _ r: Expr) -> Bool {
            switch target {
            case .relation(let new):
                if let name = new.solvedName, let value = new.right?.expr, relation.claimsEquality { return holds(l, r, name, [value]) }
                guard let ratio = Self.ratio(l, r, new.exprs[0], new.exprs[1]) else { return false }
                return !relation.isInequality || (ratio > 0 ? relation : relation.flipped) == new.relations[0]
            case .values(let name, let all): return holds(l, r, name, all)
            }
        }
        func report(_ l: Expr, _ r: Expr, _ correct: (Expr, Expr)?, _ mistake: Mistake) {
            guard mistake.weight + 2 > score, budget.check(), !(l == left && r == right), matches(l, r) else { return }
            let total = mistake.weight + (likeness?.bonus([l, r]) ?? 0)
            guard total > score else { return }
            score = total
            best = Found(mistake: mistake, right: correct.map { Chain(tidy($0.0), relation, tidy($0.1)) })
        }
        // The whole step
        steps(left, right) { report($0, $1, $2, $3) }
        steps(right, left) { report($1, $0, $2.map { ($0.1, $0.0) }, $3) }
        if isSingle { solutions(left, right, target) { found in if found.mistake.weight > score { (best, score) = (found, found.mistake.weight) } } }
        // A slip in rewriting one side
        if best.map({ $0.mistake.weight >= 5 }) != true {
            let slips = Slips(algebra: algebra)
            for (side, other, isLeft) in [(left, right, true), (right, left, false)] where !side.children.isEmpty {
                slips.visit(side, isWanted: budget.check) { wrong, correct, mistake in
                    let pair = correct.map { isLeft ? ($0, other) : (other, $0) }
                    isLeft ? report(wrong, other, pair, mistake) : report(other, wrong, pair, mistake)
                }
            }
        }
        if best.map({ $0.mistake.weight >= 3 }) != true, let slip = factoring(left, right, target) ?? arithmetic(left, right, target) { best = slip }
        return best
    }

    private func tidy(_ e: Expr) -> Expr { algebra.form(e).map(algebra.expr) ?? e }

    static func equation(_ a: Expr, _ b: Expr) -> String { "$\(a.latex)=\(b.latex)$" }

    /// Whether values solve an equation that is not true for everything.
    private func holds(_ l: Expr, _ r: Expr, _ name: String, _ values: [Expr]) -> Bool {
        guard l.depends(on: name) || r.depends(on: name) else { return false }
        for value in values {
            for sign in value.hasPlusMinus ? [1, -1] : [1] {
                let v = value.withSign(sign), (a, b) = (l.replacing(name, with: v), r.replacing(name, with: v))
                if a == b { continue }
                let result = Compare.values(a, b)
                guard result == .equal || result == .equalAfterRounding && value.hasDecimals else { return false }
            }
        }
        // `x = x` fits every value.
        return Compare.values(l, r) != .equal
    }

    /// The constant `c` in `l' - r' = c(l - r)`.
    static func ratio(_ l: Expr, _ r: Expr, _ m: Expr, _ s: Expr) -> Double? {
        let names = [l, r, m, s].variables
        guard !names.isEmpty else { return nil }
        var found: Double?, seen = 0
        for region in [Env.Region.near, .both] {
            var env = Env.sample(names, in: region)
            let p = l.lanes(&env) + -r.lanes(&env)
            guard !all(p.v .== 0) else { return nil }
            let q = m.lanes(&env) + -s.lanes(&env)
            for i in 0..<8 where p.v[i].isFinite && q.v[i].isFinite && abs(p.v[i]) > p.e[i] * 1e3 + 1e-7 {
                let value = q.v[i] / p.v[i]
                if let found {
                    guard abs(value - found) <= 1e-8 * abs(found) + 100 * (q.e[i] + abs(value) * p.e[i]) / abs(p.v[i]) else { return nil }
                } else {
                    guard abs(value) > 1e-9 else { return nil }
                    found = value
                }
                seen += 1
            }
            if seen >= 6 { return found }
        }
        return nil
    }

    // MARK: Slips in one step

    /// `left` is the side that something was done to.
    private func steps(_ left: Expr, _ right: Expr, _ report: Report) {
        let terms = left.terms, others = right.terms
        // Moving a term
        if terms.count > 1 || others.count >= 1, !(terms.count == 1 && left.isZero) {
            for i in terms.indices where !terms[i].isZero {
                let t = terms[i], rest = Expr.total(terms.indices.filter { $0 != i }.map { terms[$0] }), size = t.unsigned.1
                guard terms.count > 1 || !right.isZero else { continue }
                let correct = (rest, right - t)
                report(rest, .sum(right.terms + [t]), correct, Mistake(.signOnMoving, "The sign of \(size.inline) changes when it moves to the other side.", weight: terms.count > 1 ? 7 : 3))
                if terms.count > 1 {
                    let how = t.unsigned.isNegative ? "add \(size.inline) on" : "subtract \(size.inline) from"
                    report(rest, right, correct, Mistake(.oneSided, "\(size.inline) is gone on one side only. Do the same on both sides: \(how) both.", weight: 6))
                }
                // x+3 = 7 \to x = 7\cdot 3
                if terms.count == 2, size.rational != nil {
                    let hint = "\(size.inline) is \(t.unsigned.isNegative ? "subtracted" : "added") here, so undo it by \(t.unsigned.isNegative ? "adding" : "subtracting"), not by "
                    report(rest, .quotient(right, size), correct, Mistake(.wrongInverse, hint + "dividing.", weight: 5))
                    report(rest, .product([size, right]), correct, Mistake(.wrongInverse, hint + "multiplying.", weight: 5))
                }
            }
            // Two terms moved with one wrong sign
            if terms.count > 2 {
                for i in terms.indices {
                    for j in terms.indices where j != i {
                        let rest = Expr.total(terms.indices.filter { $0 != i && $0 != j }.map { terms[$0] })
                        report(rest, .sum(right.terms + [terms[i], terms[j].negated]), (rest, right - terms[i] - terms[j]), Mistake(.signOnMoving, "The sign of \(terms[i].unsigned.1.inline) changes when it moves to the other side.", weight: 5))
                    }
                }
            }
            // A term from each side
            for t in terms where terms.count > 1 {
                for s in others where !s.isZero {
                    let l = (left - t) - s, r = right - s - t
                    report((left - t) + s, r, (l, r), Mistake(.signOnMoving, "The sign of \(s.unsigned.1.inline) changes when it moves to the other side.", weight: 5))
                    report(l, right - s + t, (l, r), Mistake(.signOnMoving, "The sign of \(t.unsigned.1.inline) changes when it moves to the other side.", weight: 5))
                }
            }
        }

        // c\cdot u = r
        let (coefficient, unknown) = split(left)
        if let c = coefficient, !c.isOne || left.unsigned.isNegative {
            let correct = (unknown, Expr.quotient(right, c)), size = c.unsigned.1
            if size.isOne {
                report(unknown, right, correct, Mistake(.wrongSign, "The minus in front of \(unknown.inline) has to go to the other side as well.", weight: 6))
            } else if !(c.rational.map { !$0.isInteger } ?? false) {
                let hint = "\(unknown.inline) is multiplied by \(c.inline), so divide both sides by \(c.inline)"
                report(unknown, right - c, correct, Mistake(.wrongInverse, hint + ". Do not subtract it.", weight: 6))
                report(unknown, right + c, correct, Mistake(.wrongInverse, hint + ". Do not move it over by adding.", weight: 5))
                report(unknown, .product([c, right]), correct, Mistake(.wrongInverse, hint + ". Do not multiply again.", weight: 6))
                report(unknown, .quotient(c, right), correct, Mistake(.wrongInverse, hint + ": \(right.inline) goes above and \(c.inline) below.", weight: 6))
                report(unknown, right, correct, Mistake(.oneSided, "Only one side was divided by \(c.inline). Divide both sides.", weight: 6))
                report(unknown, .negative(.quotient(right, c)), correct, Mistake(.wrongSign, "Check the sign when you divide by \(c.inline).", weight: 6))
                for i in others.indices where others.count > 1 {
                    report(unknown, .sum(others.indices.map { $0 == i ? others[$0] : .quotient(others[$0], c) }), correct, Mistake(.partOfSideDivided, "Divide every term by \(c.inline), also \(others[i].unsigned.1.inline).", weight: 6))
                }
            }
        }
        // u/d = r
        if case .quotient(let u, let d) = left.unsigned.1, !u.isOne {
            let top = left.unsigned.isNegative ? Expr.negative(u) : u, correct = (top, Expr.product([d, right]))
            let hint = "\(u.inline) is divided by \(d.inline), so multiply both sides by \(d.inline)"
            report(top, .quotient(right, d), correct, Mistake(.wrongInverse, hint + ". Do not divide again.", weight: 6))
            report(top, right - d, correct, Mistake(.wrongInverse, hint + ". Do not subtract it.", weight: 5))
            report(top, right + d, correct, Mistake(.wrongInverse, hint + ". Do not add it.", weight: 5))
            report(top, right, correct, Mistake(.oneSided, "The denominator \(d.inline) is gone on one side only. Multiply both sides by it.", weight: 6))
            for i in others.indices where others.count > 1 {
                report(top, .sum(others.indices.map { $0 == i ? others[$0] : .multiply([d, others[$0]]) }), correct, Mistake(.clearedOneTerm, "Multiply every term by \(d.inline), also \(others[i].unsigned.1.inline).", weight: 6))
            }
            // \frac{a}{b} = \frac{c}{d}
            if case .quotient(let r, let s) = right.unsigned.1 {
                let sign = right.unsigned.isNegative != left.unsigned.isNegative
                func signed(_ e: Expr) -> Expr { sign ? .negative(e) : e }
                let cross = (u * s, signed(d * r)), hint = "Multiply crosswise: $\\frac{a}{b}=\\frac{c}{d}$ gives $ad=bc$, here \(Self.equation(tidy(cross.0), tidy(cross.1)))."
                report(u * r, signed(d * s), cross, Mistake(.crossMultiplication, hint, weight: 6))
                report(u * d, signed(r * s), cross, Mistake(.crossMultiplication, hint, weight: 6))
                report(u, signed(r), cross, Mistake(.crossMultiplication, hint + " Comparing the numerators only works for equal denominators.", weight: 5))
                if sign { report(u * s, d * r, cross, Mistake(.wrongSign, "The minus sign got lost when you multiplied crosswise.", weight: 6)) }
            }
        }
        // a/x = r
        if case .quotient(let u, let d) = left.unsigned.1, !d.variables.isEmpty, u.variables.isEmpty {
            let top = left.unsigned.isNegative ? Expr.negative(u) : u, correct = (d, Expr.quotient(top, right))
            report(d, .product([top, right]), correct, Mistake(.wrongInverse, "Multiply both sides by \(d.inline) first, then divide by \(right.inline).", weight: 6))
            report(d, .quotient(right, top), correct, Mistake(.wrongInverse, "The fraction is upside down: \(d.inline) is \(correct.1.inline).", weight: 6))
        }

        // Every term times or over something, but one was forgotten
        if terms.count > 1 {
            var divisors: [Expr] = []
            for term in terms + others {
                if let c = split(term).0?.unsigned.1, !c.isOne, c.rational?.isInteger == true, !divisors.contains(c) { divisors.append(c) }
            }
            for c in divisors.prefix(4) {
                let over = { (e: Expr) in Expr.quotient(e, c) }
                let correct = (Expr.sum(terms.map { tidy(over($0)) }), over(right))
                for i in terms.indices {
                    report(.sum(terms.indices.map { $0 == i ? terms[$0] : over(terms[$0]) }), over(right), correct, Mistake(.partOfSideDivided, "Divide every term by \(c.inline), also \(terms[i].unsigned.1.inline).", weight: 6))
                }
                report(.sum(terms.map(over)), right, correct, Mistake(.oneSided, "Only one side was divided by \(c.inline). Divide both sides.", weight: 6))
                if others.count > 1 { for i in others.indices { report(.sum(terms.map(over)), .sum(others.indices.map { $0 == i ? others[$0] : over(others[$0]) }), correct, Mistake(.partOfSideDivided, "Divide every term by \(c.inline), also \(others[i].unsigned.1.inline).", weight: 6)) } }
            }
        }
        let bottoms = (terms + others).compactMap { term -> Expr? in
            if case .quotient(_, let d) = term.unsigned.1 { return d }
            return term.unsigned.1.factors.lazy.compactMap { if case .quotient(_, let d) = $0 { return d } else { return nil } }.first
        }
        if !bottoms.isEmpty, terms.count + others.count > 2 {
            let common = tidy(bottoms.allSatisfy { $0.rational != nil } ? .list(.lcm, bottoms) : bottoms.reduce(into: [Expr]()) { if !$0.contains($1) { $0.append($1) } }.reduce(.one) { .multiply([$0, $1]) })
            for m in [common] + (bottoms.count > 1 ? [bottoms[0]] : []) {
                let times = { (e: Expr) in Expr.multiply([m, e]) }
                let correct = (Expr.sum(terms.map { tidy(times($0)) }), Expr.sum(others.map { tidy(times($0)) }))
                let whole = (Expr.sum(terms.map(times)), Expr.sum(others.map(times)))
                let hint = "Multiply every term by \(m.inline), also "
                for i in terms.indices { report(.sum(terms.indices.map { $0 == i ? terms[$0] : times(terms[$0]) }), whole.1, correct, Mistake(.clearedOneTerm, hint + "\(terms[i].unsigned.1.inline).", weight: 6)) }
                for i in others.indices where !others[i].isZero { report(whole.0, .sum(others.indices.map { $0 == i ? others[$0] : times(others[$0]) }), correct, Mistake(.clearedOneTerm, hint + "\(others[i].unsigned.1.inline).", weight: 6)) }
                // Only the fraction got rid of its denominator.
                for i in terms.indices where terms.count > 1 { report(.sum(terms.indices.map { $0 == i ? times(terms[$0]) : terms[$0] }), right, correct, Mistake(.clearedOneTerm, "Multiply both sides and every term by \(m.inline), not only \(terms[i].unsigned.1.inline).", weight: 5)) }
            }
        }

        inverses(left, right, report)
    }

    /// Slips in undoing powers, roots, logarithms and other functions.
    private func inverses(_ left: Expr, _ right: Expr, _ report: Report) {
        let (c, u) = split(left)
        if c != nil, c != .one { return }
        switch u {
        case .power(let x, let n) where n.rational != nil && !x.variables.isEmpty:
            let correct = (x, Expr.root(right, index: n)), isSquare = n.int == 2
            let hint = isSquare ? "Take the square root of both sides to undo the square" : "Take the root of both sides to undo the power"
            report(x, .quotient(right, n), correct, Mistake(.wrongInverse, hint + ". Do not divide by \(n.inline).", weight: 7))
            report(x, .power(right, n), correct, Mistake(.wrongInverse, hint + ". Do not raise it again.", weight: 5))
            report(x, right, correct, Mistake(.oneSided, hint + ": the right side needs a root as well.", weight: 6))
            if case .sum(let terms) = right, terms.count == 2 {
                for sign in [Expr.one, .minusOne] { report(x, .multiply([sign, .sum(terms.map { term in term.unsigned.isNegative ? .negative(.root(term.unsigned.1, index: n)) : .root(term, index: n) })]), correct, Mistake(.rootOfSum, "The root of a sum is not the sum of the roots.", weight: 7)) }
            }
        case .root(let x, let n):
            let correct = (x, Expr.power(right, n))
            report(x, right, correct, Mistake(.oneSided, n.int == 2 ? "Square both sides to remove the root, also the right one." : "Raise both sides to the power \(n.inline) to remove the root.", weight: 7))
            report(x, .multiply([n, right]), correct, Mistake(.wrongInverse, "Undo the root by raising to the power \(n.inline), not by multiplying.", weight: 6))
            report(x, .root(right, index: n), correct, Mistake(.wrongInverse, "Undo the root by raising to the power \(n.inline), not by taking another root.", weight: 5))
            termwise(x, right, n, correct, report)
        case .power(let base, let n) where base.variables.isEmpty && !n.variables.isEmpty:
            let log: Expr = base == .e ? .function(.ln, right) : .quotient(.function(.ln, right), .function(.ln, base)), correct = (n, base == .e ? log : .log(base: base, right))
            let hint = "The unknown is in the exponent. Take the logarithm of both sides"
            report(n, .quotient(right, base), correct, Mistake(.wrongInverse, hint + ". Do not divide by \(base.inline).", weight: 7))
            report(n, .root(right, index: base), correct, Mistake(.wrongInverse, hint + ". A root undoes $x^{n}$, not $a^{x}$.", weight: 5))
            report(n, right, correct, Mistake(.oneSided, hint + ", also of \(right.inline).", weight: 6))
            report(n, .power(.e, right), correct, Mistake(.wrongInverse, "Undo \(u.inline) with a logarithm, not with another power.", weight: 6))
            if base != .e {
                report(n, .quotient(.function(.ln, base), .function(.ln, right)), correct, Mistake(.logBase, "Turn the fraction over: \(n.inline) is $\\frac{\\ln \(right.latex)}{\\ln \(base.latex)}$.", weight: 6))
                report(n, .function(.ln, right), correct, Mistake(.logBase, "The base is \(base.inline), so divide by $\\ln \(base.latex)$ as well.", weight: 6))
                report(n, .function(.ln, .quotient(right, base)), correct, Mistake(.logQuotient, "$\\frac{\\ln a}{\\ln b}$ is not $\\ln\\frac{a}{b}$.", weight: 6))
            }
        case .function(let name, let x) where name == .ln || name == .log:
            let base = name == .ln ? Expr.e : 10, correct = (x, Expr.power(base, right))
            logarithm(base, x, right, correct, report)
            report(x, .power(name == .ln ? 10 : .e, right), correct, Mistake(.logBase, "$\\\(name.rawValue)$ has the base \(base.inline).", weight: 6))
        case .log(let base, let x) where !x.variables.isEmpty: logarithm(base, x, right, (x, .power(base, right)), report)
        case .function(.abs, let x):
            report(x, right.negated, (x, .product([.plusMinus, right])), Mistake(.absoluteValue, "Without the bars there are two cases: \(Self.equation(x, right)) and \(Self.equation(x, right.negated)).", weight: 2))
        case .function(let name, let x) where name.isTrigonometric:
            let inverse: [MathFunction: MathFunction] = [.sin: .arcsin, .cos: .arccos, .tan: .arctan]
            guard let undo = inverse[name] else { break }
            let correct = (x, Expr.function(undo, right)), hint = "$\\\(name.rawValue)$ is a function, not a factor. Undo it with $\\\(undo.rawValue)$."
            report(x, .quotient(right, .function(name, .one)), correct, Mistake(.functionIsNotFactor, hint, weight: 5))
            for (other, inner) in inverse where other != name { report(x, .function(inner, right), correct, Mistake(.trigValue, "This angle belongs to $\\\(other.rawValue)$, not to $\\\(name.rawValue)$.", weight: 4)) }
            report(x, .function(name, right), correct, Mistake(.wrongInverse, hint, weight: 5))
        case .sum(let terms):
            // \sqrt{x}+1 = 3 squared term by term
            for term in terms {
                guard case .root(_, let n) = term.unsigned.1 else { continue }
                let square = Expr.sum(terms.map { .power($0, n) }), signed = Expr.sum(terms.map { $0.unsigned.isNegative ? .negative(.power($0.unsigned.1, n)) : .power($0, n) })
                for wrong in [square, signed] { report(wrong, .power(right, n), (.power(left, n), .power(right, n)), Mistake(.powerOfSum, "Squaring a sum gives a middle term. Get the root alone on one side first, then square.", weight: 7)) }
            }
            // x^{2}+9 = 25 with roots of every term
            guard let n = terms.lazy.compactMap({ term -> Expr? in if case .power(_, let n) = term.unsigned.1, n.int ?? 0 > 1 { return n } else { return nil } }).first else { break }
            let roots = Expr.sum(terms.map { term in
                if case .power(let x, n) = term.unsigned.1 { return term.unsigned.isNegative ? .negative(x) : x }
                return term.unsigned.isNegative ? .negative(.root(term.unsigned.1, index: n)) : .root(term, index: n)
            })
            report(roots, .root(right, index: n), nil, Mistake(.rootOfSum, "Take the root of the whole side, not of each term. Isolate \(terms[0].unsigned.1.inline) first.", weight: 7))
            // e^{x}+1 = 5 with logarithms of every term
            report(.sum(terms.map { .function(.ln, $0) }), .function(.ln, right), nil, Mistake(.logOfSum, "Take the logarithm of the whole side, not of each term.", weight: 6))
        default: break
        }
    }

    private func termwise(_ x: Expr, _ right: Expr, _ n: Expr, _ correct: (Expr, Expr), _ report: Report) {
        guard case .sum(let terms) = right, n.int == 2 else { return }
        let hint = "Squaring the right side gives a middle term: \(Expr.power(right, 2).inline) is \(tidy(.power(right, 2)).inline)."
        report(x, .sum(terms.map { .power($0, 2) }), correct, Mistake(.powerOfSum, hint, weight: 7))
        report(x, .sum(terms.map { $0.unsigned.isNegative ? .negative(.power($0.unsigned.1, 2)) : .power($0, 2) }), correct, Mistake(.powerOfSum, hint, weight: 7))
    }

    private func logarithm(_ base: Expr, _ x: Expr, _ right: Expr, _ correct: (Expr, Expr), _ report: Report) {
        let hint = "$\\log_{b}a=c$ means $a=b^{c}$, here \(Self.equation(correct.0, correct.1))."
        report(x, .multiply([base, right]), correct, Mistake(.logBase, hint + " It is a power, not a product.", weight: 7))
        report(x, .power(right, base), correct, Mistake(.logBase, hint + " Base and exponent are swapped.", weight: 7))
        report(x, right, correct, Mistake(.oneSided, hint, weight: 6))
        report(x, .quotient(right, base), correct, Mistake(.logBase, hint, weight: 5))
        report(x, .log(base: base, right), correct, Mistake(.wrongInverse, hint, weight: 5))
    }

    /// Number (or known factor) in front, and the part with the unknown.
    private func split(_ e: Expr) -> (Expr?, Expr) {
        let (isNegative, size) = e.unsigned
        func signed(_ c: Expr) -> Expr { isNegative ? .negative(c) : c }
        if case .quotient(let a, let b) = size, b.variables.isEmpty, case (let c?, let rest) = split(a), !c.isOne { return (signed(.quotient(c, b)), rest) }
        guard case .product(let all) = size else { return (signed(.one), size) }
        let constant = all.filter(\.variables.isEmpty)
        if !constant.isEmpty, constant.count < all.count { return (signed(.times(constant)), .times(all.filter { !$0.variables.isEmpty })) }
        // ab = c with letters: the first one counts as known.
        return all.count > 1 ? (signed(all[0]), .times(Array(all.dropFirst()))) : (signed(.one), size)
    }

    // MARK: Slips in solutions

    private func solutions(_ left: Expr, _ right: Expr, _ target: Target, _ report: (Found) -> Void) {
        let x: String, values: [Expr]
        switch target {
        case .values(let name, let all): (x, values) = (name, all)
        case .relation(let chain):
            guard let name = chain.solvedName, let value = chain.right?.expr else { return }
            (x, values) = (name, [value])
        }
        let written = values.flatMap { value in (value.hasPlusMinus ? [1, -1] : [1]).map { value.withSign($0) } }
        let numbers = written.map { value -> Double in
            var env = Env()
            return value.lanes(&env).v[0]
        }
        guard numbers.allSatisfy(\.isFinite), !numbers.isEmpty else { return }
        func isRoot(_ value: Double) -> Bool { Solver.holds(left, right, x, value) == true }
        let wrong = numbers.filter { !isRoot($0) }
        guard !wrong.isEmpty else { return }

        // The opposite sign solves it.
        if wrong.allSatisfy({ isRoot(-$0) }) {
            let isProduct = left.factors.contains { $0.terms.count > 1 } && right.isZero || right.factors.contains { $0.terms.count > 1 } && left.isZero
            if isProduct {
                let factors = (right.isZero ? left : right).factors
                let shown = factors.first { factor in factor.terms.count > 1 && wrong.contains { Solver.holds(factor, .zero, x, -$0) == true } } ?? factors[0]
                let root = solver.solve(shown, .zero, for: x).roots.first
                report(Found(mistake: Mistake(.zeroProduct, "Set each factor to zero: $\(shown.latex)=0$ gives $\(x)=\((root?.expr ?? .zero).latex)$. The sign turns around.", weight: 6)))
            } else {
                report(Found(mistake: Mistake(.wrongSign, "Check the sign of $\(x)=\(written[numbers.firstIndex(of: wrong[0])!].latex)$.", weight: 3)))
            }
        }
        // 2x-3 = 0 \to x = 2/3
        if wrong.allSatisfy({ $0 != 0 && isRoot(1 / $0) }) { report(Found(mistake: Mistake(.wrongInverse, "The fraction is upside down.", weight: 4))) }
        // (x-2)(x-3) = 6 taken apart as if there were a zero
        if !left.isZero, !right.isZero {
            for (product, value) in [(left, right), (right, left)] where product.factors.filter({ $0.terms.count > 1 }).count > 0 && product.factors.filter({ $0.depends(on: x) }).count > 1 && value.variables.isEmpty {
                let parts = product.factors.filter { $0.depends(on: x) }
                if wrong.allSatisfy({ v in parts.contains { Solver.holds($0, value, x, v) == true || Solver.holds($0, .zero, x, v) == true } }) {
                    report(Found(mistake: Mistake(.zeroProduct, "Splitting a product into factors only works if the other side is $0$. Here it is \(value.inline).", weight: 6)))
                }
            }
        }
        quadratic(left, right, x, numbers, wrong, report)
    }

    private func quadratic(_ left: Expr, _ right: Expr, _ x: String, _ numbers: [Double], _ wrong: [Double], _ report: (Found) -> Void) {
        let c = solver.solve(left, right, for: x).coefficients
        guard c.count == 3, let f = algebra.form(left - right) else { return }
        let (a, b, k) = (c[2], c[1], c[0]), d = b * b - 4 * a * k
        let p = f.top.coefficients(in: algebra.atom(.variable(x))).map(algebra.expr)
        let formula = "$x=\\frac{-b\\pm\\sqrt{b^{2}-4ac}}{2a}$", names = "with $a=\(p[2].latex)$, $b=\(p[1].latex)$, $c=\(p[0].latex)$"
        func test(_ values: [Double], _ kind: MistakeKind, _ hint: String, _ weight: Int) {
            guard values.allSatisfy(\.isFinite), wrong.allSatisfy({ w in values.contains { abs($0 - w) <= 1e-7 * max(1, abs(w)) } }) else { return }
            report(Found(mistake: Mistake(kind, hint, weight: weight)))
        }
        func pair(_ centre: Double, _ size: Double) -> [Double] { [centre - size, centre + size] }
        let plus = b * b + 4 * a * k
        // Two answers at once come from the formula, one may have been guessed.
        let weight = numbers.count > 1 ? 8 : 5
        if d >= 0 {
            let r = d.squareRoot()
            // Both signs are off: only the start of the formula can do that.
            if numbers.count > 1, b != 0 { test(pair(b / (2 * a), r / (2 * a)), .quadraticFormula, "The formula \(formula) starts with $-b$. Here $b=\(p[1].latex)$, so $-b=\(tidy(p[1].negated).latex)$.", weight) }
            if a != 1 {
                test(pair(-b / 2, r / 2), .quadraticFormula, "The denominator of \(formula) is $2a$, here $\(tidy(.multiply([2, p[2]])).latex)$.", weight)
            }
            test(pair(-b / a, r / a), .quadraticFormula, "The denominator of \(formula) is $2a$, here $\(tidy(.multiply([2, p[2]])).latex)$. The $2$ is missing.", weight)
            test(pair(-b, r / (2 * a)), .quadraticFormula, "The denominator $2a$ belongs under all of $-b\\pm\\sqrt{b^{2}-4ac}$, not only under the root.", weight)
            test(pair(-b / (2 * a), r), .quadraticFormula, "The denominator $2a$ belongs under all of $-b\\pm\\sqrt{b^{2}-4ac}$, not only under $-b$.", weight)
            test(pair(-b / (2 * a), d / (2 * a)), .quadraticFormula, "The square root of $b^{2}-4ac$ is missing.", weight)
        }
        if plus >= 0, k != 0 { test(pair(-b / (2 * a), plus.squareRoot() / (2 * a)), .quadraticFormula, "Check $b^{2}-4ac$ \(names): it is $\(Difference.text(d))$, not $\(Difference.text(plus))$.", weight) }
        // Halves of a completed square
        if a == 1, d >= 0 { test(pair(-b, d.squareRoot() / 2), .completingSquare, "Completing the square uses half of $b$: $\\left(x+\\frac{b}{2}\\right)^{2}$.", 3) }
    }

    // MARK: Arithmetic

    /// `x^{2}-5x+6 = 0` as `(x-1)(x-6) = 0`
    private func factoring(_ left: Expr, _ right: Expr, _ target: Target) -> Found? {
        guard case .relation(let new) = target, new.sides.count == 2, new.right?.expr.isZero == true, let product = new.left?.expr, product.factors.filter({ $0.terms.count > 1 }).count > 1 || { if case .power(let base, _) = product { return base.terms.count > 1 } else { return false } }(),
              left.factors.count == 1 || !right.isZero, let f = algebra.form(left - right), f.isPolynomial, let mistake = Difference(algebra: algebra).describe(algebra.expr(f), product) else { return nil }
        return Found(mistake: mistake, right: algebra.factored(f).map { Chain($0, new.relations[0], .zero) })
    }

    /// The right step with a wrong number: `2x = 8` instead of `2x = 9`.
    private func arithmetic(_ left: Expr, _ right: Expr, _ target: Target) -> Found? {
        guard case .relation(let new) = target, new.sides.count == 2, let l = new.left?.expr, let r = new.right?.expr, let f = algebra.form(left - right), let g = algebra.form(l - r), f.isPolynomial, g.isPolynomial else { return nil }
        // Every way to give the new left side its right partner
        guard let lead = g.top.terms.filter({ !$0.key.isOne }).max(by: { Monomial.precedes($0.key, $1.key) }), let source = f.top.terms[lead.key], let scale = lead.value.divided(by: source) else { return nil }
        let should = f.top.scaled(by: scale), gap = should - g.top
        guard gap.terms.count == 1, let (monomial, off) = gap.terms.first, let same = algebra.form(l) else { return nil }
        // Keep the left side as written, and find what the right one should be.
        guard let correct = try? algebra.subtract(same, Fraction(should)) else { return nil }
        let e = algebra.expr(correct), chain = Chain(l, new.relations[0], e)
        guard let written = algebra.form(r) else { return nil }
        if let a = correct.constant, let b = written.constant {
            if a == -b { return Found(mistake: Mistake(.wrongSign, "Check the sign of \(r.inline).", weight: 2), right: chain) }
            if new.solvedName != nil {
                let step = calculation(left, right, a)
                return Found(mistake: Mistake(.arithmetic, step.map { "Check \($0): it is not \(r.inline)." } ?? "\(chain.left!.expr.inline) is not \(r.inline). Put it into the line above to see that.", weight: 1), right: chain)
            }
            return Found(mistake: Mistake(.arithmetic, calculation(left, right, a).map { "Check \($0): it is \(algebra.number(a).inline), not \(r.inline)." } ?? "Check the calculation of \(r.inline).", weight: 1), right: chain)
        }
        let term = algebra.expr(Poly(monomial, off.magnitude))
        return Found(mistake: Mistake(.coefficient, "Check the \(monomial.isOne ? "numbers" : "terms with \(algebra.expr(Poly(monomial)).inline)"). They are off by \(term.inline).", weight: 1), right: chain)
    }

    /// The numbers behind a result, such as `$11-3$` or `$\frac{12}{3}$`, if one step gives it.
    /// Moving a term across comes first: `2x+6 = 14` gives `14-6`, not the `2+6` that happens to be equal.
    private func calculation(_ left: Expr, _ right: Expr, _ value: Rational) -> String? {
        func split(_ side: Expr) -> (constants: [Rational], factors: [Rational]) {
            var constants: [Rational] = [], factors: [Rational] = []
            for term in side.terms {
                if let c = term.rational { if !c.isZero { constants.append(c) } } else if let c = self.split(term).0?.rational { factors.append(c) }
            }
            return (constants, factors)
        }
        func write(_ a: Rational, minus b: Rational) -> String {
            "$\(algebra.number(a).latex)\(b.isNegative ? "+" : "-")\(algebra.number(b.magnitude).latex)$"
        }
        let (l, r) = (split(left), split(right))
        for (here, there) in [(r, l), (l, r)] {
            for (from, moved) in [(here.constants, there.constants), (here.factors, there.factors)] {
                for a in from { for b in moved where a - b == value { return write(a, minus: b) } }
            }
            for a in here.constants { for b in there.factors where !b.magnitude.isOne {
                if a.divided(by: b) == value { return Expr.quotient(algebra.number(a), algebra.number(b)).inline }
                if a * b == value { return Expr.product([algebra.number(a), algebra.number(b)]).inline }
            } }
        }
        for side in [l, r] {
            for numbers in [side.constants, side.factors] {
                for (i, a) in numbers.enumerated() { for b in numbers.dropFirst(i + 1) where a + b == value { return write(a, minus: -b) } }
            }
        }
        return nil
    }
}
