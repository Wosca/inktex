import Foundation

/// Points where some equations hold: eight of them, found from different starting values.
struct Curve {
    private(set) var env: Env
    /// The lanes in which all the equations hold.
    private(set) var lanes: [Int] = []
    /// The letters that have different values in different lanes.
    private(set) var moving: Set<String> = []

    /// Newton's method for fewer equations than letters: each step is the shortest one that would solve them if they were lines.
    init?(_ facts: [Chain], _ names: [String], in region: Env.Region = .near) {
        env = Env.sample(names, in: region)
        let n = names.count, m = facts.count
        guard m > 0, m <= 5, n > 1, n <= 8 else { return nil }
        let pairs = facts.map { ($0.exprs[0], $0.exprs[1]) }
        func gaps(_ env: inout Env) -> [Eight] { pairs.map { a, b in a.lanes(&env).v - b.lanes(&env).v } }
        var open = Set(0..<8), dead = Set<Int>()
        for round in 0..<24 where !open.isEmpty {
            guard !Deadline.isOver else { return nil }
            let gap = gaps(&env), x = names.map { env[$0]!.v }
            for i in open {
                if gap.contains(where: { !$0[i].isFinite }) { open.remove(i); dead.insert(i) }
                else if (0..<m).allSatisfy({ abs(gap[$0][i]) < 1e-12 * size(pairs[$0], i) }) { open.remove(i) }
            }
            guard !open.isEmpty, round < 23 else { break }
            var slopes: [[Eight]] = []
            for (k, name) in names.enumerated() {
                var h = Lanes.magnitude(x[k]) * 1e-6
                h = h.replacing(with: 1e-7, where: h .< 1e-7)
                env.set(name, Lanes(v: x[k] + h, e: .zero))
                slopes.append(zip(gaps(&env), gap).map { ($0 - $1) / h })
                env.set(name, Lanes(v: x[k], e: .zero))
            }
            var next = x
            for i in open {
                let rows = (0..<m).map { j in (0..<n).map { slopes[$0][j][i] } }
                guard let step = Curve.shortest(rows, gap.map { -$0[i] }) else { open.remove(i); dead.insert(i); continue }
                // Far away the lines say little.
                let length = zip(step, x).map { abs($0) / (1 + abs($1[i])) }.max() ?? 0, scale = min(1, 1.5 / max(length, 1e-300))
                for k in 0..<n { next[k][i] += step[k] * scale }
            }
            for (k, name) in names.enumerated() { env.set(name, Lanes(v: next[k], e: .zero)) }
        }
        dead.formUnion(open)
        func size(_ pair: (Expr, Expr), _ i: Int) -> Double {
            var copy = env
            return max(abs(pair.0.lanes(&copy).v[i]), abs(pair.1.lanes(&copy).v[i]), 1e-3)
        }
        lanes = (0..<8).filter { i in !dead.contains(i) && names.allSatisfy { abs(env[$0]!.v[i]) < 1e5 } }
        guard lanes.count > 3 else { return nil }
        for name in names {
            let values = lanes.map { env[name]!.v[$0] }, low = values.min()!, high = values.max()!
            if high - low > 1e-4 * max(abs(low), abs(high)) { moving.insert(name) }
        }
    }

    /// The shortest `x` with `rows \cdot x = right`.
    private static func shortest(_ rows: [[Double]], _ right: [Double]) -> [Double]? {
        let m = rows.count
        var a = rows.map { p in rows.map { q in zip(p, q).reduce(0) { $0 + $1.0 * $1.1 } } }, y = right
        for i in 0..<m {
            guard let p = (i..<m).max(by: { abs(a[$0][i]) < abs(a[$1][i]) }), abs(a[p][i]) > 1e-14 else { return nil }
            a.swapAt(i, p)
            y.swapAt(i, p)
            for j in 0..<m where j != i {
                let f = a[j][i] / a[i][i]
                for k in i..<m { a[j][k] -= f * a[i][k] }
                y[j] -= f * y[i]
            }
        }
        let z = (0..<m).map { y[$0] / a[$0][$0] }
        let x = rows[0].indices.map { k in (0..<m).reduce(0) { $0 + rows[$1][k] * z[$1] } }
        return x.allSatisfy(\.isFinite) ? x : nil
    }

    /// In how many of the lanes the two sides agree, and in how many they do not.
    func count(_ a: Expr, _ b: Expr) -> (same: Int, differs: Int) {
        var env = env
        let result = Compare.lanes(a.lanes(&env), b.lanes(&env), relative: 1e-8)
        return (lanes.filter { result.same[$0] }.count, lanes.filter { result.differs[$0] }.count)
    }

    func holds(_ a: Expr, _ b: Expr) -> Bool { count(a, b).same == lanes.count }

    /// The one number for the letter `k` that makes both sides equal in every lane.
    func number(for k: String, near start: Double, _ a: Expr, _ b: Expr) -> Double? {
        var env = env
        func gap(_ x: Eight) -> Eight {
            env.set(k, Lanes(v: x, e: .zero))
            return a.lanes(&env).v - b.lanes(&env).v
        }
        var x = Eight(repeating: start), y = gap(x), z = Eight(repeating: start * 1.02 + 0.01)
        for _ in 0..<30 {
            let w = gap(z), slope = (w - y) / (z - x)
            var step = w / slope
            step.replace(with: 0.0, where: (w .== 0) .| (z .== x))
            (x, y) = (z, w)
            z -= step
            if lanes.allSatisfy({ abs(step[$0]) <= 1e-13 * max(1, abs(z[$0])) }) { break }
            guard lanes.allSatisfy({ z[$0].isFinite }) else { return nil }
        }
        let values = lanes.map { z[$0] }.sorted(), middle = values[values.count / 2]
        guard values.allSatisfy({ abs($0 - middle) <= 1e-6 * max(1, abs(middle)) }) else { return nil }
        return middle
    }
}

/// Lines that are one sign, one number or one letter away from what the lines above say.
extension Judge {
    private static let unknown = "\u{2022}"

    /// A slip in an equation with several letters that no rule explains.
    func repair(_ claim: Claim, _ before: Derivation) -> Finding? {
        guard let chain = claim.chain, chain.isEquation, chain.exprs.count == 2, !Notations.hasPlace(chain.latex, chain.variables) else { return nil }
        guard let found = repair(chain, before) else { return nil }
        return named(claim, below: before.claim?.written) ?? found
    }

    /// `r = \frac{1}{4}\sqrt{\frac{O}{\pi}}` below `r = \sqrt{\frac{O}{4\pi}}`: a slip that has a name says more than a number that does not fit.
    func named(_ new: Claim?, below old: Claim?) -> Finding? {
        guard let new, let old, let name = old.chain?.solvedName, name == new.chain?.solvedName, let found = explain(old, new), found.mistake.weight >= 5, !found.mistake.isGuess else { return nil }
        return .wrong(found.mistake, correction: found.latex)
    }

    /// - Parameter isLink: The left side is the end of a calculation, so that only the right one can be wrong.
    func repair(_ new: Chain, _ before: Derivation, isLink: Bool = false) -> Finding? {
        func isPlain(_ chain: Chain) -> Bool { chain.exprs.allSatisfy { e in !e.usesCalculus && !e.hasUnknownFunction && !e.hasMatrix && !e.hasPlusMinus && !e.isComplex && !e.hasOpenPart && !e.hasExpectation && e.size(limit: 60) < 60 } }
        let names = new.variables
        guard new.exprs.count == 2, names.count > 1, names.count < 7, isPlain(new), !before.hasMatrixLetters, !new.exprs.contains(where: \.hasProductOfCapitals), budget.check() else { return nil }
        // V_{L}(\omega) is no product, f_{xx} no other letter than f_{t}, and what was written before is no new slip.
        guard !Notations.hasPartials(names), !(before.known + before.trail.claims.flatMap(\.written.chains)).contains(where: new.isSame) else { return nil }
        // What is known, the line above first.
        var all: [Chain] = before.claim?.written.chains.flatMap(\.pairs) ?? []
        all += before.known.reversed().flatMap(\.pairs)
        all += before.scope.values.sorted { $0.key < $1.key }.filter { !$0.value.depends(on: $0.key) }.map { Chain(.variable($0.key), .equal, $0.value) }
        // p = \gamma m\dot{x} is known too, but cannot be used here: then H = \sqrt{p^{2}c^{2}+m^{2}c^{4}} may be right.
        if all.contains(where: { chain in chain.exprs.contains(where: \.usesCalculus) && chain.left?.expr.name.map(names.contains) == true }) { return nil }
        var facts: [Chain] = [], reach = names
        all = all.filter { $0.isEquation && isPlain($0) && $0.variables.count > 0 }
        while let i = all.firstIndex(where: { !$0.variables.isDisjoint(with: reach) }), facts.count < 5 {
            let fact = all.remove(at: i)
            if facts.contains(fact) || algebra.form(fact.exprs[0] - fact.exprs[1])?.isZero == true { continue }
            facts.append(fact)
            reach.formUnion(fact.variables)
        }
        guard let first = facts.first, isLink || !isAnotherLine(new, facts) && !isThirdCoordinate(.chain(new)) && !isSparseRow(.chain(new)) && !facts.contains(where: { isNextDerivative(.chain(new), .chain($0)) || isSlackness(.chain(new), .chain($0)) }) else { return nil }
        for used in facts.count > 1 && names.isSubset(of: first.variables) ? [[first], facts] : [facts] {
            let letters = used.reduce(into: names) { $0.formUnion($1.variables) }.sorted()
            guard names.isSubset(of: used.reduce(into: []) { $0.formUnion($1.variables) }), let curve = Curve(used, letters) ?? Curve(used, letters, in: .far), curve.moving.intersection(names).count > 1 else { continue }
            let (same, differs) = curve.count(new.exprs[0], new.exprs[1])
            if same > 0 || differs < curve.lanes.count { return nil }
            if let found = repair(new, used, curve, isLink) {
                if !isLink, case .wrong(let mistake, _, _) = found, isNextCurve(.chain(new), .chain(first), mistake) { return nil }
                return found
            }
        }
        return nil
    }

    /// `6x-2y = 5` below `y = 3x+1`: two lines that do not meet, not a slip. `l+b = 9` below `2l+2b = 20` was divided by 2.
    func isAnotherLine(_ new: Chain, _ facts: [Chain]) -> Bool {
        if facts.contains(where: { isSolvedRow(new, $0) || isCurveBelow(new, $0) }) { return true }
        guard new.solvedName == nil, new.variables.count > 1 else { return false }
        for fact in facts where fact.variables == new.variables {
            guard fact.isEquation, fact.exprs.count == 2 else { continue }
            let table = EquationRows([fact, new], algebra)
            guard table.isLinear, let a = table.rows[0], let b = table.rows[1], let i = a.indices.dropLast().first(where: { !b[$0].isZero }), let ratio = a[i].divided(by: b[i]), a.indices.dropLast().allSatisfy({ a[$0] == b[$0] * ratio }) else {
                if isPlainRow(fact) && isPlainRow(new) || isNextCoordinate(new, after: [fact]) { return true }
                continue
            }
            // x+2y = 4 below 2x+4y = 6 may be the second equation of a system.
            return !(ratio.isInteger && !ratio.isOne) || new.variables.isSubset(of: ["x", "y", "z"])
        }
        return false
    }

    private func repair(_ new: Chain, _ facts: [Chain], _ curve: Curve, _ isLink: Bool) -> Finding? {
        /// Where the line starts with something that stands above, the rest is what is new.
        let isRight = isLink || !facts.contains { $0.exprs.contains(new.exprs[1]) }, place = facts.count > 1 ? "lines above" : "line above"
        func sorted<Note>(_ all: [(Expr, Note)]) -> [(Expr, Note)] {
            func isWanted(_ e: Expr) -> Bool { if case .list(_, let sides) = e { return sides[isRight ? 0 : 1] == new.exprs[isRight ? 0 : 1] } else { return false } }
            return all.filter { isWanted($0.0) } + (isLink ? [] : all.filter { !isWanted($0.0) })
        }
        let whole = Expr.list(.max, new.exprs), k = Expr.variable(Self.unknown)
        /// The same equation as one above it: this one is about something else.
        func isOther(_ e: Expr) -> Bool {
            guard case .list(_, let sides) = e else { return true }
            return facts.contains { fact in fact.exprs == sides || fact.exprs.reversed() == sides || fact.exprs.map(tidy) == sides.map(tidy) }
        }
        func fits(_ e: Expr) -> Bool {
            guard case .list(_, let sides) = e, curve.holds(sides[0], sides[1]) else { return false }
            // 0 = 0 holds as well.
            var free = Env.sample(curve.env.names, in: .near)
            let anywhere = Compare.lanes(sides[0].lanes(&free), sides[1].lanes(&free))
            return (0..<8).contains { anywhere.differs[$0] } && !isOther(e)
        }
        func finding(_ e: Expr, _ mistake: Mistake) -> Finding {
            guard case .list(_, let sides) = e else { return .silent }
            return .wrong(mistake, correction: isLink ? sides[1].latex : Chain(sides[0], .equal, sides[1]).latex)
        }
        // One sign
        let signs = sorted(whole.changed { node -> [(Expr, Expr)] in
            switch node {
            case .sum(let all): return all.indices.map { i in (.sum(Array(all[..<i]) + [all[i].negated] + all[(i + 1)...]), all[i].unsigned.1) }
            case .list(.max, let sides): return sides.indices.compactMap { i in if case .sum = sides[i] { return nil } else { return (.list(.max, Array(sides[..<i]) + [sides[i].negated] + sides[(i + 1)...]), sides[i].unsigned.1) } }
            case .power(let a, let n) where !n.variables.isEmpty: return [(.power(a, n.negated), n.unsigned.1)]
            default: return []
            }
        })
        for (e, part) in signs where budget.check() && fits(e) {
            return finding(e, Mistake(.wrongSign, "Check the sign of \(part.inline).", weight: 4))
        }
        // g = 9.81 is 5t^{2} for h = \frac{1}{2}gt^{2} to some; s = \frac{1}{2}at^{2} below s = vt and v = at has another reason.
        let isRough = facts.contains { $0.exprs.contains(where: \.hasDecimals) } || new.exprs.contains(where: \.hasDecimals), hasNumbers = facts.count == 1 || facts.contains { $0.exprs.contains(where: \.hasOwnNumber) }
        // One number
        let numbers = sorted(whole.changed { node -> [(Expr, (Expr, Bool))] in
            if case .power(let a, let n) = node, n.rational != nil { return [(.power(a, k), (n, true))] }
            return node.rational != nil && node.children.isEmpty ? [(k, (node, false))] : []
        })
        let exponents = Set(numbers.filter(\.1.1).map(\.0))
        // Nobody writes 1x.
        let factors = Set(whole.changed { node -> [(Expr, Bool)] in
            guard case .product(let all) = node else { return [] }
            return all.indices.filter { all[$0].rational != nil }.map { (.product(Array(all[..<$0]) + [k] + all[($0 + 1)...]), true) }
        }.map(\.0))
        for (e, (old, isExponent)) in numbers where (isExponent || !exponents.contains(e)) && budget.check() {
            guard case .list(_, let sides) = e, let start = old.rational?.double, let value = curve.number(for: Self.unknown, near: start, sides[0], sides[1]), let exact = Rational(near: value, largestDivisor: 200, tolerance: 1e-7), !exact.isZero else { continue }
            if exact.isOne, factors.contains(e) { continue }
            let right = Expr(exact), fixed = filled(e, right)
            guard exact != old.rational, isExponent ? exact.isInteger && !exact.isNegative || old.rational?.isInteger == false : hasNumbers, !isRough || abs(value - start) > 0.05 * abs(value), fits(fixed) else { continue }
            // \frac{1}{4} as a whole for \frac{1}{2}, not only its 1
            var part = isExponent ? "the exponent \(old.inline)" : "the number \(old.inline)"
            if fixed != e.replacing(Self.unknown, with: right) { e.visit { if case .quotient(let a, let b) = $0, a.name == Self.unknown || b.name == Self.unknown { part = $0.replacing(Self.unknown, with: old).inline } } }
            return finding(exact.isOne ? tidied(fixed) : fixed, Mistake(isExponent ? .powerOfProduct : .arithmetic, "Check \(part): it does not fit the \(place).", weight: 4))
        }
        // One exponent
        let powers = sorted(whole.changed { node -> [(Expr, Expr)] in
            // y^{2} = x below y = x^{2} is another curve.
            if case .variable = node, !new.exprs.contains(node) { return [(.power(node, k), node)] }
            if case .sum = node, !new.exprs.contains(node) { return [(.power(node, k), node)] }
            return []
        })
        for (e, old) in powers where budget.check() {
            guard case .list(_, let sides) = e, let value = curve.number(for: Self.unknown, near: 1, sides[0], sides[1]), let exact = Rational(near: value, largestDivisor: 3, tolerance: 1e-7), abs(exact.double) <= 6, !exact.isOne else { continue }
            let fixed = e.replacing(Self.unknown, with: Expr(exact))
            guard fits(fixed) else { continue }
            if exact.isZero { return finding(tidied(fixed), Mistake(.extraTerm, "The \(old.inline) does not belong here.", weight: 4)) }
            if exact == Rational(-1) { return finding(tidied(fixed), Mistake(.wrongInverse, "Check \(old.inline): do you have to multiply or divide by it?", weight: 4)) }
            return finding(tidied(fixed), Mistake(.powerOfProduct, "Check the power of \(old.inline).", weight: 4))
        }
        // One letter
        for other in curve.env.names where budget.check() {
            let letters = sorted(whole.changed { node -> [(Expr, Expr)] in node.name.map { $0 != other && Notations.bare($0) != Notations.bare(other) && !Self.areRelated($0, other) } == true ? [(.variable(other), node)] : [] })
            for (e, old) in letters where fits(e) {
                return finding(e, Mistake(.substitution, "Should \(old.inline) be \(Expr.variable(other).inline) here?", weight: 4))
            }
        }
        return nil
    }

    /// `p^{2} = |\mathbf{p}|^{2}` and `\Delta S`: one is made from the other, so they are not mixed up by accident.
    private static func areRelated(_ a: String, _ b: String) -> Bool {
        func core(_ name: String) -> String {
            var name = name
            for mark in ["\\mathbf{", "\\vec{", "\\hat{", "\\bar{", "\\overline{", "\\tilde{", "\\boldsymbol{", "\\Delta", "}", " "] { name = name.replacingOccurrences(of: mark, with: "") }
            return name
        }
        return core(a) == core(b)
    }

    /// The number put in, and `\frac{1}{2}` for `\frac{2}{4}`
    private func filled(_ e: Expr, _ number: Expr) -> Expr {
        e.map { node in
            if case .quotient(let a, let b) = node, a == number && b.int != nil || b == number && a.int != nil, let value = node.rational { return Expr(value) }
            return node.name == Self.unknown ? number : node
        }
    }

    private func tidied(_ e: Expr) -> Expr {
        guard case .list(let name, let sides) = e else { return e }
        return .list(name, sides.map(tidy))
    }
}

private extension Expr {
    /// A number that is no exponent.
    var hasOwnNumber: Bool {
        if case .power(let a, let n) = self, n.rational != nil { return a.hasOwnNumber }
        return rational != nil && children.isEmpty || children.contains(where: \.hasOwnNumber)
    }
}

private extension Chain {
    /// `a = b = c` as `a = b`, `b = c`
    var pairs: [Chain] {
        guard sides.allSatisfy({ $0 != nil }), relations.allSatisfy(\.claimsEquality) else { return [] }
        return relations.indices.map { Chain(sides[$0]!.expr, .equal, sides[$0 + 1]!.expr) }
    }
}
