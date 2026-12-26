import Foundation

/// Part of the number line.
enum Stretch: Equatable {
    case point(Root)
    /// Between two values; `nil` is infinity.
    case open(Root?, Root?)

    var root: Root? { if case .point(let root) = self { return root } else { return nil } }
}

/// Where two claims about one unknown disagree.
struct Disagreement: Equatable {
    /// Allowed by the first claim and not by the second.
    var missing: [Stretch] = []
    /// Allowed by the second claim and not by the first.
    var extra: [Stretch] = []
    /// What both allow.
    var shared: [Stretch] = []
    /// It comes down to digits that were rounded away.
    var isCoarse = false

    var isEqual: Bool { missing.isEmpty && extra.isEmpty }
}

/// Decides for which values of one unknown a claim is true. Equations, inequalities, sets and combinations of them all look the
/// same here: the truth can only change at a few critical values, so it is enough to try those and one value in between.
struct Region {
    let solver: Solver
    let x: String

    private struct Critical {
        var root: Root
        /// Half a unit of the last digit for a rounded value.
        var error = 0.0
    }

    // MARK: Critical values

    /// Zeros of denominators, and ends of the domain of roots and logarithms. `nil` if there is no end of them.
    private func breaks(_ e: Expr) -> [Root]? {
        guard e.depends(on: x) else { return [] }
        var result: [Root] = []
        for child in e.children {
            guard let inner = breaks(child) else { return nil }
            result += inner
        }
        var zeros: [Expr] = []
        switch e {
        case .quotient(_, let b): zeros = [b]
        case .power(let a, let n) where n.rational.map({ $0.isNegative || !$0.isInteger }) ?? true: zeros = [a]
        case .root(let a, _): zeros = [a]
        case .function(let name, let a):
            switch name {
            case .ln, .log, .abs: zeros = [a]
            case .tan, .sec, .csc, .cot, .floor, .ceil: return nil
            case .arcsin, .arccos: zeros = [a - .one, a + .one]
            default: break
            }
        case .log(_, let a): zeros = [a]
        case .piecewise(let pieces): zeros = pieces.flatMap { piece in zip(piece.sides, piece.sides.dropFirst()).map { $0 - $1 } }
        case .series, .integral, .limit, .derivative: return nil
        default: break
        }
        for zero in zeros where zero.depends(on: x) {
            let found = solver.solve(zero, .zero, for: x)
            if found.hasMany || found.isEverything { return nil }
            result += found.roots + found.excluded
        }
        return result
    }

    private func critical(_ claim: Claim) -> [Critical]? {
        if claim.contains(where: \.isMatrixNode) { return nil }
        switch claim {
        case .chain(let chain):
            var result: [Critical] = []
            for sign in chain.exprs.contains(where: \.hasPlusMinus) ? [1, -1] : [1] {
                let sides = chain.exprs.map { $0.withSign(sign) }
                guard sides.count == chain.sides.count, sides.count > 1 else { return nil }
                if chain.solvedName == x, sides[1].variables.isEmpty {
                    var env = Env()
                    env.roundsDecimals = true
                    let value = sides[1].lanes(&env)
                    guard value.v[0].isFinite else { return value.v[0].isInfinite ? [] : nil }
                    result.append(Critical(root: Root(value: value.v[0], expr: sides[1]), error: sides[1].hasDecimals ? value.e[0] : 0))
                    continue
                }
                for (a, b) in zip(sides, sides.dropFirst()) {
                    let found = solver.solve(a, b, for: x)
                    if found.hasMany { return nil }
                    guard found.isEverything || !found.isEverything, let edges = breaks(a), let more = breaks(b) else { return nil }
                    result += (found.roots + found.excluded + edges + more).map { Critical(root: $0) }
                }
            }
            return result
        case .member(let side, let set, _):
            guard side.expr == .variable(x) else { return nil }
            return ends(set)
        case .solutionSet(let set): return ends(set)
        case .any(let all), .all(let all):
            var result: [Critical] = []
            for part in all {
                guard let inner = critical(part) else { return nil }
                result += inner
            }
            return result
        case .noSolution, .allReals: return []
        case .undefined: return nil
        }
    }

    private func ends(_ set: SetExpr) -> [Critical]? {
        if set == .integers || set == .naturals || set == .rationals { return nil }
        var result: [Critical] = []
        for e in set.exprs {
            for sign in e.hasPlusMinus ? [1, -1] : [1] {
                var env = Env()
                env.roundsDecimals = true
                let part = e.withSign(sign), value = part.lanes(&env)
                if value.v[0].isInfinite { continue }
                guard value.v[0].isFinite else { return nil }
                result.append(Critical(root: Root(value: value.v[0], expr: part), error: part.hasDecimals ? value.e[0] : 0))
            }
        }
        return result
    }

    // MARK: Truth

    typealias Mask = SIMDMask<SIMD8<Int64>>
    private static let none = Mask(repeating: false)

    private func truth(_ claim: Claim, at values: Lanes) -> Mask {
        switch claim {
        case .chain(let chain):
            var result = Self.none
            for sign in chain.exprs.contains(where: \.hasPlusMinus) ? [1.0, -1] : [1] {
                var env = Env()
                env.push(x, values)
                env.sign = sign
                let sides = chain.exprs.map { $0.lanes(&env) }
                var holds = Mask(repeating: true)
                for (i, relation) in chain.relations.enumerated() { holds = holds .& Self.compare(relation, sides[i], sides[i + 1]) }
                result = result .| holds
            }
            return result
        case .member(_, let set, let isNot):
            let inside = truth(set, at: values)
            return isNot ? .!inside : inside
        case .solutionSet(let set): return truth(set, at: values)
        case .any(let all): return all.reduce(Self.none) { $0 .| truth($1, at: values) }
        case .all(let all): return all.reduce(Mask(repeating: true)) { $0 .& truth($1, at: values) }
        case .noSolution, .undefined: return Self.none
        case .allReals: return Mask(repeating: true)
        }
    }

    static func compare(_ relation: Relation, _ a: Lanes, _ b: Lanes) -> Mask {
        let known = a.isFinite .& b.isFinite, (x, y) = (Lanes.magnitude(a.v), Lanes.magnitude(b.v))
        var size = x.replacing(with: y, where: x .< y)
        size.replace(with: 1e-3, where: size .< 1e-3)
        let allowed: Eight = size * 1e-8 + (a.e + b.e) * 3
        let same = (known .& (Lanes.magnitude(a.v - b.v) .<= allowed)) .| (a.v .== b.v)
        switch relation {
        case .equal, .approximately, .equivalent, .similar: return known .& same
        case .unequal: return known .& .!same
        // Infinity is a fine bound.
        case .less: return (a.v .< b.v) .& .!same
        case .greater: return (a.v .> b.v) .& .!same
        case .lessOrEqual: return (a.v .< b.v) .| (known .& same)
        case .greaterOrEqual: return (a.v .> b.v) .| (known .& same)
        }
    }

    private func truth(_ set: SetExpr, at values: Lanes) -> Mask {
        switch set {
        case .finite(let all):
            return all.reduce(Self.none) { result, e in
                var result = result
                for sign in e.hasPlusMinus ? [1.0, -1] : [1] {
                    var env = Env()
                    env.sign = sign
                    result = result .| Self.compare(.equal, values, e.lanes(&env))
                }
                return result
            }
        case .interval(let a, let b, let left, let right):
            var env = Env()
            let low = a.lanes(&env), high = b.lanes(&env)
            return Self.compare(left ? .greaterOrEqual : .greater, values, low) .& Self.compare(right ? .lessOrEqual : .less, values, high)
        case .union(let all): return all.reduce(Self.none) { $0 .| truth($1, at: values) }
        case .intersection(let all): return all.reduce(Mask(repeating: true)) { $0 .& truth($1, at: values) }
        case .without(let a, let b): return truth(a, at: values) .& .!truth(b, at: values)
        case .reals, .complexes: return Mask(repeating: true)
        case .empty, .integers, .naturals, .rationals: return Self.none
        }
    }

    // MARK: Comparison

    /// `nil` if one of them is out of reach.
    func compare(_ a: Claim, _ b: Claim) -> Disagreement? {
        guard let first = critical(a), let second = critical(b), first.count + second.count <= 40 else { return nil }
        // Values that belong together, each as the two claims know it.
        struct Spot {
            var root: Root
            var a: Double, b: Double, errorA: Double, errorB: Double
        }
        var spots: [Spot] = [], result = Disagreement()
        for c in first where !spots.contains(where: { abs($0.a - c.root.value) <= 1e-8 * max(1, abs(c.root.value)) }) {
            spots.append(Spot(root: c.root, a: c.root.value, b: c.root.value, errorA: c.error, errorB: 0))
        }
        for c in second {
            let gap = { (spot: Spot) in abs(spot.a - c.root.value) }
            if let i = spots.indices.min(by: { gap(spots[$0]) < gap(spots[$1]) }) {
                // Also accepts digits that were cut off instead of rounded.
                if gap(spots[i]) <= max(1e-8 * max(1, abs(c.root.value)), c.error * 2.01, spots[i].errorA * 2.01) {
                    if spots[i].b == spots[i].a || gap(spots[i]) == 0 { (spots[i].b, spots[i].errorB) = (c.root.value, c.error) }
                    continue
                }
                if c.error > 0, gap(spots[i]) <= c.error * 12 { result.isCoarse = true }
            }
            spots.append(Spot(root: c.root, a: c.root.value, b: c.root.value, errorA: 0, errorB: c.error))
        }
        spots.sort { $0.root.value < $1.root.value }
        // One value between each two, and one on either side.
        var points: [(a: Double, b: Double, ea: Double, eb: Double, part: Stretch)] = []
        let first2 = spots.first?.root.value ?? 0, last = spots.last?.root.value ?? 0
        points.append((first2 - 1.37, first2 - 1.37, 0, 0, .open(nil, spots.first?.root)))
        for (i, spot) in spots.enumerated() {
            points.append((spot.a, spot.b, spot.errorA, spot.errorB, .point(spot.root)))
            if i + 1 < spots.count {
                let next = spots[i + 1], middle = (spot.root.value + next.root.value) / 2
                points.append((middle, middle, 0, 0, .open(spot.root, next.root)))
            }
        }
        points.append((last + 1.37, last + 1.37, 0, 0, .open(spots.last?.root, nil)))
        for start in stride(from: 0, to: points.count, by: 8) {
            var p = Lanes(points[0].a), q = p
            for i in 0..<8 where start + i < points.count {
                let point = points[start + i]
                (p.v[i], q.v[i]) = (point.a, point.b)
                (p.e[i], q.e[i]) = (max(abs(point.a) * 1e-13, point.ea), max(abs(point.b) * 1e-13, point.eb))
            }
            let inA = truth(a, at: p), inB = truth(b, at: q)
            for i in 0..<8 where start + i < points.count {
                let part = points[start + i].part
                if inA[i], inB[i] { result.shared.append(part) } else if inA[i] { result.missing.append(part) } else if inB[i] { result.extra.append(part) }
            }
        }
        return result
    }

    /// The stretches where a claim holds.
    func stretches(_ claim: Claim) -> [Stretch]? { compare(claim, claim)?.shared }
}

// MARK: - Equations in several unknowns

/// How a new equation relates to the one before.
enum Implication: Equatable {
    case equivalent
    /// The new one has fewer solutions. `isNegativeOnly` if only negative values got lost, as in `r = \sqrt{A/\pi}`.
    case narrower(lost: [Root], isNegativeOnly: Bool)
    /// The new one also allows values that the old one does not.
    case wider(extra: [Root])
    case different(extra: [Root], lost: [Root])
    case unknown
}

extension Solver {
    /// `L' - R' = c(L - R)` for a constant `c`: the commonest steps, decided by eight samples.
    static func isMultiple(_ old: Chain, _ new: Chain) -> Bool {
        let a = old.exprs, b = new.exprs
        let names = (a + b).variables
        guard !names.isEmpty else { return false }
        let whole = Compare.integerNames(a + b)
        var ratio: Double?, seen = 0
        for region in [Env.Region.both, .near, .small] {
            var env = Env.sample(names, integers: whole, in: region)
            let (l, r, m, s) = (a[0].lanes(&env), a[1].lanes(&env), b[0].lanes(&env), b[1].lanes(&env))
            let p = l + -r, q = m + -s
            for i in 0..<8 where p.v[i].isFinite && q.v[i].isFinite {
                guard abs(p.v[i]) > p.e[i] * 1e3, abs(p.v[i]) > 1e-6 * (abs(l.v[i]) + abs(r.v[i])) else { continue }
                let value = q.v[i] / p.v[i], error = (q.e[i] + abs(value) * p.e[i]) / abs(p.v[i])
                if let ratio {
                    guard abs(value - ratio) <= 1e-8 * abs(ratio) + 100 * error else { return false }
                } else {
                    guard abs(value) > 1e-9 else { return false }
                    ratio = value
                }
                seen += 1
            }
            if seen >= 10 { return true }
        }
        return seen >= 4
    }

    /// Compares two equations by solving both for one unknown while the others have sample values.
    func relate(_ old: Chain, _ new: Chain) -> Implication {
        let a = old.exprs, b = new.exprs
        guard a.count == 2, b.count == 2 else { return .unknown }
        let names = (a[0] + a[1]).variables, others = (b[0] + b[1]).variables, shared = names.intersection(others)
        guard !names.isEmpty else { return .unknown }
        let all = names.union(others)
        if all.count == 1, let x = all.first {
            let region = Region(solver: self, x: x)
            guard let result = region.compare(.chain(old), .chain(new)), !result.isCoarse else { return .unknown }
            let lost = result.missing.compactMap(\.root), extra = result.extra.compactMap(\.root)
            if result.missing.count > lost.count || result.extra.count > extra.count {
                // One of them is an identity.
                return .different(extra: extra, lost: lost)
            }
            if lost.isEmpty, extra.isEmpty { return result.shared.isEmpty ? .unknown : .equivalent }
            if extra.isEmpty { return result.shared.isEmpty ? .different(extra: [], lost: lost) : .narrower(lost: lost, isNegativeOnly: false) }
            return lost.isEmpty ? .wider(extra: extra) : .different(extra: extra, lost: lost)
        }
        guard let v = new.solvedName.flatMap({ shared.contains($0) ? $0 : nil }) ?? shared.sorted().first(where: { name in a.contains { $0 == .variable(name) } }) ?? shared.sorted().first else { return .unknown }
        let whole = Compare.integerNames(a + b)
        var isNarrower = false, isWider = false, isPartly = false, hadShared = false, negativeOnly = true, seen = 0
        for (region, lanes) in [(Env.Region.near, [0, 3, 5]), (.small, [1, 4]), (.both, [2, 5])] {
            let sample = Env.sample(all.subtracting([v]), integers: whole, in: region)
            for lane in lanes where seen < 4 {
                let env = sample.lane(lane)
                func branches(_ sides: [Expr]) -> [Double]? {
                    if !sides.contains(where: \.hasPlusMinus) { return Self.numericRoots(sides[0], sides[1], for: v, env) }
                    guard let up = Self.numericRoots(sides[0].withSign(1), sides[1].withSign(1), for: v, env), let down = Self.numericRoots(sides[0].withSign(-1), sides[1].withSign(-1), for: v, env) else { return nil }
                    return up + down
                }
                func holds(_ sides: [Expr], _ value: Double) -> Bool {
                    (sides.contains(where: \.hasPlusMinus) ? [1, -1] : [1]).contains { Self.holds(sides[0].withSign($0), sides[1].withSign($0), v, value, error: abs(value) * 1e-11, env: env) == true }
                }
                let (first, second) = (branches(a), branches(b))
                // \sin\theta = a/b has no end of solutions, \theta = \arcsin(a/b) is one of them.
                if first == nil || second == nil, let values = first ?? second, !values.isEmpty {
                    seen += 1
                    if values.allSatisfy({ holds(first == nil ? a : b, $0) }) { hadShared = true } else { isPartly = true }
                    continue
                }
                guard let p = first, let q = second, !p.isEmpty || !q.isEmpty else { continue }
                seen += 1
                for value in q { if holds(a, value) { hadShared = true } else { isWider = true } }
                for value in p where !holds(b, value) {
                    isNarrower = true
                    if value > 0 { negativeOnly = false }
                }
                if isNarrower, isWider { isPartly = true }
            }
        }
        guard seen >= 2 else { return .unknown }
        if isPartly || isWider && isNarrower || !hadShared { return .different(extra: [], lost: []) }
        if isWider { return .wider(extra: []) }
        return isNarrower ? .narrower(lost: [], isNegativeOnly: negativeOnly) : .equivalent
    }
}
