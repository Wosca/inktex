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
    /// The two only agree after rounding.
    var isRounded = false
    /// Digits are gone that could have been written down.
    var shortened = Shortened.no

    var isEqual: Bool { missing.isEmpty && extra.isEmpty }
}

/// Decides for which values of one unknown a claim is true. Equations, inequalities, sets and combinations of them all look the
/// same here: the truth can only change at a few critical values, so it is enough to try those and one value in between.
struct Region {
    let solver: Solver
    let x: String

    private struct Critical {
        var root: Root
        /// What rounding further up may have changed.
        var error = 0.0
        /// The value as it stands behind `x =`.
        var written: Expr?
        var isApproximate = false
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

    private func critical(_ claim: Claim, _ rough: Set<Rational>) -> [Critical]? {
        // Where 2xy'-x^{2}y'' = 6x is true depends on y.
        if claim.contains(where: { (e: Expr) in if case .apply = e { return e.depends(on: x) } else { return e.isMatrixNode } }) { return nil }
        switch claim {
        case .chain(let chain):
            // \sin x = 1 has solutions without end, even where only few are found.
            if Cycles.isWave(chain.exprs, x) { return nil }
            var result: [Critical] = []
            for sign in chain.exprs.contains(where: \.hasPlusMinus) ? [1, -1] : [1] {
                let sides = chain.exprs.map { $0.withSign(sign) }
                guard sides.count == chain.sides.count, sides.count > 1 else { return nil }
                for (a, b) in zip(sides, sides.dropFirst()) {
                    // x > 3.33: the bound as it was written
                    if a == .variable(x) && b.variables.isEmpty || b == .variable(x) && a.variables.isEmpty {
                        guard let end = number(a == .variable(x) ? b : a, rough, isApproximate: chain.relations[0] == .approximately) else { return nil }
                        if end.root.value.isFinite { result.append(end) }
                        continue
                    }
                    let found = solver.solve(a, b, for: x)
                    if found.hasMany {
                        guard let pieces = withoutBars(a, b) else { return nil }
                        result += pieces.map { Critical(root: $0) }
                        continue
                    }
                    guard let edges = breaks(a), let more = breaks(b) else { return nil }
                    let isRough = !rough.isEmpty && !rough.isDisjoint(with: a.writtenNumbers.union(b.writtenNumbers))
                    result += (found.roots + found.excluded + edges + more).map { Critical(root: $0, error: isRough ? blur(a - b, at: $0.value, rough) : 0) }
                }
            }
            return result
        case .member(let side, let set, _):
            guard side.expr == .variable(x) else { return nil }
            return ends(set, rough)
        case .solutionSet(let set): return ends(set, rough)
        case .any(let all), .all(let all):
            var result: [Critical] = []
            for part in all {
                guard let inner = critical(part, rough) else { return nil }
                result += inner
            }
            return result
        case .noSolution, .allReals: return []
        case .undefined: return nil
        }
    }

    /// A value written behind `x =`, or `nil` if it has none.
    private func number(_ e: Expr, _ rough: Set<Rational>, isApproximate: Bool = false) -> Critical? {
        var env = Env()
        env.rough = rough
        let value = e.lanes(&env)
        guard value.v[0].isFinite || value.v[0].isInfinite else { return nil }
        return Critical(root: Root(value: value.v[0], expr: e), error: value.e[0] > abs(value.v[0]) * 1e-9 ? value.e[0] : 0, written: e, isApproximate: isApproximate)
    }

    /// How far a zero may move because numbers in the equation were rounded.
    private func blur(_ residual: Expr, at root: Double, _ rough: Set<Rational>) -> Double {
        var env = Env()
        env.rough = rough
        let step = max(abs(root), 1e-6) * 1e-4
        env.push(x, Lanes(v: Eight(root, root - step, root + step, root, root, root, root, root), e: .zero))
        let y = residual.lanes(&env), slope = abs(y.v[2] - y.v[1]) / (2 * step)
        return y.e[0].isFinite && slope > 0 && slope.isFinite ? y.e[0] / slope : 0
    }

    /// The critical values of `|x-1| = x-1`, which holds on a whole half line: those of every case without the bars.
    private func withoutBars(_ a: Expr, _ b: Expr) -> [Root]? {
        let insides = a.turns(on: x) + b.turns(on: x)
        guard (1...2).contains(insides.count) else { return nil }
        var result: [Root] = []
        for inside in insides {
            let zeros = solver.solve(inside, .zero, for: x)
            if zeros.hasMany { return nil }
            result += zeros.roots
        }
        for signs in 0..<(1 << insides.count) {
            func open(_ e: Expr) -> Expr {
                e.map { node in
                    guard case .function(.abs, let u) = node, let i = insides.firstIndex(of: u) else { return node }
                    return signs >> i & 1 == 0 ? u : u.negated
                }
            }
            let (l, r) = (open(a), open(b)), found = solver.solve(l, r, for: x)
            guard !found.hasMany, let edges = breaks(l), let more = breaks(r) else { return nil }
            result += found.roots + edges + more
        }
        return result
    }

    private func ends(_ set: SetExpr, _ rough: Set<Rational>) -> [Critical]? {
        switch set {
        case .integers, .naturals, .rationals: return nil
        case .builder(let name, let claim): return Region(solver: solver, x: name).critical(claim, rough)
        case .union(let all), .intersection(let all): return ends(of: all, rough)
        case .without(let a, let b): return ends(of: [a, b], rough)
        default:
            var result: [Critical] = []
            for e in set.exprs {
                for sign in e.hasPlusMinus ? [1, -1] : [1] {
                    guard let end = number(e.withSign(sign), rough) else { return nil }
                    if end.root.value.isFinite { result.append(end) }
                }
            }
            return result
        }
    }

    private func ends(of all: [SetExpr], _ rough: Set<Rational>) -> [Critical]? {
        var result: [Critical] = []
        for set in all {
            guard let inner = ends(set, rough) else { return nil }
            result += inner
        }
        return result
    }

    // MARK: Truth

    typealias Mask = SIMDMask<SIMD8<Int64>>
    private static let none = Mask(repeating: false)

    private func truth(_ claim: Claim, at values: Lanes) -> Mask {
        switch claim {
        case .chain(let chain):
            if let smaller = chain.withoutHugePowers { return truth(.chain(smaller), at: values) }
            // `= 3` says nothing by itself.
            guard chain.exprs.count > chain.relations.count else { return Self.none }
            // x = \pm 2 is one or the other, x \neq \pm 2 is neither.
            let isExclusion = chain.relations.allSatisfy { $0 == .unequal }
            var result = Mask(repeating: isExclusion)
            for sign in chain.exprs.contains(where: \.hasPlusMinus) ? [1.0, -1] : [1] {
                var env = Env()
                env.push(x, values)
                env.sign = sign
                let sides = chain.exprs.map { $0.lanes(&env) }
                if let holds = closely(chain, sides, values, &env) { return holds }
                var holds = Mask(repeating: true)
                for (i, relation) in chain.relations.enumerated() { holds = holds .& Self.compare(relation, sides[i], sides[i + 1]) }
                result = isExclusion ? result .& holds : result .| holds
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

    /// The truth where a `Double` has too few digits: `x+10^{17} = 10^{17}+5` looks true for every small `x`, and
    /// `x^{2}-2000000x+999999999996 = 0` for all values near a million. `nil` if the digits are enough.
    private func closely(_ chain: Chain, _ sides: [Lanes], _ values: Lanes, _ env: inout Env) -> Mask? {
        guard sides.count == 2, chain.relations.count == 1 else { return nil }
        let (a, b) = (sides[0], sides[1]), size = Lanes.magnitude(a.v) + Lanes.magnitude(b.v), gap = Lanes.magnitude(a.v - b.v)
        let noise = size * 5e-10 + (a.e + b.e) * 2e3, isLoose = noise .> size * 1e-3
        let isOpen = (gap .<= noise) .& ((noise .> (Lanes.magnitude(values.v) + 1) * 1e-6) .| isLoose)
        guard any(isOpen), !chain.exprs.contains(where: \.hasPlusMinus), !chain.exprs.contains(where: \.hasDecimals) || solver.algebra.rough.isEmpty,
              let rest = solver.algebra.form(chain.exprs[0] - chain.exprs[1]), rest.bottom.isOne else { return nil }
        let known = a.isFinite .& b.isFinite
        let all = rest.top.coefficients(in: solver.algebra.atom(.variable(x))), numbers = all.compactMap(\.constant)
        if all.count < 14, numbers.count == all.count, let y = exactly(numbers, at: values.v) { return known .& Self.compare(chain.relations[0], y, Lanes(0)) }
        // What both sides share is gone from the difference, so its terms may be small enough.
        var sum = Lanes(0), parts = Eight.zero
        for term in solver.algebra.expr(rest).terms {
            let part = term.lanes(&env)
            (sum, parts) = (sum + part, parts + Lanes.magnitude(part.v))
        }
        guard any(isOpen .& (parts .< size * 1e-5)) else { return any(isOpen .& isLoose) ? putIn(chain, sides, values, where: isOpen) : nil }
        // As much noise as `compare` allows next to the size of a side.
        return known .& Self.compare(chain.relations[0], Lanes(v: sum.v, e: sum.e + parts * 5e-13), Lanes(0))
    }

    /// `\sqrt{3600000000x+9000000000} = 20` at -2.5, where there is zero under the root and any noise makes it look like 20.
    /// Places that are simple fractions are put in as such.
    private func putIn(_ chain: Chain, _ sides: [Lanes], _ values: Lanes, where isOpen: Mask) -> Mask {
        var (a, b) = (sides[0], sides[1]), env = Env()
        for i in 0..<8 where isOpen[i] {
            guard let place = Rational(near: values.v[i], largestDivisor: 100_000, tolerance: 1e-14) else { continue }
            let put = chain.exprs.compactMap { solver.algebra.form($0.replacing(x, with: Expr(place))) }.map { solver.algebra.expr($0).lanes(&env) }
            if put.count == 2 { (a.v[i], a.e[i], b.v[i], b.e[i]) = (put[0].v[0], put[0].e[0], put[1].v[0], put[1].e[0]) }
        }
        return a.isFinite .& b.isFinite .& Self.compare(chain.relations[0], a, b)
    }

    /// A polynomial at eight places, worked out with whole numbers. The error is only what the last digits of a place leave open.
    private func exactly(_ parts: [Rational], at places: Eight) -> Lanes? {
        let shared = parts.reduce(BigInt.one) { $0 / BigInt.gcd($0, $1.bottom) * $1.bottom }, whole = parts.map { $0.top * (shared / $0.bottom) }
        var result = Lanes(0)
        for i in 0..<8 {
            let x = places[i]
            if i > 0, x == places[i - 1] {
                (result.v[i], result.e[i]) = (result.v[i - 1], result.e[i - 1])
                continue
            }
            guard abs(x) < 1e100, abs(x) > 1e-100 || x == 0 else { return nil }
            // x = digits\cdot 2^{power}
            var digits = 0, power = 0, y = BigInt.zero
            if x != 0 {
                digits = Int(x.significand * 0x1p52) * (x < 0 ? -1 : 1)
                let zeros = digits.trailingZeroBitCount
                (digits, power) = (digits >> zeros, Int(x.exponent) - 52 + zeros)
            }
            let number = power > 0 ? BigInt(digits) << power : BigInt(digits), shift = max(0, -power)
            for (k, part) in whole.reversed().enumerated() { y = y * number + part << (shift * k) }
            guard y.bitWidth < 1000, shared.bitWidth < 1000 else { return nil }
            let slope = parts.enumerated().dropFirst().reversed().reduce(0) { $0 * x + Double($1.offset) * $1.element.double }
            (result.v[i], result.e[i]) = (scalbn(y.double / shared.double, -shift * (whole.count - 1)), abs(slope * x) * 5e-13)
        }
        return result
    }

    /// The bounds of the error of the two sides only cover noise in the last digits of a `Double`, unless something is `rough`.
    static func compare(_ relation: Relation, _ a: Lanes, _ b: Lanes, isRough: Bool = false) -> Mask {
        let known = a.isFinite .& b.isFinite, (x, y) = (Lanes.magnitude(a.v), Lanes.magnitude(b.v))
        let size = x.replacing(with: y, where: x .< y)
        let allowed: Eight = size * 1e-9 + (a.e + b.e) * (isRough ? 1.5 : 2e3)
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
        case .builder(let name, let claim): return Region(solver: solver, x: name).truth(claim, at: values)
        case .reals, .complexes, .rationals: return Mask(repeating: true)
        case .integers, .naturals:
            let isWhole = Self.compare(.equal, values, Lanes(v: values.v.rounded(.toNearestOrEven), e: values.e))
            return set == .integers ? isWhole : isWhole .& Self.compare(.greaterOrEqual, values, Lanes(0))
        case .empty: return Self.none
        }
    }

    // MARK: Comparison

    /// Values that belong together, each as the two claims know it.
    private struct Spot {
        var root: Root
        var a: Double, b: Double
        /// What the first claim knows about it, or `nil` if only the second one has it.
        var first: Critical?
    }

    /// `x = -2.50` for -2.49996 is the solution of `\sqrt{3600000000x+9000000000} = 20`, and not the edge of the domain at -2.5. If a value
    /// fits one solution and also places that are none, those places are left out.
    private func withoutEdges(_ spots: [Spot], fits: (Spot) -> Bool, holds: (Spot) -> Bool) -> [Spot] {
        guard spots.count > 1, case let all = spots.indices.filter({ fits(spots[$0]) }), all.count > 1, case let edges = all.filter({ !holds(spots[$0]) }), edges.count == all.count - 1 else { return spots }
        return spots.indices.filter { !edges.contains($0) }.map { spots[$0] }
    }

    /// `nil` if one of them is out of reach. Numbers that are new in `b` may be rounded values of something in `a`.
    func compare(_ a: Claim, _ new: Claim) -> Disagreement? {
        var b = new, rough = solver.algebra.rough
        if a != b, !b.exprs.allSatisfy({ $0.writtenNumbers.isEmpty }), b.chain?.solvedName == nil, let chain = b.chain {
            let parts = chain.exprs.map { Rounding.restored($0, from: a.exprs) }
            b = b.map { e in chain.exprs.firstIndex(of: e).map { parts[$0].expr } ?? e }
            for part in parts { rough.formUnion(part.open) }
        }
        guard let first = critical(a, rough), let second = critical(b, rough), first.count + second.count <= 40 else { return nil }
        let hasDecimals = a.exprs.contains(where: \.hasDecimals)
        var spots: [Spot] = [], result = Disagreement()
        result.isRounded = b != new
        let largest = (first + second).reduce(0) { max($0, abs($1.root.value)) }
        func gap(_ spot: Spot, _ c: Critical) -> Double { abs(spot.a - c.root.value) }
        func isSame(_ spot: Spot, _ c: Critical) -> Bool {
            if let p = spot.root.plain, let q = c.root.plain { return p == q }
            return gap(spot, c) <= 1e-8 * max(abs(spot.a), abs(c.root.value)) + 1e-13 * largest
        }
        for c in first where !spots.contains(where: { isSame($0, c) }) { spots.append(Spot(root: c.root, a: c.root.value, b: c.root.value, first: c)) }
        for c in second {
            if a.chain?.isEquation == true, b.chain?.relations.allSatisfy({ $0 == .equal || $0 == .approximately }) == true, c.isApproximate || c.written?.hasDecimals == true {
                spots = withoutEdges(spots, fits: { spot in isSame(spot, c) || spot.first.map { agreement($0, c, hasDecimals: hasDecimals) != .different } == true }, holds: { holds(a, at: $0.a) })
            }
            if let i = spots.indices.min(by: { gap(spots[$0], c) < gap(spots[$1], c) }) {
                if isSame(spots[i], c) {
                    // 87847.54 for 87847.5397: each claim is tried at its own value.
                    if spots[i].first != nil, spots[i].b == spots[i].a, gap(spots[i], c) > 5e-10 * abs(c.root.value) { (spots[i].b, result.isRounded) = (c.root.value, true) }
                    continue
                }
                // 12345678901234567 and 12345678901234568 are one and the same sample.
                if spots.count == 1, second.count == 1, let p = spots[i].root.plain, let q = c.root.plain, spots[i].first?.error == 0, c.error == 0, b.chain?.isEquation == true, abs((p - q).double) <= 1e-12 * abs(p.double), (p - q).magnitude >= .one {
                    (result.missing, result.extra) = ([.point(spots[i].root)], [.point(c.root)])
                    return result
                }
                let match = spots[i].first.map { agreement($0, c, hasDecimals: hasDecimals) } ?? .different
                if match == .tooCoarse { result.isCoarse = true }
                if match != .different {
                    result.isRounded = true
                    if let new = c.written, !c.isApproximate, let old = spots[i].first, old.error == 0 {
                        if let exact = old.written.flatMap({ WrittenNumber($0)?.exact }) ?? old.root.plain {
                            result.shortened = max(result.shortened, Shortened(exact, as: new, isWritten: old.written != nil, isMeasured: hasDecimals))
                        } else if !hasDecimals, let chain = a.chain, chain.isEquation || b.isBound {
                            result.shortened = max(result.shortened, Shortened(old.root.value, as: new))
                        }
                    }
                    if spots[i].b == spots[i].a { spots[i].b = c.root.value }
                    continue
                }
            }
            spots.append(Spot(root: c.root, a: c.root.value, b: c.root.value, first: nil))
        }
        // Next to 10^{-19} everything looks like zero, unless the solutions are known exactly.
        if let largest = spots.map({ abs($0.root.value) }).max(), largest > 0, largest < 1e-7, !spots.allSatisfy(\.root.isExact) { return nil }
        spots.sort { $0.root.value < $1.root.value }
        // One value between each two, and one on either side.
        var points: [(a: Double, b: Double, part: Stretch)] = []
        // Far enough out to make a difference next to 10^{12}
        func outside(_ value: Double, _ direction: Double) -> Double { value + direction * max(1.37, abs(value) * 1e-3) }
        // 3.3\cdot 10^{3} for 3333.3: around an end, each claim is tried next to its own value.
        let own = zip(spots, spots.dropFirst()).allSatisfy { $0.b < $1.b } ? spots.map(\.b) : spots.map(\.root.value)
        points.append((outside(spots.first?.root.value ?? 0, -1), outside(own.first ?? 0, -1), .open(nil, spots.first?.root)))
        for (i, spot) in spots.enumerated() {
            points.append((spot.a, spot.b, .point(spot.root)))
            if i + 1 < spots.count {
                let next = spots[i + 1]
                points.append(((spot.root.value + next.root.value) / 2, (own[i] + own[i + 1]) / 2, .open(spot.root, next.root)))
            }
        }
        if let last = spots.last { points.append((outside(last.root.value, 1), outside(own[own.count - 1], 1), .open(last.root, nil))) }
        for start in stride(from: 0, to: points.count, by: 8) {
            var p = Lanes(points[0].a), q = p
            for i in 0..<8 where start + i < points.count {
                let point = points[start + i]
                (p.v[i], q.v[i]) = (point.a, point.b)
                (p.e[i], q.e[i]) = (abs(point.a) * 1e-15, abs(point.b) * 1e-15)
            }
            let inA = truth(a, at: p), inB = truth(b, at: q)
            for i in 0..<8 where start + i < points.count {
                let part = points[start + i].part
                if inA[i], inB[i] { result.shared.append(part) } else if inA[i] { result.missing.append(part) } else if inB[i] { result.extra.append(part) }
            }
        }
        return result
    }

    /// How two values fit, of which either may be a rounded one.
    private func agreement(_ a: Critical, _ b: Critical, hasDecimals: Bool) -> Comparison {
        func goal(_ c: Critical) -> Rounding.Goal {
            Rounding.Goal(value: c.root.value, error: c.error, exact: c.root.plain, isWritten: c.written.map { WrittenNumber($0) != nil } ?? false, hasDecimals: hasDecimals || c.root.expr.hasDecimals)
        }
        if let old = a.written, let new = b.written { return Compare.values(old, new, rough: solver.algebra.rough, isApproximate: b.isApproximate) }
        if let new = b.written {
            if let number = WrittenNumber(new) {
                let result = Rounding.fit(goal(a), number, isApproximate: b.isApproximate).comparison
                if result != .different || a.error > 0 || !a.root.isExact { return result }
            }
            guard a.root.isExact, a.error == 0 else { return abs(a.root.value - b.root.value) <= a.error + b.error ? .equalAfterRounding : .different }
            // The root was not written as 0.6, so 0.65 does not give more digits.
            return Compare.values(a.root.plain.map { Expr($0) } ?? a.root.expr, new, rough: solver.algebra.rough, isApproximate: b.isApproximate)
        }
        if let old = a.written, let number = WrittenNumber(old), number.hasPoint {
            let fit = Rounding.fit(goal(b), number).comparison
            return fit == .equalAfterRounding && a.error == 0 ? .tooCoarse : fit
        }
        let gap = abs(a.root.value - b.root.value), blur = a.error + b.error
        return gap <= blur * 1.01 ? (blur <= 0.02 * abs(a.root.value) ? .equalAfterRounding : .tooCoarse) : gap <= blur * 1.5 ? .tooCoarse : .different
    }

    /// The stretches where a claim holds.
    func stretches(_ claim: Claim) -> [Stretch]? { compare(claim, claim)?.shared }

    /// Whether a claim is true for one value.
    func holds(_ claim: Claim, at value: Double) -> Bool { truth(claim, at: Lanes(v: Eight(repeating: value), e: Eight(repeating: abs(value) * 1e-13)))[0] }

    func value(_ e: Expr, at value: Double) -> Double {
        var env = Env()
        env.push(x, Lanes(value))
        return e.lanes(&env).v[0]
    }

    /// The connected parts of a solution set, in order.
    func spans(_ claim: Claim) -> [Span]? {
        guard let stretches = stretches(claim) else { return nil }
        var result: [Span] = []
        for stretch in stretches {
            let next: Span
            switch stretch {
            case .point(let p): next = Span(from: p, to: p, isLeftClosed: true, isRightClosed: true)
            case .open(let a, let b): next = Span(from: a, to: b, isLeftClosed: false, isRightClosed: false)
            }
            // [1, 1] and (1, 2) are one part, (0, 1) and (1, 2) are two.
            if let last = result.last, let end = last.to, end == next.from, last.isRightClosed || next.isLeftClosed {
                (result[result.count - 1].to, result[result.count - 1].isRightClosed) = (next.to, next.isRightClosed)
            } else { result.append(next) }
        }
        return result
    }

    /// Values where a claim may change between true and false: solutions of the equation, zeros of denominators and the like.
    func edges(_ claim: Claim) -> [Double]? {
        guard let all = critical(claim, solver.algebra.rough) else { return nil }
        return all.map(\.root.value).sorted().reduce(into: []) { result, value in if result.last.map({ abs($0 - value) > 1e-8 * max(1, abs(value)) }) ?? true { result.append(value) } }
    }
}

private extension Chain {
    /// `10^{x} = 10^{500}` as `x = 500` if a side is too large for a `Double`.
    var withoutHugePowers: Chain? {
        guard relations.count == 1, case .power(let base, let u) = exprs[0], case .power(base, let v) = exprs[1], let value = base.rational, value > .zero, !value.isOne else { return nil }
        var env = Env()
        guard [exprs[0], exprs[1]].contains(where: { { let v = $0.lanes(&env).v[0]; return $0.variables.isEmpty && (v == 0 || !v.isFinite) }($0) }) else { return nil }
        return Chain(u, value > .one ? relations[0] : relations[0].flipped, v)
    }
}

/// A connected part of the number line. `nil` stands for infinity.
struct Span: Equatable {
    var from: Root?, to: Root?
    var isLeftClosed: Bool, isRightClosed: Bool

    var isPoint: Bool { from != nil && from == to }
    var isEverything: Bool { from == nil && to == nil }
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
        let a = old.exprs, b = new.exprs, hasSigns = a.contains(where: \.hasPlusMinus)
        guard a.count > 1, b.count > 1, hasSigns == b.contains(where: \.hasPlusMinus) else { return false }
        guard hasSigns else { return isMultiple(a, b) }
        // x-1 = \pm 3 \to 1-x = \pm 3: both branches, straight or crossed
        let (up, down) = (a.map { $0.withSign(1) }, a.map { $0.withSign(-1) }), (plus, minus) = (b.map { $0.withSign(1) }, b.map { $0.withSign(-1) })
        return isMultiple(up, plus) && isMultiple(down, minus) || isMultiple(up, minus) && isMultiple(down, plus)
    }

    private static func isMultiple(_ a: [Expr], _ b: [Expr]) -> Bool {
        let names = (a + b).variables
        guard !names.isEmpty else { return false }
        let whole = Compare.integerNames(a + b)
        /// Samples far from the size of the numbers say little about them: `2m = 3.2\cdot 10^{-10}`.
        func holds(_ ratio: Double, at scale: Double) -> Bool {
            var env = Env()
            for (name, value) in zip(names, Env.sample(names, integers: whole, in: .near).values) { env.push(name, Lanes(v: value.v * scale, e: .zero)) }
            return holds(ratio, in: env)
        }
        func holds(_ ratio: Double, in sample: Env) -> Bool {
            var env = sample
            let p = a[0].lanes(&env) + -a[1].lanes(&env), q = b[0].lanes(&env) + -b[1].lanes(&env)
            return (0..<8).allSatisfy { i in
                let noise = 1e3 * (q.e[i] + abs(ratio) * p.e[i])
                return !p.v[i].isFinite || !q.v[i].isFinite || abs(q.v[i] - ratio * p.v[i]) <= 1e-11 * abs(q.v[i]) + noise
            }
        }
        func isMultiple(_ ratio: Double) -> Bool {
            if let env = Env.focused(on: a + b, names, whole), !holds(ratio, in: env) { return false }
            guard whole.isEmpty, holds(ratio, at: 0) else { return !whole.isEmpty }
            var env = Env()
            for name in names { env.push(name, Lanes(0)) }
            let size = abs(a[0].lanes(&env).v[0] - a[1].lanes(&env).v[0])
            // |x+10| and x+10 only differ further out.
            if (a + b).contains(where: { $0.contains { (e: Expr) in switch e { case .function(.abs, _), .root: return true; default: return false } } }), !holds(ratio, at: 1e3) || !holds(ratio, at: -1e3) { return false }
            return !size.isFinite || size == 0 || size > 1e-2 && size < 1e3 || holds(ratio, at: size)
        }
        var ratio: Double?, seen = 0, first: Double?, isVaried = false
        for region in [Env.Region.both, .near, .small] {
            var env = Env.sample(names, integers: whole, in: region)
            let (l, r, m, s) = (a[0].lanes(&env), a[1].lanes(&env), b[0].lanes(&env), b[1].lanes(&env))
            let p = l + -r, q = m + -s
            for i in 0..<8 where p.v[i].isFinite && q.v[i].isFinite {
                guard abs(p.v[i]) > p.e[i] * 1e3, abs(p.v[i]) > 1e-6 * (abs(l.v[i]) + abs(r.v[i])) else { continue }
                // 4 = 7 and 1 = 7 are off by a factor as well.
                if let first { if abs(p.v[i] - first) > 1e-9 * abs(first) { isVaried = true } } else { first = p.v[i] }
                let value = q.v[i] / p.v[i], error = (q.e[i] + abs(value) * p.e[i]) / abs(p.v[i])
                if let ratio {
                    guard abs(value - ratio) <= 1e-11 * abs(ratio) + 100 * error else { return false }
                } else {
                    guard abs(value) > 1e-9 else { return false }
                    ratio = value
                }
                seen += 1
            }
            if seen >= 10 { break }
        }
        return seen >= 4 && isVaried && ratio.map(isMultiple) ?? false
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
        // \ln(ab) = \ln a+\ln b holds for all numbers and says nothing about any of them.
        guard !Compare.values(a[0], a[1]).isEqual, !Compare.values(b[0], b[1]).isEqual else { return .unknown }
        // An angle has no end of values, so it is the last choice.
        func rank(_ name: String) -> Int {
            if name == new.solvedName { return 0 }
            if a.contains(.variable(name)) { return 1 }
            return (a + b).contains { $0.contains { if case .function(let f, let u) = $0 { return f.isTrigonometric && u.depends(on: name) } else { return false } } } ? 3 : 2
        }
        let counting = (a + b).reduce(into: Set<String>()) { $0.formUnion($1.countingLetters) }
        let order = shared.subtracting(counting).sorted().map { (rank($0), $0) }.sorted { $0 < $1 }.map(\.1)
        let isProduct = [a, b].contains { sides in sides.contains(where: \.isZero) && sides.contains { $0.unsigned.1.factors.filter { !$0.variables.isEmpty }.count > 1 } }
        for v in order.prefix(2) {
            let (result, isFixed) = relate(a, b, v, all)
            // a = 0 solves a(1+x) = 0 and a(1+2x) = 0 for every x. The other letters tell them apart.
            if result != .unknown, isFixed || isProduct, order.contains(where: { $0 != v && isDifferent(relate(a, b, $0, all).result) }) { return .different(extra: [], lost: []) }
            if result != .unknown { return result }
        }
        return .unknown
    }

    private func isDifferent(_ result: Implication) -> Bool {
        if case .different = result { return true } else { return false }
    }

    /// `isFixed`: the values of `v` in the first equation do not depend on the other letters.
    private func relate(_ a: [Expr], _ b: [Expr], _ v: String, _ all: Set<String>) -> (result: Implication, isFixed: Bool) {
        let whole = Compare.integerNames(a + b), letters = all.subtracting([v]).sorted()
        var isNarrower = false, isWider = false, isPartly = false, hadShared = false, negativeOnly = true, isExcluded = false, seen = 0, endless = 0, roots: Set<Double>?, isFixed = true
        func look(_ sample: Env, _ lanes: [Int], until limit: Int = 4) {
            // \sin(kL) = 0 has no end of solutions for k, whatever L is: no need to look at that many times.
            // Two samples that say no are enough.
            for lane in lanes where seen < limit && (seen > 0 || endless < 3) && !(seen > 1 && (isPartly || isWider && isNarrower)) {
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
                if first == nil, second == nil { endless += 1 }
                // \sin\theta = a/b has no end of solutions, \theta = \arcsin(a/b) is one of them.
                if first == nil || second == nil, let values = first ?? second, !values.isEmpty {
                    seen += 1
                    if values.allSatisfy({ holds(first == nil ? a : b, $0) }) { hadShared = true } else { isPartly = true }
                    continue
                }
                guard let p = first, let q = second, !p.isEmpty || !q.isEmpty else { continue }
                seen += 1
                if roots == nil { roots = Set(p) }
                if roots != Set(p) { isFixed = false }
                // K = \sqrt{x^{2}+1} says nothing about x for a negative K.
                if p.isEmpty {
                    isExcluded = true
                    continue
                }
                for value in q { if holds(a, value) { hadShared = true } else { isWider = true } }
                for value in p where !holds(b, value) {
                    isNarrower = true
                    if value > -1e-9 || !q.contains(where: { $0 > 0 }) { negativeOnly = false }
                }
                if isNarrower, isWider { isPartly = true }
            }
        }
        if let env = Env.focused(on: a + b, Set(letters), whole) { look(env, [0, 3, 5], until: 2) }
        let positive = Env.sample(letters, integers: whole)
        look(positive, [0, 3, 5])
        look(Env.sample(letters, integers: whole, in: .small), [1, 4])
        // c^{2}v^{2} = -g needs a negative g, but no negative c.
        let first = seen
        for name in letters.prefix(5) where seen < 2 && letters.count > 1 && !whole.contains(name) {
            var sample = positive
            if let value = positive[name] { sample.set(name, value * Lanes(-1)) }
            look(sample, [0, 3, 5])
        }
        if seen == first { look(Env.sample(letters, integers: whole, in: .both), [2, 5]) }
        // Narrow domains, as in x = \sqrt{K^{2}-1}
        if seen < 2 {
            look(positive, [1, 2, 4, 6, 7])
            look(Env.sample(letters, integers: whole, in: .both), [0, 4, 6])
        }
        isFixed = isFixed && roots != nil
        guard seen >= 2 else { return (.unknown, isFixed) }
        if isPartly || isWider && isNarrower || !hadShared { return (.different(extra: [], lost: []), isFixed) }
        if isWider || isExcluded && !isNarrower { return (.wider(extra: []), isFixed) }
        return (isNarrower ? .narrower(lost: [], isNegativeOnly: negativeOnly) : .equivalent, isFixed)
    }
}
