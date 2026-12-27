import Foundation

/// All solutions of an equation such as `\sin 2x = \frac{1}{2}`. They repeat forever, so those of one period stand for the rest.
struct Cycle: Equatable {
    var period: Double
    /// From zero up to the period, in order.
    var roots: [Double]
    /// Half a unit of the last digit, for values with a decimal point.
    var error = 0.0

    /// How far apart two numbers for the same solution may be. Fast oscillations such as `\sin 1000t` have all their solutions close together.
    var slack: Double { Cycle.slack(period) }
    static func slack(_ period: Double) -> Double { 1e-6 * min(1, period) }

    /// The same solutions over several periods.
    func repeated(_ count: Int) -> [Double] { (0..<count).flatMap { k in roots.map { $0 + Double(k) * period } } }

    func contains(_ value: Double, within allowed: Double = 0) -> Bool {
        roots.contains { root in
            let turns = (value - root) / period
            return abs(turns - turns.rounded()) * period <= max(2 * slack, allowed, error * 1.2)
        }
    }

    /// The shortest shift that turns every solution into another one: \pi for `\tan x = 1` and for `\sin x = 0`.
    var step: Double {
        for n in stride(from: min(24, roots.count), to: 1, by: -1) where roots.count % n == 0 && roots.allSatisfy({ contains($0 + period / Double(n)) }) { return period / Double(n) }
        return period
    }

    /// Whether one period is so many times the other that nobody compares them turn by turn: `x = 10^{7}\pi n` for `\sin x = 0`.
    static func areFar(_ a: Double, _ b: Double) -> Bool { !(max(a, b) < 1000 * min(a, b)) }

    /// The shortest period that two of them share, if there is one within reason.
    static func common(_ a: Double, _ b: Double) -> Double? {
        let (long, short) = (max(a, b), min(a, b))
        guard short > 1e-9, !areFar(a, b) else { return nil }
        return (1...24).lazy.map { long * Double($0) }.first { whole in
            let turns = whole / short
            return abs(turns - turns.rounded()) < 1e-7 * max(1, turns)
        }
    }

    /// Solutions of `self` that `other` lacks, solutions that it has too much, and one shared period.
    func compare(_ other: Cycle) -> (missing: [Double], extra: [Double], shared: Int, period: Double)? {
        guard let whole = Cycle.common(period, other.period) else { return nil }
        let all = repeated(Int(clamped: (whole / period).rounded())), others = other.repeated(Int(clamped: (whole / other.period).rounded()))
        guard all.count <= 200, others.count <= 200 else { return nil }
        let missing = all.filter { !other.contains($0, within: error) }, extra = others.filter { !contains($0, within: other.error) }
        return (missing, extra, all.count - missing.count, whole)
    }
}

/// Finds the solutions of equations in which the unknown only stands inside of sine, cosine and tangent, and of lines such as `x = \frac{\pi}{6}+2\pi n`.
struct Cycles {
    let x: String
    static let counters: Set<String> = ["n", "k", "m", "N", "K", "l", "z", "\\ell"]

    /// Whether `x` stands inside of such functions only.
    static func isWave(_ sides: [Expr], _ x: String) -> Bool {
        var isSeen = false
        let rest = sides.map { $0.map { node -> Expr in
            if case .function(let name, let u) = node, name.isTrigonometric, u.depends(on: x) {
                isSeen = true
                return .one
            }
            return node
        } }
        return isSeen && !rest.contains { $0.depends(on: x) }
    }

    /// A counter such as `n`, if a claim has one besides the unknown.
    static func hasCounter(_ claim: Claim) -> Bool { !claim.variables.isDisjoint(with: counters) }

    func cycle(_ claim: Claim) -> Cycle? {
        switch claim {
        case .chain(let chain):
            guard chain.isEquation else { return nil }
            let others = chain.variables.subtracting([x])
            if others.isEmpty { return Self.isWave(chain.exprs, x) ? wave(chain.exprs[0], chain.exprs[1]) : nil }
            guard others.count == 1, let n = others.first, Self.counters.contains(n), chain.exprs.contains(where: { $0.depends(on: x) }) else { return nil }
            let (l, r) = (chain.exprs[0], chain.exprs[1])
            if l.hasPlusMinus || r.hasPlusMinus { return cycle(.any([1, -1].map { .chain(Chain(l.withSign($0), .equal, r.withSign($0))) })) }
            return family(l, r, n)
        case .any(let all):
            var result: Cycle?
            for part in all {
                guard let next = cycle(part) else { return nil }
                guard let last = result else { result = next; continue }
                guard let whole = Cycle.common(last.period, next.period) else { return nil }
                let roots = last.repeated(Int(clamped: (whole / last.period).rounded())) + next.repeated(Int(clamped: (whole / next.period).rounded()))
                result = Cycle(period: whole, roots: Self.tidy(roots, whole), error: max(last.error, next.error))
            }
            return result
        default: return nil
        }
    }

    /// Into one period, in order, each once.
    private static func tidy(_ roots: [Double], _ period: Double) -> [Double] {
        var result: [Double] = []
        let slack = Cycle.slack(period)
        for root in roots.map({ root -> Double in
            let rest = root - (root / period).rounded(.down) * period
            return period - rest < slack ? 0 : rest
        }).sorted() where result.last.map({ root - $0 > 2 * slack }) ?? true { result.append(root) }
        return result
    }

    /// `x = \frac{\pi}{6}+2\pi n`, `2x = (-1)^{n}\frac{\pi}{6}+n\pi`
    private func family(_ left: Expr, _ right: Expr, _ n: String) -> Cycle? {
        func gap(_ value: Double) -> Eight {
            var env = Env()
            env.push(x, Lanes(value))
            env.push(n, Lanes(v: Eight(0, 1, 2, 3, 4, 5, 6, 7), e: .zero))
            return left.lanes(&env).v - right.lanes(&env).v
        }
        let (zero, one, two) = (gap(0), gap(1), gap(2)), slope = one - zero
        // Linear in the unknown
        for i in 0..<8 {
            let bend = abs(two[i] - one[i] - slope[i]), size = abs(slope[i])
            guard zero[i].isFinite, size > 1e-12, bend < 1e-9 * max(1, size) else { return nil }
        }
        let values = (0..<8).map { -zero[$0] / slope[$0] }, allowed = 1e-9 * max(1, abs(values[7]))
        /// Whether `s` more in the counter always adds the same.
        func repeats(_ s: Int) -> Bool {
            let step = values[s] - values[0]
            return (0..<(8 - s)).allSatisfy { abs(values[$0 + s] - values[$0] - step) < allowed }
        }
        guard let s = (1...3).first(where: repeats), case let period = abs(values[s] - values[0]), period > 1e-9 else { return nil }
        var env = Env()
        env.rough = left.decimals.union(right.decimals)
        env.push(x, Lanes(0))
        env.push(n, Lanes(0))
        let isRounded = left.hasDecimals || right.hasDecimals
        return Cycle(period: period, roots: Self.tidy(Array(values[..<s]), period), error: isRounded ? left.lanes(&env).e[0] + right.lanes(&env).e[0] : 0)
    }

    private func wave(_ left: Expr, _ right: Expr) -> Cycle? {
        var periods: [Double] = [], isLinear = true
        for side in [left, right] {
            side.visit { node in
                guard case .function(let name, let u) = node, name.isTrigonometric, u.depends(on: x) else { return }
                var env = Env()
                env.push(x, Lanes(v: Eight(0, 1, 2, 5, -3, 0, 0, 0), e: .zero))
                let v = u.lanes(&env).v, slope = v[1] - v[0]
                guard abs(slope) > 1e-9, abs(v[2] - v[0] - 2 * slope) < 1e-9 * (1 + abs(v[2])), abs(v[3] - v[0] - 5 * slope) < 1e-9 * (1 + abs(v[3])), abs(v[4] - v[0] + 3 * slope) < 1e-9 * (1 + abs(v[4])) else {
                    isLinear = false
                    return
                }
                periods.append((name == .tan || name == .cot ? 1 : 2) * .pi / abs(slope))
            }
        }
        guard isLinear, let first = periods.first else { return nil }
        var whole = first
        for period in periods.dropFirst() {
            guard let common = Cycle.common(whole, period) else { return nil }
            whole = common
        }
        let waves = whole / periods.min()!
        guard waves <= 48 else { return nil }
        var roots: [Double] = []
        for sign in left.hasPlusMinus || right.hasPlusMinus ? [1, -1] : [1] {
            guard let found = zeros(left.withSign(sign), right.withSign(sign), whole, max(256, Int(clamped: waves.rounded(.up)) * 64)) else { return nil }
            roots += found
        }
        guard roots.count <= 96 else { return nil }
        return Cycle(period: whole, roots: Self.tidy(roots, whole))
    }

    /// The zeros of `left - right` over one period; `nil` if it is zero everywhere.
    private func zeros(_ left: Expr, _ right: Expr, _ period: Double, _ count: Int) -> [Double]? {
        var env = Env()
        env.push(x, Lanes(0))
        let gap = left - right
        func at(_ points: Eight) -> Lanes {
            env.set(x, Lanes(v: points, e: .zero))
            return gap.lanes(&env)
        }
        let count = (count + 7) / 8 * 8, width = period / Double(count)
        func place(_ i: Int) -> Double { (Double(i) + 0.3713) * width }
        var values: [Double] = []
        for start in stride(from: -8, to: count + 8, by: 8) {
            if Deadline.isOver { return nil }
            var points = Eight.zero
            for i in 0..<8 { points[i] = place(start + i) }
            let y = at(points)
            for i in 0..<8 { values.append(y.v[i].isFinite ? y.v[i] : .nan) }
        }
        let size = values.reduce(0) { $1.isNaN ? $0 : max($0, min(abs($1), 1e6)) }
        guard size > 1e-9 else { return nil }
        var result: [Double] = []
        func add(_ root: Double, _ tolerance: Double) {
            var root = root
            for near in [Rational(near: root / .pi, largestDivisor: 72, tolerance: tolerance).map { $0.double * .pi }, Rational(near: root, largestDivisor: 60, tolerance: tolerance).map(\.double)] {
                if let near, abs(at(Eight(repeating: near)).v[0]) <= 1e-12 * max(1, size) { root = near; break }
            }
            if Solver.holds(left, right, x, root) == true { result.append(root) }
        }
        for k in 7...(count + 7) {
            if k & 3 == 0, Deadline.isOver { return nil }
            let (i, a, b) = (k - 8, values[k], values[k + 1])
            guard !a.isNaN else { continue }
            if !b.isNaN, a * b < 0 {
                var (low, high) = (place(i), place(i + 1))
                for _ in 0..<17 {
                    let step = (high - low) / 9
                    var points = Eight.zero
                    for j in 0..<8 { points[j] = low + step * Double(j + 1) }
                    let y = at(points), gap = (0..<8).first { (y.v[$0] > 0) == (b > 0) || y.v[$0] == 0 } ?? 8
                    (low, high) = (low + step * Double(gap), gap == 8 ? high : low + step * Double(gap + 1))
                }
                add((low + high) / 2, 1e-9)
            }
            // Touches zero without crossing it, as \sin x = 1 does.
            let before = values[k - 1]
            if !before.isNaN, !b.isNaN, before * a > 0, a * b > 0, abs(a) < abs(before), abs(a) <= abs(b) {
                var (low, high) = (place(i - 1), place(i + 1))
                for _ in 0..<14 {
                    let step = (high - low) / 9
                    var points = Eight.zero
                    for j in 0..<8 { points[j] = low + step * Double(j + 1) }
                    let y = at(points), j = (0..<8).min { abs(y.v[$0]) < abs(y.v[$1]) }!
                    (low, high) = (points[j] - step, points[j] + step)
                }
                if abs(at(Eight(repeating: (low + high) / 2)).v[0]) <= 1e-10 * size { add((low + high) / 2, 1e-5) }
            }
        }
        return result
    }
}
