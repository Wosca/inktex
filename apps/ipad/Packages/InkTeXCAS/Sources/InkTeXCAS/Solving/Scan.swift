import Foundation

/// Looks for the zeros of a function of one variable by its values, for equations that no exact method covers.
struct Scan {
    var roots: [Double] = []
    /// Poles and the ends of stretches where the function is undefined.
    var breaks: [Double] = []
    var isZeroEverywhere = false
    /// More roots than anyone would list, as for `\sin x = 0`.
    var hasMany: Bool { roots.count > Self.many }
    static let many = 12

    /// Dense around zero, wide outside, with all the round numbers that answers tend to be.
    private static let grid: [Double] = {
        let wide = (-190...190).map { sinh(Double($0) / 190 * 5.3) * 0.9973 }
        let round = (-48...48).map { Double($0) / 4 }
        return Array(Set(wide + round)).sorted()
    }()
    private static let batches: [Eight] = stride(from: 0, to: grid.count, by: 8).map { start in
        var x = Eight(repeating: grid[grid.count - 1])
        for i in 0..<8 where start + i < grid.count { x[i] = grid[start + i] }
        return x
    }

    /// `isListed`: all roots are wanted. Otherwise the search ends as soon as there are too many.
    static func run(_ f: Expr, _ x: String, _ env: Env, isListed: Bool = true) -> Scan {
        var env = env, result = Scan()
        env.push(x, Lanes(0))
        func at(_ points: Eight) -> Lanes {
            env.set(x, Lanes(v: points, e: .zero))
            return f.lanes(&env)
        }
        var values: [Double] = [], errors: [Double] = []
        values.reserveCapacity(grid.count + 8)
        errors.reserveCapacity(grid.count + 8)
        for (i, batch) in batches.enumerated() {
            if i & 7 == 0, Deadline.isOver { return result }
            let y = at(batch)
            for i in 0..<8 {
                values.append(y.v[i].isFinite ? y.v[i] : .nan)
                errors.append(y.e[i])
            }
        }
        let n = grid.count
        func isZero(_ i: Int) -> Bool { abs(values[i]) <= errors[i] * 40 + 1e-300 }
        if (0..<n).allSatisfy({ values[$0].isNaN || isZero($0) }) {
            result.isZeroEverywhere = values.prefix(n).contains { !$0.isNaN }
            return result
        }

        /// Narrows an interval eight ways at a time; `pick` tells which gap to keep.
        func narrow(_ a: Double, _ b: Double, _ rounds: Int, _ pick: (Lanes) -> Int) -> (Double, Double) {
            var (a, b) = (a, b)
            for _ in 0..<rounds {
                let step = (b - a) / 9
                guard step > abs(a + b) * 1e-17 + 1e-300 else { break }
                var points = Eight.zero
                for i in 0..<8 { points[i] = a + step * Double(i + 1) }
                let gap = pick(at(points))
                (a, b) = (a + step * Double(gap), gap == 8 ? b : a + step * Double(gap + 1))
            }
            return (a, b)
        }
        func add(_ root: Double) {
            // Prefer the round number next to it.
            var root = root
            if let near = Rational(near: root, largestDivisor: 400, tolerance: 1e-9) { root = near.double }
            if let last = result.roots.last, abs(last - root) <= 1e-7 * max(1, abs(root)) { return }
            result.roots.append(root)
        }
        func size(at root: Double) -> Lanes { at(Eight(repeating: root)) }

        for i in 0..<n where isListed || !result.hasMany {
            if values[i].isNaN {
                if i > 0, !values[i - 1].isNaN { edge(from: grid[i - 1], to: grid[i], isLeftDefined: true) }
                if i + 1 < n, !values[i + 1].isNaN { edge(from: grid[i], to: grid[i + 1], isLeftDefined: false) }
                continue
            }
            if isZero(i) {
                add(grid[i])
                continue
            }
            if i + 1 < n, !values[i + 1].isNaN, !isZero(i + 1), values[i] * values[i + 1] < 0 {
                let isUp = values[i + 1] > 0
                let (a, b) = narrow(grid[i], grid[i + 1], 17) { y in (0..<8).first { (y.v[$0] > 0) == isUp || y.v[$0] == 0 } ?? 8 }
                let y = size(at: (a + b) / 2)
                // Between the two signs there is a zero or a pole.
                if abs(y.v[0]) <= min(abs(values[i]), abs(values[i + 1])) { add((a + b) / 2) } else { result.breaks.append((a + b) / 2) }
            }
            // Touching zero without crossing it, as (x-2)^{2} does.
            if i > 0, i + 1 < n, !values[i - 1].isNaN, !values[i + 1].isNaN, values[i - 1] * values[i] > 0, values[i] * values[i + 1] > 0, abs(values[i]) < abs(values[i - 1]), abs(values[i]) <= abs(values[i + 1]) {
                var (a, b) = (grid[i - 1], grid[i + 1])
                for _ in 0..<14 {
                    let step = (b - a) / 9
                    var points = Eight.zero
                    for k in 0..<8 { points[k] = a + step * Double(k + 1) }
                    let y = at(points)
                    guard let k = (0..<8).min(by: { abs(y.v[$0]) < abs(y.v[$1]) }) else { break }
                    (a, b) = (points[k] - step, points[k] + step)
                }
                var root = (a + b) / 2
                if let near = Rational(near: root, largestDivisor: 200, tolerance: 1e-5) { root = near.double }
                let y = size(at: root)
                if abs(y.v[0]) <= max(y.e[0] * 1e3, 1e-13 * abs(values[i - 1])) { add(root) }
            }
        }

        func edge(from a: Double, to b: Double, isLeftDefined: Bool) {
            let (low, high) = narrow(a, b, 16) { y in (0..<8).first { y.v[$0].isFinite != isLeftDefined } ?? 8 }
            var end = isLeftDefined ? low : high
            if let near = Rational(near: end, largestDivisor: 400, tolerance: 1e-8) { end = near.double }
            result.breaks.append(end)
            let y = size(at: end)
            // At a singular end, as of \ln x at 0, the error is large as well, but so is the value.
            let isSmall = abs(y.v[0]) <= 1e-2
            if y.v[0].isFinite, isSmall, abs(y.v[0]) <= y.e[0] * 40 + 1e-12 { add(end) }
        }
        result.roots.sort()
        return result
    }
}
