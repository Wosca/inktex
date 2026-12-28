import Foundation

/// Matrices of numbers in place of letters. What holds for a few random ones holds for all.
struct MatrixSample {
    typealias Rows = [[Double]]

    enum Value {
        case number(Double)
        /// A multiple of the identity matrix, such as the 2 in `A-2` where it was written as `2I`
        case unit(Double)
        case matrix(Rows)
    }

    /// The size of the square matrices.
    let size: Int
    var values: [String: Value] = [:]
    /// Whether a plain 1 next to a matrix stands for the identity matrix.
    var readsOneAsUnit = false

    static func unit(_ n: Int, _ c: Double = 1) -> Rows { (0..<n).map { i in (0..<n).map { $0 == i ? c : 0 } } }

    /// `nil` if the shapes do not fit, or for anything but matrix algebra.
    func value(_ e: Expr) -> Value? {
        switch e {
        case .number(let a), .decimal(let a, _): return a.isOne && readsOneAsUnit ? .unit(1) : .number(a.double)
        case .variable(let name): return values[name]
        case .negative(let a): return value(a).flatMap { product(.number(-1), $0) }
        case .sum(let all): return all.dropFirst().reduce(value(all[0])) { sum, term in sum.flatMap { a in value(term).flatMap { self.sum(a, $0) } } }
        case .product(let all): return product(all)
        case .quotient(let a, let b):
            if b.isOne { return value(a) }
            guard let below = value(b).map(plain).flatMap({ if case .number(let x) = $0 { return x } else if case .unit(let x) = $0 { return x } else { return nil } }), abs(below) > 1e-9 else { return nil }
            return value(a).flatMap { product(.number(1 / below), $0) }
        case .power(let a, let n):
            guard let n = n.int, abs(n) < 9, let base = value(a) else { return nil }
            switch base {
            case .number(let x): return x == 0 && n <= 0 ? nil : .number(pow(x, Double(n)))
            case .unit(let x): return x == 0 && n <= 0 ? nil : .unit(pow(x, Double(n)))
            case .matrix(let rows):
                guard rows.count == rows[0].count, let part = n < 0 ? Self.inverse(rows) : rows else { return nil }
                return .matrix((0..<abs(n)).reduce(Self.unit(rows.count)) { result, _ in Self.product(result, part)! })
            }
        case .transpose(let a):
            guard case .matrix(let rows)? = value(a) else { return value(a) }
            return .matrix(rows[0].indices.map { j in rows.map { $0[j] } })
        case .determinant(let a):
            if size == 1, case .number? = value(a) { return value(a) }
            guard case .matrix(let rows)? = value(a), rows.count == rows[0].count else { return nil }
            return .number(Self.determinant(rows))
        case .apply("\\operatorname{tr}", 0, let all) where all.count == 1:
            if size == 1, case .number? = value(all[0]) { return value(all[0]) }
            guard case .matrix(let rows)? = value(all[0]), rows.count == rows[0].count else { return nil }
            return .number(rows.indices.reduce(0) { $0 + rows[$1][$1] })
        case .matrix(let rows):
            let all = rows.map { row in row.compactMap { entry -> Double? in if case .number(let x)? = value(entry) { return x } else { return entry.isOne ? 1 : nil } } }
            return zip(all, rows).allSatisfy { $0.count == $1.count } ? .matrix(all) : nil
        default: return e.hasMatrix || e.usesCalculus ? nil : number(e).map(Value.number)
        }
    }

    /// `\sqrt{5}` and `\cos\theta`
    private func number(_ e: Expr) -> Double? {
        var env = Env()
        for name in e.variables {
            guard case .number(let x)? = values[name] else { return nil }
            env.push(name, Lanes(x))
        }
        let x = e.lanes(&env).v[0]
        return x.isFinite ? x : nil
    }

    // MARK: Arithmetic

    /// `x^{T}Ax` is a number, although it comes out as a matrix with one entry.
    private func plain(_ a: Value) -> Value { if case .matrix(let rows) = a, rows.count == 1, rows[0].count == 1 { return .number(rows[0][0]) } else { return a } }

    private func sum(_ a: Value, _ b: Value) -> Value? {
        switch (plain(a), plain(b)) {
        case (.number(let x), .number(let y)): return .number(x + y)
        case (.unit(let x), .unit(let y)): return .unit(x + y)
        case (.matrix(let x), .matrix(let y)): return x.count == y.count && x[0].count == y[0].count ? .matrix(zip(x, y).map { zip($0, $1).map(+) }) : nil
        case (.matrix(let x), .unit(let c)), (.unit(let c), .matrix(let x)): return x.count == x[0].count ? sum(.matrix(x), .matrix(Self.unit(x.count, c))) : nil
        // Ax-b = 0
        case (.matrix(let x), .number(0)), (.number(0), .matrix(let x)): return .matrix(x)
        case (.unit(let x), .number(let y)), (.number(let x), .unit(let y)): return .number(x + y)
        default: return nil
        }
    }

    /// From left to right; `\vec{x}\cdot A\vec{y}` is the dot product of `\vec{x}` and `A\vec{y}`.
    private func product(_ all: [Expr]) -> Value? {
        func column(_ a: Value) -> [Double]? { if case .matrix(let rows) = a, rows.count > 1, rows[0].count == 1 { return rows.map { $0[0] } } else { return nil } }
        var parts: [Value] = []
        for factor in all {
            guard let next = value(factor) else { return nil }
            if let last = parts.last, let whole = product(last, next) { parts[parts.count - 1] = whole } else { parts.append(next) }
        }
        while parts.count > 1 {
            guard let a = column(parts[0]), let b = column(parts[1]), a.count == b.count else { return nil }
            let dot = Value.number(zip(a, b).reduce(0) { $0 + $1.0 * $1.1 })
            parts.replaceSubrange(0..<2, with: [dot])
            if parts.count > 1, let whole = product(parts[0], parts[1]) { parts.replaceSubrange(0..<2, with: [whole]) }
        }
        return parts.first
    }

    private func product(_ a: Value, _ b: Value) -> Value? {
        switch (plain(a), plain(b)) {
        case (.number(let x), .number(let y)): return .number(x * y)
        case (.unit(let x), .number(let y)), (.number(let x), .unit(let y)), (.unit(let x), .unit(let y)): return .unit(x * y)
        case (.number(let x), .matrix(let rows)), (.matrix(let rows), .number(let x)), (.unit(let x), .matrix(let rows)), (.matrix(let rows), .unit(let x)): return .matrix(rows.map { $0.map { $0 * x } })
        case (.matrix(let x), .matrix(let y)): return Self.product(x, y).map(Value.matrix)
        }
    }

    private static func product(_ a: Rows, _ b: Rows) -> Rows? {
        guard a[0].count == b.count else { return nil }
        return a.map { row in b[0].indices.map { j in row.indices.reduce(0) { $0 + row[$1] * b[$1][j] } } }
    }

    private static func inverse(_ a: Rows) -> Rows? {
        let n = a.count
        var columns: [[Double]] = []
        for j in 0..<n {
            guard let x = solution(a, (0..<n).map { $0 == j ? 1 : 0 }) else { return nil }
            columns.append(x)
        }
        return (0..<n).map { i in columns.map { $0[i] } }
    }

    /// The determinant, and the rows in steps with the right sides next to them.
    private static func reduced(_ a: Rows) -> (rows: Rows, determinant: Double) {
        var a = a, d = 1.0
        for k in a.indices {
            let pivot = (k..<a.count).max { abs(a[$0][k]) < abs(a[$1][k]) }!
            if pivot != k { a.swapAt(pivot, k); d = -d }
            d *= a[k][k]
            guard abs(a[k][k]) > 1e-9 else { return (a, 0) }
            for i in (k + 1)..<max(k + 1, a.count) {
                let factor = a[i][k] / a[k][k]
                for j in k..<a[i].count { a[i][j] -= factor * a[k][j] }
            }
        }
        return (a, d)
    }

    static func determinant(_ a: Rows) -> Double { reduced(a).determinant }

    /// The only solution of `ax = b`.
    static func solution(_ a: Rows, _ b: [Double]) -> [Double]? {
        let (rows, d) = reduced(zip(a, b).map { $0 + [$1] })
        guard d != 0 else { return nil }
        var x = [Double](repeating: 0, count: b.count)
        for i in b.indices.reversed() {
            var rest = rows[i][b.count]
            for j in (i + 1)..<max(i + 1, b.count) { rest -= rows[i][j] * x[j] }
            x[i] = rest / rows[i][i]
        }
        return x
    }

    // MARK: Equations

    /// Whether both sides have the same value; `nil` if one of them has none.
    func areEqual(_ a: Expr, _ b: Expr) -> Bool? {
        guard let p = value(a).map(plain), let q = value(b).map(plain) else { return nil }
        func isNear(_ x: Double, _ y: Double) -> Bool { abs(x - y) <= 1e-6 * max(1, abs(x), abs(y)) }
        switch (p, q) {
        case (.number(let x), .number(let y)): return isNear(x, y)
        case (.unit(let x), .unit(let y)), (.unit(let x), .number(let y)), (.number(let x), .unit(let y)): return isNear(x, y)
        case (.matrix(let x), .unit(let c)), (.unit(let c), .matrix(let x)): return x.count == x[0].count ? zip(x.joined(), Self.unit(x.count, c).joined()).allSatisfy(isNear) : nil
        case (.matrix(let x), .number(0)), (.number(0), .matrix(let x)): return x.joined().allSatisfy { isNear($0, 0) }
        case (.matrix(let x), .matrix(let y)): return x.count == y.count && x[0].count == y[0].count ? zip(x.joined(), y.joined()).allSatisfy(isNear) : nil
        default: return nil
        }
    }

    /// Changes the value of `name` so that `a = b` holds, by as little as possible. `false` if the letter stands in a power, or if only zero works.
    mutating func solve(_ a: Expr, _ b: Expr, for name: String) -> Bool {
        guard case .matrix(let shape)? = values[name] else { return false }
        let width = shape[0].count, copy = self
        func rows(_ x: [Double]) -> Rows { shape.indices.map { i in Array(x[(i * width)..<((i + 1) * width)]) } }
        /// All entries of `a-b`
        func gap(_ x: [Double]) -> [Double]? {
            var other = copy
            other.values[name] = .matrix(rows(x))
            switch other.value(.sum([a, .negative(b)])).map(plain) {
            case .matrix(let rows)?: return Array(rows.joined())
            case .number(let d)?: return [d]
            default: return nil
            }
        }
        /// One step to the entries for which the gap is zero. How much it grows with each entry says how far they are away.
        func nearer(_ old: [Double], _ start: [Double], by h: Double) -> [Double]? {
            var slopes: [[Double]] = []
            for k in old.indices {
                var x = old
                x[k] += h
                guard let end = gap(x), end.count == start.count else { return nil }
                slopes.append(zip(end, start).map { ($0 - $1) / h })
            }
            let squares = start.indices.map { i in start.indices.map { j in slopes.reduce(0) { $0 + $1[i] * $1[j] } } }
            guard let weights = Self.solution(squares, start) else { return nil }
            return zip(old, slopes).map { value, slope in value - zip(slope, weights).reduce(0) { $0 + $1.0 * $1.1 } }
        }
        func size(_ gap: [Double]) -> Double { gap.map(abs).max() ?? 0 }
        var x = Array(shape.joined())
        guard var rest = gap(x), rest.count <= x.count else { return false }
        // One step is enough unless the matrix is multiplied with itself, as in \det A = 2. The few solutions of A^{2} = 3A-2E are no good examples.
        for step in 0..<(rest.count == 1 ? 12 : 1) {
            guard let next = nearer(x, rest, by: step == 0 ? 1 : 1e-4), let left = gap(next), next.allSatisfy({ abs($0) < 1e6 }) else { return false }
            (x, rest) = (next, left)
            if size(rest) < 1e-9 || step == 0 && size(rest) < 1e-6 { break }
        }
        guard size(rest) < 1e-6, x.contains(where: { abs($0) > 1e-6 }) else { return false }
        values[name] = .matrix(rows(x))
        return true
    }
}
