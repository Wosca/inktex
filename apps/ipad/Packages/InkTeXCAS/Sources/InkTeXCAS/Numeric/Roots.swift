import Foundation

/// Roots of polynomials in floating point.
enum Roots {
    /// All complex roots, by the iteration of Aberth. Coefficients from the constant up.
    static func all(_ coefficients: [Double]) -> [Complex] {
        var c = coefficients
        while let last = c.last, last == 0 { c.removeLast() }
        guard c.count > 1, c.allSatisfy(\.isFinite) else { return [] }
        // Roots at zero come out exactly.
        let zeros = c.prefix { $0 == 0 }.count
        c.removeFirst(zeros)
        let none = Array(repeating: Complex(0), count: zeros)
        let n = c.count - 1
        if n == 0 { return none }
        if n == 1 { return none + [Complex(-c[0] / c[1])] }
        if n == 2 {
            let (a, b, k) = (c[2], c[1], c[0]), d = b * b - 4 * a * k
            if d < 0 { return none + [Complex(re: -b / (2 * a), im: (-d).squareRoot() / (2 * a)), Complex(re: -b / (2 * a), im: -(-d).squareRoot() / (2 * a))] }
            let q = -(b + (b < 0 ? -1 : 1) * d.squareRoot()) / 2
            return none + (q == 0 ? [Complex(0), Complex(0)] : [Complex(q / a), Complex(k / q)])
        }
        let radius = 1 + c.dropLast().map { abs($0 / c[n]) }.max()!
        var z = (0..<n).map { i -> Complex in
            let angle = 2 * Double.pi * Double(i) / Double(n) + 0.4
            let r = min(radius, 1 + pow(abs(c[0] / c[n]), 1 / Double(n)))
            return Complex(re: r * cos(angle), im: r * sin(angle))
        }
        for _ in 0..<120 {
            var largest = 0.0
            for i in 0..<n {
                var p = Complex(c[n]), slope = Complex(0)
                for k in stride(from: n - 1, through: 0, by: -1) {
                    slope = slope * z[i] + p
                    p = p * z[i] + Complex(c[k])
                }
                guard p.size > 0 else { continue }
                let ratio = p / slope
                var sum = Complex(0)
                for j in 0..<n where j != i { sum = sum + Complex(1) / (z[i] - z[j]) }
                let step = ratio / (Complex(1) - ratio * sum)
                guard step.isFinite else {
                    z[i] = z[i] + Complex(re: 1e-3, im: 1e-3)
                    largest = 1
                    continue
                }
                z[i] = z[i] - step
                largest = max(largest, step.size / max(1e-3, z[i].size))
            }
            if largest < 1e-15 { break }
        }
        return none + z
    }

    /// Real roots without repeats, in order.
    static func real(_ coefficients: [Double]) -> [Double] {
        // Roots near 10^{-6} or 10^{9} are looked for as numbers near 1.
        if let first = coefficients.first, let last = coefficients.last, first != 0, last != 0, coefficients.count > 3 {
            let size = pow(abs(first / last), 1 / Double(coefficients.count - 1))
            if size.isFinite, size < 1e-2 || size > 1e2, case let scaled = coefficients.enumerated().map({ $0.element / last * pow(size, Double($0.offset - coefficients.count + 1)) }), scaled.allSatisfy(\.isFinite) {
                return near(scaled).map { $0 * size }
            }
        }
        return near(coefficients)
    }

    private static func near(_ coefficients: [Double]) -> [Double] {
        let all = all(coefficients)
        // A double root is only known to half the digits, so its two copies drift off the line by that much.
        var result: [Double] = []
        for z in all.filter({ abs($0.im) < 1e-5 * max(1, $0.size) }).sorted(by: { $0.re < $1.re }) {
            var x = z.re
            // Newton steps on the real line.
            for _ in 0..<4 {
                var p = 0.0, slope = 0.0
                for c in coefficients.reversed() { (slope, p) = (slope * x + p, p * x + c) }
                guard slope != 0, (p / slope).isFinite, abs(p / slope) < 1e-3 * max(1, abs(x)) else { break }
                x -= p / slope
            }
            let size = coefficients.enumerated().reduce(0.0) { $0 + abs($1.element) * pow(abs(x), Double($1.offset)) }
            let value = coefficients.reversed().reduce(0.0) { $0 * x + $1 }
            guard abs(value) <= 1e-9 * max(size, 1e-300) else { continue }
            if let last = result.last, abs(last - x) < 1e-5 * max(1, abs(x)) { continue }
            result.append(x)
        }
        return result
    }
}
