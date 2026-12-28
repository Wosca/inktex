import Foundation
#if canImport(CoreGraphics)
import CoreGraphics
#endif

/// How well a function fits a drawn curve. A drawing without numbers has no scale, so any stretch along the axes is
/// allowed. What is left is shape: which way a line falls, which way a parabola opens, where a wave starts.
struct CurveFit {
    /// Typical distance to the drawn curve as a share of its height. Infinite if no stretch works at all.
    var error = Double.infinity
    /// Units per point along x, and points per unit along y.
    var x = 0.02
    var y = 50.0

    /// The scale that numbers on the axes give, where there are any.
    struct Scale: Equatable {
        var x: Double?
        var y: Double?
    }

    /// A drawn curve in points from the origin, upwards positive.
    struct Trace {
        let u, v: [Eight]
        let count: Int
        /// The longer half of the x axis, the height of the graph and of the curve.
        let reach, height, size: Double
        /// Height of the curve over the origin, if it passes there.
        let start: Double?

        init(_ curve: [CGPoint], _ axes: Graph.Axes) {
            let us = curve.map { Double($0.x - axes.origin.x) }, vs = curve.map { Double(axes.origin.y - $0.y) }
            func packed(_ all: [Double]) -> [Eight] {
                stride(from: 0, to: all.count, by: 8).map { i in
                    var lanes = Eight(repeating: .nan)
                    for k in 0..<min(8, all.count - i) { lanes[k] = all[i + k] }
                    return lanes
                }
            }
            (u, v, count) = (packed(us), packed(vs), us.count)
            reach = Double(max(axes.right - axes.origin.x, axes.origin.x - axes.left))
            height = Double(axes.frame.height)
            size = max((vs.max() ?? 0) - (vs.min() ?? 0), 0.3 * height)
            let crossing = us.indices.min { abs(us[$0]) < abs(us[$1]) }
            start = crossing.flatMap { abs(us[$0]) < 0.05 * Double(axes.frame.width) ? vs[$0] : nil }
        }
    }

    init() {}
    private init(error: Double, x: Double, y: Double) { (self.error, self.x, self.y) = (error, x, y) }

    init(_ function: GraphFunction, to trace: Trace, scale: Scale = Scale()) {
        guard !Self.isOnWrongSide(function, trace) else { return }
        var best = CurveFit()
        func attempt(_ units: Double) {
            // Nobody draws exactly through the origin.
            for shift in [0, -0.03, 0.03] where !Deadline.isOver {
                let candidate = Self.stretched(function, trace, units, shift: shift * trace.reach, y: scale.y)
                if candidate.error < best.error { best = candidate }
            }
        }
        if let known = scale.x {
            for i in -4...4 { attempt(known * pow(2, Double(i) / 16)) }
        } else {
            // The longer half of the x axis is 1 to 16 units long.
            for i in 0...48 { attempt(pow(2, Double(i) / 12) / trace.reach) }
            let coarse = best.x
            if best.error.isFinite { for i in -4...4 where i != 0 { attempt(coarse * pow(2, Double(i) / 60)) } }
        }
        self = best
    }

    /// A long enough x axis would hide where a line starts, so its height at x = 0 is compared on its own.
    private static func isOnWrongSide(_ function: GraphFunction, _ trace: Trace) -> Bool {
        guard function.coefficients.count == 2, let start = trace.start else { return false }
        let drawn = start / trace.height, expected = function.coefficients[0].double
        return expected == 0 ? abs(drawn) > 0.1 : abs(drawn) > 0.06 && drawn * expected < 0
    }

    /// The best stretch along y for a given scale along x.
    private static func stretched(_ function: GraphFunction, _ trace: Trace, _ units: Double, shift: Double, y: Double?) -> CurveFit {
        var env = Env()
        env.push(function.variable, Lanes(0))
        var n = 0.0, g1 = 0.0, g2 = 0.0, gv = 0.0, v1 = 0.0, v2 = 0.0
        for (u, v) in zip(trace.u, trace.v) {
            env.set(function.variable, Lanes(v: (u + shift) * units, e: .zero))
            let g = function.expr.lanes(&env).v, usable = Lanes.magnitude(g) .< 1e6
            let a = g.replacing(with: 0, where: .!usable), b = v.replacing(with: 0, where: .!usable)
            n += Eight.one.replacing(with: 0, where: .!usable).sum()
            (g1, g2, gv, v1, v2) = (g1 + a.sum(), g2 + (a * a).sum(), gv + (a * b).sum(), v1 + b.sum(), v2 + (b * b).sum())
        }
        let missing = Double(trace.count) - n
        guard n > 8, missing * 8 < Double(trace.count) else { return CurveFit() }
        // y = 0
        guard g2 > 0 else { return CurveFit(error: (v2 / n).squareRoot() / trace.size, x: units, y: y ?? 50) }
        let slack = 0.04 * trace.height
        var up = 0.0, k = 0.0
        for _ in 0..<3 {
            k = (gv - up * g1) / g2
            if let y { k = min(1.2 * y, max(y / 1.2, k)) }
            up = min(slack, max(-slack, (v1 - k * g1) / n))
        }
        guard k > 0 else { return CurveFit() }
        let rest = v2 + n * up * up + k * k * g2 - 2 * up * v1 - 2 * k * gv + 2 * up * k * g1
        return CurveFit(error: (max(0, rest) / n).squareRoot() / trace.size + 0.5 * missing / Double(trace.count), x: units, y: k)
    }
}

/// The function of a label such as `y = 2x + 1` or `v(t) = 3t`.
struct GraphFunction: Equatable {
    let expr: Expr
    let variable: String
    /// What stands before it, with the sign: `y=`.
    let left: String
    /// Constant first; empty if it is not a polynomial.
    let coefficients: [Rational]

    init(_ expr: Expr, variable: String = "x", left: String = "y=") {
        (self.expr, self.variable, self.left) = (expr, variable, left)
        let algebra = Algebra()
        if let form = algebra.form(expr), let bottom = form.bottom.constant, let scale = bottom.inverse {
            let parts = form.top.coefficients(in: algebra.atom(.variable(variable))).map(\.constant)
            coefficients = parts.contains(nil) ? [] : parts.map { $0! * scale }
        } else { coefficients = [] }
    }

    var latex: String { left + expr.latex }
    var degree: Int? { coefficients.isEmpty ? nil : coefficients.count - 1 }

    func with(_ expr: Expr) -> GraphFunction { GraphFunction(expr, variable: variable, left: left) }

    /// Its value, with the room that rounded numbers leave.
    func exactValue(at x: Expr) -> (value: Double, error: Double) {
        let value = expr.replacing(variable, with: x)
        var env = Env()
        env.rough = value.decimals
        let lanes = value.lanes(&env)
        return (lanes.v[0], lanes.e[0])
    }

    func value(at x: Double) -> Double { exactValue(at: .number(Rational(x, places: 12) ?? .zero)).value }

    /// Where it turns, for a parabola.
    var vertex: (x: Rational, y: Rational)? {
        guard degree == 2 else { return nil }
        let (c, b, a) = (coefficients[0], coefficients[1], coefficients[2])
        guard let half = (a * 2).inverse else { return nil }
        let x = -b * half
        return (x, (a * x + b) * x + c)
    }
}
