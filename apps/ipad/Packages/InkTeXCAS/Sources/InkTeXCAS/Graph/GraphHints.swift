import Foundation
#if canImport(CoreGraphics)
import CoreGraphics
#endif

extension CurveFit {
    /// Which way a straight line goes.
    struct Direction {
        let isRising, isFalling: Bool

        /// `nil` for a curve that bends.
        init?(_ trace: Trace) {
            let all = zip(trace.u, trace.v).flatMap { u, v in (0..<8).map { (u: u[$0], v: v[$0]) } }.filter { $0.u.isFinite }.sorted { $0.u < $1.u }
            guard let first = all.first, let last = all.last, last.u - first.u > 20 else { return nil }
            let slope = (last.v - first.v) / (last.u - first.u)
            guard all.allSatisfy({ abs($0.v - first.v - slope * ($0.u - first.u)) < 0.07 * hypot(last.u - first.u, last.v - first.v) }) else { return nil }
            (isRising, isFalling) = (slope > 0.1, slope < -0.1)
        }
    }
}

extension GraphPage {
    // MARK: What it looks like instead

    /// Close relatives of the label first: a turned sign or a mixed-up function is the usual slip.
    func suggestion(for function: GraphFunction, _ trace: CurveFit.Trace, _ scale: CurveFit.Scale) -> (function: GraphFunction, fit: CurveFit)? {
        let x = Expr.variable(function.variable)
        let isTrigonometric = function.expr.contains { if case .function(let name, _) = $0 { return name.isTrigonometric } else { return false } }
        func call(_ name: MathFunction) -> Expr { .function(name, x) }
        let waves = [call(.sin), call(.cos), .negative(call(.sin)), .negative(call(.cos)), call(.tan)]
        let square = x ^ 2, cube = x ^ 3, up = Expr.power(.e, x), down = Expr.power(.e, .negative(x))
        let shapes: [Expr] = [
            x, .negative(x), x + .one, x - .one, .negative(x) + .one, .negative(x) - .one,
            square, .negative(square), square + .one, square - .one, .negative(square) + .one, .negative(square) - .one,
            cube, .negative(cube), up, down, .negative(up), call(.ln), .sqrt(x), .one / x, call(.abs), .negative(call(.abs)),
        ]
        for group in [Self.relatives(of: function.expr), isTrigonometric ? waves : [], shapes, isTrigonometric ? [] : waves] {
            var best: (function: GraphFunction, fit: CurveFit)?
            for candidate in group where candidate != function.expr {
                let new = function.with(candidate), fit = CurveFit(new, to: trace, scale: scale)
                if fit.error < 0.07, fit.error < (best.map { $0.fit.error - 1e-6 } ?? .infinity) { best = (new, fit) }
            }
            if let best { return best }
        }
        return nil
    }

    /// The function with one or two signs turned, or with sine and cosine swapped.
    static func relatives(of e: Expr) -> [Expr] {
        func flipped(_ e: Expr) -> [Expr] {
            var result: [Expr] = []
            if case .sum(let terms) = e {
                // `x-1` is a more usual slip for `x+1` than `-x+1`.
                for i in terms.indices.reversed() { result.append(.sum(terms.enumerated().map { $0 == i ? $1.negated : $1 })) }
            }
            let children = e.children
            for i in children.indices {
                for new in flipped(children[i]) { result.append(e.with(children.enumerated().map { $0 == i ? new : $1 })) }
            }
            return result
        }
        let swapped = e.map { part in
            switch part {
            case .function(.sin, let a): return .function(.cos, a)
            case .function(.cos, let a): return .function(.sin, a)
            default: return part
            }
        }
        let once = Array(flipped(e).prefix(12))
        var all = [e.negated, swapped, swapped.negated] + once + once.map(\.negated)
        if once.count <= 4 { all += once.flatMap { flipped($0).prefix(4) } }
        var seen: Set<Expr> = [e]
        return all.filter { seen.insert($0).inserted }.prefix(40).map { $0 }
    }

    // MARK: Why it does not fit

    /// The clearest difference between the label and the drawing, in words.
    func reason(_ function: GraphFunction, _ curve: [CGPoint]) -> String {
        let ordered = curve.sorted { $0.x < $1.x }
        guard let first = ordered.first, let last = ordered.last else { return "" }
        let width = Double(last.x - first.x), rise = Double(first.y - last.y), height = Double(frame.height)
        // How far the middle lies above the straight line between the ends.
        let middle = ordered[ordered.count / 2]
        let onChord = first.y + (last.y - first.y) * (middle.x - first.x) / max(last.x - first.x, 1)
        let bulge = Double(onChord - middle.y)
        let isStraight = abs(bulge) < 0.05 * max(height, width) && Graph.distance(first, last) > 0.95 * Graph.length(Graph.resample(ordered, 24))
        let parts = function.coefficients
        if function.degree == 1 {
            guard isStraight else { return "Your curve bends, but this is a straight line." }
            let slope = Expr(parts[1]).latex
            if !parts[1].isNegative, rise < -0.1 * width { return "Your line falls, but a slope of $\(slope)$ rises." }
            if parts[1].isNegative, rise > 0.1 * width { return "Your line rises, but a slope of $\(slope)$ falls." }
            return "Your line crosses the $y$ axis in the wrong place: it should be at $\(Expr(parts[0]).latex)$."
        }
        if function.degree == 2 {
            if isStraight { return "Your line is straight, but this is a parabola." }
            if !parts[2].isNegative, bulge > 0 { return "Your curve opens downwards, but this parabola opens upwards." }
            if parts[2].isNegative, bulge < 0 { return "Your curve opens upwards, but this parabola opens downwards." }
        }
        // Where the drawing crosses the y axis.
        let start = function.value(at: 0)
        if start.isFinite, let crossing = curve.min(by: { abs($0.x - axes.origin.x) < abs($1.x - axes.origin.x) }),
           abs(crossing.x - axes.origin.x) < 0.08 * frame.width {
            let drawn = Double(axes.origin.y - crossing.y), isAtZero = abs(drawn) < 0.09 * height, value = Solver.written(start).latex
            if isAtZero, abs(start) > 1e-9 { return "Your curve goes through the origin, but this starts at $\(value)$." }
            if !isAtZero, abs(start) < 1e-9 { return "Your curve misses the origin, but this goes through it." }
            if !isAtZero, drawn * start < 0 { return "At $x=0$ your curve is on the wrong side of the axis." }
        }
        if let vertex = function.vertex, let turn = curve.min(by: { parts[2].isNegative ? $0.y < $1.y : $0.y > $1.y }), vertex.x.double * Double(turn.x - axes.origin.x) < 0 {
            return "The vertex of your parabola is \(turn.x > axes.origin.x ? "right" : "left") of the $y$ axis, but this one has it on the other side."
        }
        return "Your curve has a different shape."
    }

    /// Where the numbers on the axes contradict the label, though the shape may be right.
    func conflictWithNumbers(_ function: GraphFunction, _ trace: CurveFit.Trace, _ scale: CurveFit.Scale) -> String? {
        // Neither numbers nor curves are drawn to the point.
        func isFar(_ a: Double, _ b: Double, pointsPerUnit: Double) -> Bool { abs(a - b) > 0.4 && abs(a - b) * pointsPerUnit > 13 }
        if let up = scale.y, let drawn = trace.start.map({ $0 / up }) {
            let start = function.value(at: 0)
            if start.isFinite, isFar(start, drawn, pointsPerUnit: up) {
                return "By your numbers this curve crosses the $y$ axis near $\(Self.rough(drawn))$, but this function starts at $\(Solver.written(start).latex)$."
            }
        }
        if let units = scale.x {
            let all = zip(trace.u, trace.v).flatMap { u, v in (0..<8).map { (u: u[$0], v: v[$0]) } }.filter { $0.u.isFinite }
            let zeros = zip(all, all.dropFirst()).compactMap { a, b in a.v * b.v < 0 ? (a.u - a.v * (b.u - a.u) / (b.v - a.v)) * units : nil }
            let own = Scan.run(function.expr, function.variable, Env()).roots
            if let zero = zeros.first(where: { zero in !own.contains { !isFar($0, zero, pointsPerUnit: 1 / units) } }) {
                return "By your numbers this curve crosses the $x$ axis near $\(Self.rough(zero))$, but this function is not zero there."
            }
        }
        return nil
    }

    private static func rough(_ value: Double) -> String {
        let half = (value * 2).rounded() / 2
        return Solver.written(half).latex.contains("frac") ? String(half) : Solver.written(half).latex
    }

    // MARK: Ghost

    /// The labelled function with the scale of the drawing, cut off at the frame.
    func ghost(_ function: GraphFunction, _ id: UInt64, _ scale: CurveFit) -> GraphChecker.Ghost? {
        let room = frame.insetBy(dx: -4, dy: -4), xs = Array(stride(from: axes.left, through: axes.right, by: 2))
        var pieces: [[CGPoint]] = [], piece: [CGPoint] = [], env = Env()
        env.push(function.variable, Lanes(0))
        for start in stride(from: 0, to: xs.count, by: 8) {
            var at = Eight.zero
            for k in 0..<min(8, xs.count - start) { at[k] = Double(xs[start + k] - axes.origin.x) * scale.x }
            env.set(function.variable, Lanes(v: at, e: .zero))
            let values = function.expr.lanes(&env).v
            for k in 0..<min(8, xs.count - start) {
                let value = values[k] * scale.y, point = CGPoint(x: xs[start + k], y: axes.origin.y - CGFloat(value.isFinite ? value : 1e6))
                if value.isFinite, room.contains(point) { piece.append(point); continue }
                if piece.count > 3 { pieces.append(piece) }
                piece = []
            }
        }
        if piece.count > 3 { pieces.append(piece) }
        return pieces.isEmpty ? nil : GraphChecker.Ghost(id: id, pieces: pieces)
    }
}
