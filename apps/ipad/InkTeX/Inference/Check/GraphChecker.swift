import CoreGraphics
import Foundation

/// Finds hand-drawn graphs and checks the equation written next to each curve against the curve's shape.
///
/// The drawing has no scale, so any stretch along the axes is allowed. What is left is shape: which way a line falls,
/// which way a parabola opens, where a wave starts, on which side of zero a curve crosses the axis.
struct GraphChecker {
    struct Label {
        let id: UInt64
        let bounds: CGRect
        let latex: String
    }

    /// The labelled function drawn into the user's own axes.
    struct Ghost: Equatable, Sendable, Identifiable {
        let id: UInt64
        var pieces: [[CGPoint]]
    }

    struct Result: Equatable, Sendable {
        var marks: [UInt64: CheckMark] = [:]
        var ghosts: [Ghost] = []
        /// Everything written as a label of a graph, checked or not. These lines are not steps of a calculation.
        var labels: Set<UInt64> = []
        /// Where the graphs are.
        var frames: [CGRect] = []
    }

    struct Axes: Equatable {
        var origin: CGPoint
        var left, right, top, bottom: CGFloat
        var frame: CGRect { CGRect(x: left, y: top, width: right - left, height: bottom - top) }
    }

    struct Graph {
        var axes: Axes
        var curves: [[CGPoint]] = []
    }

    static func check(ink: [[CGPoint]], labels: [Label]) -> Result {
        let graphs = findGraphs(ink)
        var result = Result()
        result.frames = graphs.filter { !$0.curves.isEmpty }.map(\.axes.frame)
        var pairs: [(label: Label, function: MathExpression, graph: Graph, curve: Int)] = []
        for label in labels {
            guard let graph = graphs.min(by: { $0.axes.frame.gap(to: label.bounds) < $1.axes.frame.gap(to: label.bounds) }),
                  graph.axes.frame.gap(to: label.bounds) < 60 else { continue }
            if let mark = checkAxisName(label, graph.axes) {
                result.labels.insert(label.id)
                result.marks[label.id] = mark
                continue
            }
            guard let function = function(label.latex) else { continue }
            result.labels.insert(label.id)
            guard let curve = graph.curves.indices.min(by: {
                distance(graph.curves[$0], label.bounds) < distance(graph.curves[$1], label.bounds)
            }) else { continue }
            pairs.append((label, function, graph, curve))
        }
        for pair in pairs {
            let curve = pair.graph.curves[pair.curve]
            let own = fit(pair.function, to: curve, pair.graph.axes)
            if own.error < 0.1 {
                result.marks[pair.label.id] = CheckMark(level: .correct)
                continue
            }
            guard own.error > 0.17 else { continue }
            // Two labels that belong to each other's curves.
            if let other = pairs.first(where: { other in
                other.label.id != pair.label.id && other.graph.axes == pair.graph.axes && other.curve != pair.curve
                    && fit(pair.function, to: other.graph.curves[other.curve], other.graph.axes).error < 0.1
                    && fit(other.function, to: curve, pair.graph.axes).error < 0.1
            }) {
                result.marks[pair.label.id] = CheckMark(level: .wrong, hint: "Swap this label with $\(other.label.latex)$.")
                continue
            }
            let likely = suggestion(for: pair.function, curve, pair.graph.axes)
            var hint = reason(pair.function, curve, pair.graph.axes)
            if let likely { hint += " This looks like $\(leftSide(pair.label.latex))=\(likely.latex)$." }
            result.marks[pair.label.id] = CheckMark(level: .wrong, hint: hint)
            let scale = likely?.fit ?? (own.error.isFinite ? own : Fit(x: 4 / Double(pair.graph.axes.frame.width), y: Double(pair.graph.axes.frame.height) / 6))
            if let ghost = ghost(pair.function, pair.label.id, pair.graph.axes, scale: scale) { result.ghosts.append(ghost) }
        }
        return result
    }

    // MARK: Labels

    /// `y = ...` or `f(x) = ...` with only x on the right.
    static func function(_ latex: String) -> MathExpression? {
        guard let line = MathLine(latex: latex), line.steps.count == 1, line.steps[0].count == 1 else { return nil }
        let statement = line.steps[0][0]
        guard statement.isEquation, let left = statement.left?.expression, let right = statement.right?.expression,
              right.variables.isSubset(of: ["x"]), !right.contains(where: { if case .apply = $0 { return true } else { return $0 == .plusMinus } })
        else { return nil }
        switch left {
        case .variable("y"), .apply(_, 0, .variable("x")): return right
        default: return nil
        }
    }

    private static func leftSide(_ latex: String) -> String { latex.split(separator: "=").first.map(String.init) ?? "y" }

    /// An `x` at the end of the upright axis, or a `y` at the end of the level one.
    private static func checkAxisName(_ label: Label, _ axes: Axes) -> CheckMark? {
        let name = label.latex.trimmingCharacters(in: .whitespaces)
        guard name == "x" || name == "y" else { return nil }
        func gap(_ x: CGFloat, _ y: CGFloat) -> CGFloat { label.bounds.gap(to: CGRect(x: x, y: y, width: 0, height: 0)) }
        let level = min(gap(axes.right, axes.origin.y), gap(axes.left, axes.origin.y))
        let upright = min(gap(axes.origin.x, axes.top), gap(axes.origin.x, axes.bottom))
        guard min(level, upright) < 45, abs(level - upright) > 20 else { return nil }
        let expected = level < upright ? "x" : "y"
        return name == expected ? CheckMark(level: .correct)
            : CheckMark(level: .wrong, hint: "The \(expected == "x" ? "horizontal" : "vertical") axis is usually $\(expected)$.")
    }

    // MARK: Axes and curves

    static func findGraphs(_ ink: [[CGPoint]]) -> [Graph] {
        let strokes = ink.filter { $0.count > 1 }
        struct Line { let stroke: Int; let from, to: CGPoint }
        var level: [Line] = [], upright: [Line] = [], corners: [(stroke: Int, axes: Axes)] = []
        for (i, stroke) in strokes.enumerated() {
            let a = stroke[0], b = stroke[stroke.count - 1], chord = distance(a, b)
            if chord >= 90, chord > 0.93 * length(stroke) {
                if abs(b.y - a.y) < 0.18 * abs(b.x - a.x) { level.append(Line(stroke: i, from: a.x < b.x ? a : b, to: a.x < b.x ? b : a)) }
                if abs(b.x - a.x) < 0.18 * abs(b.y - a.y) { upright.append(Line(stroke: i, from: a.y < b.y ? a : b, to: a.y < b.y ? b : a)) }
            } else if let axes = corner(stroke) {
                corners.append((i, axes))
            }
        }

        var graphs: [Graph] = [], used = Set<Int>()
        for corner in corners {
            graphs.append(Graph(axes: corner.axes))
            used.insert(corner.stroke)
        }
        let pairs = level.flatMap { h in upright.map { (h, $0) } }.compactMap { h, v -> (h: Line, v: Line, axes: Axes, size: CGFloat)? in
            let (w, t) = (h.to.x - h.from.x, v.to.y - v.from.y)
            // Where the two cross, with some room for lines that only just miss each other.
            let x = v.from.x + (v.to.x - v.from.x) * ((h.from.y + h.to.y) / 2 - v.from.y) / t
            let y = h.from.y + (h.to.y - h.from.y) * (x - h.from.x) / w
            guard x > h.from.x - 0.12 * w, x < h.to.x + 0.05 * w, y > v.from.y - 0.05 * t, y < v.to.y + 0.12 * t,
                  max(w, t) < 4 * min(w, t) else { return nil }
            let axes = Axes(origin: CGPoint(x: x, y: y), left: min(h.from.x, x), right: h.to.x, top: v.from.y, bottom: max(v.to.y, y))
            return (h, v, axes, w + t)
        }.sorted { $0.size > $1.size }
        for pair in pairs where !used.contains(pair.h.stroke) && !used.contains(pair.v.stroke) {
            // A tick mark or a straight curve is not an axis of its own.
            guard !graphs.contains(where: { $0.axes.frame.insetBy(dx: -10, dy: -10).contains(pair.axes.frame) }) else { continue }
            graphs.append(Graph(axes: pair.axes))
            used.formUnion([pair.h.stroke, pair.v.stroke])
        }

        for (i, stroke) in strokes.enumerated() where !used.contains(i) {
            for g in graphs.indices {
                let frame = graphs[g].axes.frame
                let room = frame.insetBy(dx: -0.15 * frame.width, dy: -0.25 * frame.height)
                let inside = stroke.filter(room.contains).count
                guard inside * 10 >= stroke.count * 9, length(stroke) > 0.4 * min(frame.width, frame.height) else { continue }
                graphs[g].curves.append(resample(stroke, 80))
                break
            }
        }
        return graphs
    }

    /// Both axes in one stroke, like an L.
    private static func corner(_ stroke: [CGPoint]) -> Axes? {
        let a = stroke[0], b = stroke[stroke.count - 1], chord = distance(a, b)
        guard chord > 120, let turn = stroke.max(by: { away($0, a, b) < away($1, a, b) }) else { return nil }
        let first = distance(a, turn), second = distance(turn, b)
        guard min(first, second) > 90, first + second > 0.94 * length(stroke) else { return nil }
        let (up, along) = abs(a.x - turn.x) < abs(b.x - turn.x) ? (a, b) : (b, a)
        guard abs(up.x - turn.x) < 0.18 * abs(up.y - turn.y), abs(along.y - turn.y) < 0.18 * abs(along.x - turn.x),
              up.y < turn.y, along.x > turn.x else { return nil }
        return Axes(origin: turn, left: turn.x, right: along.x, top: up.y, bottom: turn.y)
    }

    private static func away(_ p: CGPoint, _ a: CGPoint, _ b: CGPoint) -> CGFloat {
        abs((b.x - a.x) * (a.y - p.y) - (a.x - p.x) * (b.y - a.y)) / max(distance(a, b), 1)
    }

    private static func distance(_ a: CGPoint, _ b: CGPoint) -> CGFloat { hypot(a.x - b.x, a.y - b.y) }

    private static func distance(_ curve: [CGPoint], _ rect: CGRect) -> CGFloat {
        curve.map { rect.gap(to: CGRect(origin: $0, size: .zero)) }.min() ?? .infinity
    }

    static func length(_ stroke: [CGPoint]) -> CGFloat { zip(stroke, stroke.dropFirst()).reduce(0) { $0 + distance($1.0, $1.1) } }

    static func resample(_ stroke: [CGPoint], _ count: Int) -> [CGPoint] {
        let step = length(stroke) / CGFloat(count - 1)
        guard step > 0 else { return stroke }
        var result = [stroke[0]], walked: CGFloat = 0
        for (a, b) in zip(stroke, stroke.dropFirst()) {
            let size = distance(a, b)
            while result.count < count, walked + size >= step * CGFloat(result.count) - 1e-6 {
                let t = size == 0 ? 0 : (step * CGFloat(result.count) - walked) / size
                result.append(CGPoint(x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t))
            }
            walked += size
        }
        return result
    }

    // MARK: Fitting

    struct Fit {
        /// Typical distance to the drawn curve as a share of its height. Infinite if no stretch works at all.
        var error = Double.infinity
        /// Units per point along x, and points per unit along y.
        var x = 0.02
        var y = 50.0
    }

    static func fit(_ function: MathExpression, to curve: [CGPoint], _ axes: Axes) -> Fit {
        if isOnWrongSide(function, curve, axes) { return Fit() }
        let us = curve.map { Double($0.x - axes.origin.x) }, vs = curve.map { Double(axes.origin.y - $0.y) }
        let reach = Double(max(axes.right - axes.origin.x, axes.origin.x - axes.left)), height = Double(axes.frame.height)
        let size = max((vs.max() ?? 0) - (vs.min() ?? 0), 0.3 * height)
        var best = Fit()
        func attempt(_ span: Double) {
            let scale = span / reach
            // Nobody draws exactly through the origin.
            for shift in [0, -0.03, 0.03] {
                let candidate = stretch(function, us.map { $0 + shift * reach }, vs, scale, size, slack: 0.04 * height)
                if candidate.error < best.error { best = candidate }
            }
        }
        // The longer half of the x axis is 1 to 16 units long.
        for i in 0...48 { attempt(pow(2, Double(i) / 12)) }
        let coarse = best.x * reach
        if best.error.isFinite { for i in -4...4 where i != 0 { attempt(coarse * pow(2, Double(i) / 60)) } }
        return best
    }

    /// A long enough x axis would hide where a line starts, so its height at x = 0 is compared on its own.
    private static func isOnWrongSide(_ function: MathExpression, _ curve: [CGPoint], _ axes: Axes) -> Bool {
        guard let polynomial = Polynomial(function), polynomial.degree == 1,
              let crossing = curve.min(by: { abs($0.x - axes.origin.x) < abs($1.x - axes.origin.x) }),
              abs(crossing.x - axes.origin.x) < 0.05 * axes.frame.width else { return false }
        let drawn = (axes.origin.y - crossing.y) / axes.frame.height, start = polynomial.terms[[:]]?.value ?? 0
        return start == 0 ? abs(drawn) > 0.1 : abs(drawn) > 0.06 && Double(drawn) * start < 0
    }

    /// The best stretch along y for a given scale along x.
    private static func stretch(_ function: MathExpression, _ us: [Double], _ vs: [Double], _ scale: Double, _ size: Double, slack: Double) -> Fit {
        var points: [(g: Double, v: Double)] = [], undefined = 0
        var scope = MathExpression.Scope()
        for (u, v) in zip(us, vs) {
            scope.values["x"] = u * scale
            let g = function.value(scope)
            if g.isFinite, abs(g) < 1e6 { points.append((g, v)) } else { undefined += 1 }
        }
        guard points.count > 8, undefined * 8 < us.count else { return Fit() }
        var shift = 0.0, k = 0.0
        let squares = points.reduce(0) { $0 + $1.g * $1.g }
        guard squares > 0 else {
            // y = 0
            let error = (points.reduce(0) { $0 + $1.v * $1.v } / Double(points.count)).squareRoot() / size
            return Fit(error: error, x: scale, y: 50)
        }
        for _ in 0..<3 {
            k = points.reduce(0) { $0 + $1.g * ($1.v - shift) } / squares
            shift = min(slack, max(-slack, points.reduce(0) { $0 + $1.v - k * $1.g } / Double(points.count)))
        }
        guard k > 0 else { return Fit() }
        let error = (points.reduce(0) { $0 + pow($1.v - shift - k * $1.g, 2) } / Double(points.count)).squareRoot() / size
        return Fit(error: error + 0.5 * Double(undefined) / Double(us.count), x: scale, y: k)
    }

    // MARK: What it looks like instead

    /// Close relatives of the label first: a turned sign or a mixed-up function is the usual slip.
    private static func suggestion(for function: MathExpression, _ curve: [CGPoint], _ axes: Axes) -> (latex: String, fit: Fit)? {
        var relatives: [String] = []
        if let polynomial = Polynomial(function), polynomial.degree > 0, polynomial.terms.count <= 4 {
            let terms = polynomial.ordered
            for mask in 1..<(1 << terms.count) {
                let flipped = terms.enumerated().map { i, term in (term.monomial, mask >> i & 1 == 1 ? -term.coefficient : term.coefficient) }
                var text = ""
                for (monomial, coefficient) in flipped {
                    text += (text.isEmpty ? "" : coefficient.isNegative ? "" : "+") + (coefficient.isNegative ? "-" : "") + Polynomial.latex(monomial, coefficient.magnitude)
                }
                relatives.append(text)
            }
        }
        let trig = function.contains { if case .function(let name, _) = $0 { return ["sin", "cos", "tan"].contains(name) } else { return false } }
        let waves = ["\\sin x", "\\cos x", "-\\sin x", "-\\cos x", "\\tan x"]
        let shapes = [
            "x", "-x", "x+1", "x-1", "-x+1", "-x-1", "x^{2}", "-x^{2}", "x^{2}+1", "x^{2}-1", "-x^{2}+1", "-x^{2}-1", "x^{3}", "-x^{3}",
            "e^{x}", "e^{-x}", "-e^{x}", "\\ln x", "\\sqrt{x}", "\\frac{1}{x}", "|x|", "-|x|",
        ]
        var best: (latex: String, fit: Fit, rank: Int)?
        for (rank, group) in [relatives, trig ? waves : [], shapes, trig ? [] : waves].enumerated() {
            for latex in group {
                guard let candidate = MathParser.expression(latex: latex), candidate != function else { continue }
                let fit = fit(candidate, to: curve, axes)
                if fit.error < 0.07, fit.error < (best?.fit.error ?? .infinity) { best = (latex, fit, rank) }
            }
            if best != nil { break }
        }
        return best.map { ($0.latex, $0.fit) }
    }

    /// The clearest difference between the label and the drawing, in words.
    private static func reason(_ function: MathExpression, _ curve: [CGPoint], _ axes: Axes) -> String {
        let ordered = curve.sorted { $0.x < $1.x }
        guard let first = ordered.first, let last = ordered.last else { return "" }
        let width = Double(last.x - first.x), rise = Double(first.y - last.y), height = Double(axes.frame.height)
        // How far the middle lies above the straight line between the ends.
        let middle = ordered[ordered.count / 2]
        let onChord = first.y + (last.y - first.y) * (middle.x - first.x) / max(last.x - first.x, 1)
        let bulge = Double(onChord - middle.y)
        let isStraight = abs(bulge) < 0.05 * max(height, width) && distance(first, last) > 0.95 * length(resample(ordered, 24))
        if let polynomial = Polynomial(function) {
            let x = polynomial.terms[["x": 1]]?.value ?? 0, square = polynomial.terms[["x": 2]]?.value ?? 0
            if polynomial.degree == 1, isStraight {
                if x > 0, rise < -0.1 * width { return "Your line falls, but a slope of $\(StepChecker.text(x))$ rises." }
                if x < 0, rise > 0.1 * width { return "Your line rises, but a slope of $\(StepChecker.text(x))$ falls." }
                let start = polynomial.terms[[:]]?.value ?? 0
                return "Your line crosses the $y$ axis in the wrong place: it should be at $\(StepChecker.text(start))$."
            }
            if polynomial.degree == 1 { return "Your curve bends, but this is a straight line." }
            if polynomial.degree == 2 {
                if isStraight { return "Your line is straight, but this is a parabola." }
                if square > 0, bulge > 0 { return "Your curve opens downwards, but this parabola opens upwards." }
                if square < 0, bulge < 0 { return "Your curve opens upwards, but this parabola opens downwards." }
            }
        }
        var scope = MathExpression.Scope()
        scope.values["x"] = 0
        let start = function.value(scope)
        // Where the drawing crosses the y axis.
        if start.isFinite, let crossing = curve.min(by: { abs($0.x - axes.origin.x) < abs($1.x - axes.origin.x) }),
           abs(crossing.x - axes.origin.x) < 0.08 * axes.frame.width {
            let drawn = Double(axes.origin.y - crossing.y), isAtZero = abs(drawn) < 0.09 * height
            if isAtZero, abs(start) > 1e-9 { return "Your curve goes through the origin, but this starts at $\(StepChecker.text(start))$." }
            if !isAtZero, abs(start) < 1e-9 { return "Your curve misses the origin, but this goes through it." }
            if !isAtZero, drawn * start < 0 { return "At $x=0$ your curve is on the wrong side of the axis." }
        }
        return "Your curve has a different shape."
    }

    // MARK: Ghost

    /// The labelled function with the scale of the drawing, cut off at the frame.
    private static func ghost(_ function: MathExpression, _ id: UInt64, _ axes: Axes, scale: Fit) -> Ghost? {
        let frame = axes.frame.insetBy(dx: -4, dy: -4)
        var pieces: [[CGPoint]] = [], piece: [CGPoint] = [], scope = MathExpression.Scope()
        for x in stride(from: axes.left, through: axes.right, by: 2) {
            scope.values["x"] = Double(x - axes.origin.x) * scale.x
            let value = function.value(scope) * scale.y
            let point = CGPoint(x: x, y: axes.origin.y - CGFloat(value.isFinite ? value : 1e6))
            if value.isFinite, frame.contains(point) {
                piece.append(point)
            } else {
                if piece.count > 3 { pieces.append(piece) }
                piece = []
            }
        }
        if piece.count > 3 { pieces.append(piece) }
        return pieces.isEmpty ? nil : Ghost(id: id, pieces: pieces)
    }
}
