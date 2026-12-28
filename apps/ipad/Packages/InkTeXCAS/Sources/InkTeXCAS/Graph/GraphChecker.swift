import Foundation
#if canImport(CoreGraphics)
import CoreGraphics
#endif

/// Finds hand-drawn graphs and checks what is written at them: the equation of a curve against its shape, points,
/// intercepts, asymptotes, lines of symmetry and slopes against the equation, numbers and names of the axes.
public enum GraphChecker {
    public struct Label: Sendable, Equatable {
        public let id: UInt64
        public let bounds: CGRect
        public let latex: String

        public init(id: UInt64, bounds: CGRect, latex: String) { (self.id, self.bounds, self.latex) = (id, bounds, latex) }
    }

    /// The labelled function drawn into the user's own axes.
    public struct Ghost: Equatable, Sendable, Identifiable {
        public let id: UInt64
        public var pieces: [[CGPoint]]

        public init(id: UInt64, pieces: [[CGPoint]]) { (self.id, self.pieces) = (id, pieces) }
    }

    public struct Result: Equatable, Sendable {
        public var marks: [UInt64: CheckMark] = [:]
        public var ghosts: [Ghost] = []
        /// Everything written as a label of a graph, checked or not. These lines are not steps of a calculation.
        public var labels: Set<UInt64> = []
        /// Where the graphs are.
        public var frames: [CGRect] = []

        public init() {}
    }

    /// How long a page of graphs may take. After that only the places of graphs and labels are told.
    #if DEBUG
    private static let milliseconds = 4000.0
    #else
    private static let milliseconds = 150.0
    #endif

    public static func check(ink: [[CGPoint]], labels: [Label]) -> Result {
        Worker.shared.run {
            var (result, isOver) = Deadline.limited(milliseconds: milliseconds) { checked(ink, labels) }
            if isOver { (result.marks, result.ghosts) = ([:], []) }
            return result
        }
    }

    private static func checked(_ ink: [[CGPoint]], _ labels: [Label]) -> Result {
        let graphs = Graph.find(in: ink)
        var result = Result()
        guard !graphs.isEmpty else { return result }
        result.frames = graphs.filter { !$0.curves.isEmpty }.map(\.axes.frame)
        var pages = graphs.map(GraphPage.init)
        for label in labels {
            guard let i = pages.indices.min(by: { pages[$0].frame.gap(to: label.bounds) < pages[$1].frame.gap(to: label.bounds) }),
                  pages[i].frame.gap(to: label.bounds) < 60, let content = GraphLabel(label.latex) else { continue }
            pages[i].add(label, content)
        }
        for i in pages.indices { pages[i].check(into: &result) }
        return result
    }
}

/// One graph with its labels.
struct GraphPage {
    private struct Curve {
        let label: GraphChecker.Label
        let function: GraphFunction
        let curve: Int
    }

    private struct Tick {
        let id: UInt64
        let value: Double
        /// Points from the origin, to the right or upwards.
        let place: Double
    }

    private struct Point {
        let label: GraphChecker.Label
        let x, y: Expr
        let place: CGPoint
        /// How far the place may be off.
        let slack: Double
        /// The curve it lies on.
        let curve: Int?
    }

    let graph: Graph
    var frame: CGRect { graph.axes.frame }
    var axes: Graph.Axes { graph.axes }
    private let traces: [CurveFit.Trace]
    /// Around each curve
    private let boxes: [CGRect]
    private var functions: [Curve] = []
    private var circles: [(label: GraphChecker.Label, x: Double, y: Double, radius: Double)] = []
    private var points: [Point] = []
    private var ticks: (x: [Tick], y: [Tick]) = ([], [])
    private var lines: [(label: GraphChecker.Label, value: Expr, isUpright: Bool, place: CGFloat)] = []
    private var slopes: [(label: GraphChecker.Label, value: Expr, curve: Int)] = []
    private var names: [(label: GraphChecker.Label, name: String)] = []

    init(_ graph: Graph) {
        self.graph = graph
        traces = graph.curves.map { CurveFit.Trace($0, graph.axes) }
        boxes = graph.curves.map(Graph.box)
    }

    private func nearestCurve(_ box: CGRect) -> (index: Int, gap: CGFloat)? {
        var nearest: (index: Int, gap: CGFloat)?
        for i in graph.curves.indices where boxes[i].gap(to: box) < nearest?.gap ?? .infinity {
            let gap = Graph.distance(graph.curves[i], box)
            if gap < nearest?.gap ?? .infinity { nearest = (i, gap) }
        }
        return nearest
    }

    // MARK: Sorting the labels

    mutating func add(_ label: GraphChecker.Label, _ content: GraphLabel) {
        let box = label.bounds, near = nearestCurve(box), middle = CGPoint(x: box.midX, y: box.midY)
        switch content {
        case .name(let name): names.append((label, name))
        case .function(let function):
            // Working for another variable next to a graph is not a label of it.
            guard function.variable == "x" || (near?.gap ?? .infinity) < 45 else { return }
            functions.append(Curve(label: label, function: function, curve: near?.index ?? -1))
        case .circle(let x, let y, let radius): circles.append((label, x, y, radius))
        case .level(let value):
            if let place = graph.levels.min(by: { abs($0 - middle.y) < abs($1 - middle.y) }), abs(place - middle.y) < 45, abs(place - middle.y) < near?.gap ?? .infinity {
                lines.append((label, value, false, place))
            } else { functions.append(Curve(label: label, function: GraphFunction(value), curve: near?.index ?? -1)) }
        case .upright(let value):
            guard let place = graph.uprights.min(by: { abs($0 - middle.x) < abs($1 - middle.x) }),
                  max(box.minX - place, place - box.maxX, 0) < 40 else { return }
            lines.append((label, value, true, place))
        case .slope(let value):
            guard let near, near.gap < 45 else { return }
            slopes.append((label, value, near.index))
        case .number(let value):
            let (dx, dy) = (middle.x - axes.origin.x, axes.origin.y - middle.y)
            guard frame.insetBy(dx: -45, dy: -45).contains(middle), hypot(dx, dy) > 24 else { return }
            if abs(dy) < 40, abs(dx) > abs(dy) {
                ticks.x.append(Tick(id: label.id, value: value, place: Double(dx)))
            } else if abs(dx) < 45, abs(dy) > abs(dx) {
                ticks.y.append(Tick(id: label.id, value: value, place: Double(dy)))
            }
        case .point(let x, let y):
            guard frame.gap(to: box) < 40 else { return }
            let dot = graph.dots.min { box.gap(to: $0) < box.gap(to: $1) }
            if let dot, box.gap(to: dot) < 45 {
                let on = graph.curves.indices.first { graph.curves[$0].contains { Graph.distance($0, dot) < 14 } }
                points.append(Point(label: label, x: x, y: y, place: dot, slack: 13, curve: on))
            } else if let near, near.gap < 30, let place = graph.curves[near.index].min(by: { box.gap(to: $0) < box.gap(to: $1) }) {
                points.append(Point(label: label, x: x, y: y, place: place, slack: 45, curve: near.index))
            } else { points.append(Point(label: label, x: x, y: y, place: middle, slack: 55, curve: nil)) }
        }
    }

    // MARK: Checking

    func check(into result: inout GraphChecker.Result) {
        func mark(_ label: GraphChecker.Label, _ hint: String?, correction: String? = nil, kind: MistakeKind = .graphLabel) {
            result.marks[label.id] = hint.map { CheckMark(level: .wrong, hint: $0, kind: kind, correction: correction) } ?? CheckMark(level: .correct)
        }
        for (label, name) in names {
            result.labels.insert(label.id)
            if let hint = checkName(label, name) { mark(label, hint.isEmpty ? nil : hint, kind: .axisLabel) }
        }
        let numbers = checkNumbers(), scale = numbers.scale
        for tick in ticks.x + ticks.y { result.labels.insert(tick.id) }
        for (id, hint) in numbers.wrong { result.marks[id] = CheckMark(level: .wrong, hint: hint, kind: .axisLabel) }

        // Curves that carry the right equation; the other labels are checked against these.
        var trusted: [Int: GraphFunction] = [:]
        for pair in functions {
            result.labels.insert(pair.label.id)
            guard pair.curve >= 0 else { continue }
            let trace = traces[pair.curve], free = CurveFit(pair.function, to: trace)
            let own = scale == CurveFit.Scale() ? free : CurveFit(pair.function, to: trace, scale: scale)
            let conflict = free.error < 0.17 ? conflictWithNumbers(pair.function, trace, scale) : nil
            if conflict == nil, own.error < 0.1 || free.error < 0.1 && own.error < 0.2 {
                mark(pair.label, nil)
                trusted[pair.curve] = pair.function
                continue
            }
            guard conflict != nil || free.error > 0.17 || free.error < 0.1 else { continue }
            // Two labels that belong to each other's curves.
            if let other = functions.first(where: { other in
                other.label.id != pair.label.id && other.curve >= 0 && other.curve != pair.curve
                    && CurveFit(pair.function, to: traces[other.curve], scale: scale).error < 0.1 && CurveFit(other.function, to: trace, scale: scale).error < 0.1
            }) {
                mark(pair.label, "Swap this label with $\(other.label.latex)$.", correction: other.label.latex)
                continue
            }
            let likely = suggestion(for: pair.function, trace, scale)
            var hint = conflict ?? (free.error < 0.1 ? "This curve does not go with the numbers on your axes: try one point." : reason(pair.function, graph.curves[pair.curve]))
            if let likely { hint += " This looks like $\(likely.function.latex)$." }
            mark(pair.label, hint, correction: likely?.function.latex)
            var shown = likely?.fit ?? (own.error.isFinite ? own : free)
            if !shown.error.isFinite { (shown.x, shown.y) = (scale.x ?? 4 / Double(frame.width), scale.y ?? Double(frame.height) / 6) }
            if let ghost = ghost(pair.function, pair.label.id, shown) { result.ghosts.append(ghost) }
        }
        for circle in circles {
            result.labels.insert(circle.label.id)
            if let hint = checkCircle(circle.label, circle.x, circle.y, circle.radius) { mark(circle.label, hint.isEmpty ? nil : hint) }
        }
        let only = trusted.count == 1 ? trusted.first?.value : nil
        for line in lines {
            result.labels.insert(line.label.id)
            if let (hint, correction) = checkLine(line.value, line.isUpright, line.place, only) { mark(line.label, hint, correction: correction) }
        }
        for (label, value, curve) in slopes {
            result.labels.insert(label.id)
            if let (hint, correction) = checkSlope(value, traces[curve], trusted[curve]) { mark(label, hint, correction: correction) }
        }
        let misplaced = misplacedPoints()
        for point in points {
            result.labels.insert(point.label.id)
            if let (hint, correction) = checkPoint(point, point.curve.flatMap { trusted[$0] }) {
                mark(point.label, hint, correction: correction)
            } else if let hint = misplaced[point.label.id] { mark(point.label, hint) }
        }
        checkIntercepts(only, numbers.wrong, into: &result)
    }

    // MARK: Axes

    /// An empty text if the name is right, `nil` if it is no name of an axis that can be checked.
    private func checkName(_ label: GraphChecker.Label, _ name: String) -> String? {
        guard name == "x" || name == "y" else { return nil }
        func gap(_ x: CGFloat, _ y: CGFloat) -> CGFloat { label.bounds.gap(to: CGPoint(x: x, y: y)) }
        let level = min(gap(axes.right, axes.origin.y), gap(axes.left, axes.origin.y))
        let upright = min(gap(axes.origin.x, axes.top), gap(axes.origin.x, axes.bottom))
        guard min(level, upright) < 45, abs(level - upright) > 20 else { return nil }
        let expected = level < upright ? "x" : "y"
        return name == expected ? "" : "The \(expected == "x" ? "horizontal" : "vertical") axis is usually $\(expected)$."
    }

    /// The scale by the numbers on the axes, and the numbers that cannot be right.
    private func checkNumbers() -> (scale: CurveFit.Scale, wrong: [UInt64: String]) {
        var wrong: [UInt64: String] = [:]
        func pointsPerUnit(_ all: [Tick], _ sides: (positive: String, negative: String)) -> Double? {
            var usable: [Tick] = []
            for tick in all where tick.value != 0 {
                if tick.value * tick.place > 0 { usable.append(tick); continue }
                wrong[tick.id] = tick.value > 0 ? "\(sides.negative) the origin the numbers are negative." : "\(sides.positive) the origin the numbers are positive."
            }
            for (id, _) in Self.misplaced(usable.map { ($0.id, $0.value, $0.place) }, slack: 12) { wrong[id] = "The numbers on this axis should go up in order." }
            usable.removeAll { wrong[$0.id] != nil }
            let sizes = usable.map { $0.place / $0.value }.sorted()
            guard sizes.count >= 2 else { return nil }
            let middle = sizes[sizes.count / 2], even = usable.filter { abs($0.place / $0.value / middle - 1) < 0.13 }
            guard even.count >= 2, even.count * 3 >= usable.count * 2 else { return nil }
            if even.count >= 3 {
                for tick in usable where abs(tick.place / tick.value / middle - 1) > 0.3 && abs(tick.place - tick.value * middle) > 18 {
                    wrong[tick.id] = "This number breaks the even steps of the axis."
                }
            }
            return middle
        }
        let x = pointsPerUnit(ticks.x, ("Right of", "Left of")), y = pointsPerUnit(ticks.y, ("Above", "Below"))
        return (CurveFit.Scale(x: x.map { 1 / $0 }, y: y), wrong)
    }

    /// Those that contradict more of the others than any of these does. With two, both.
    private static func misplaced(_ all: [(id: UInt64, value: Double, place: Double)], slack: Double) -> [(id: UInt64, other: Int)] {
        func conflicts(_ i: Int) -> [Int] {
            all.indices.filter { k in
                let (value, place) = (all[i].value - all[k].value, all[i].place - all[k].place)
                return k != i && abs(place) > slack && value * place < 0
            }
        }
        let found = all.indices.map(conflicts)
        return all.indices.compactMap { i in
            guard let other = found[i].first, found[i].allSatisfy({ found[$0].count <= found[i].count }) else { return nil }
            return (all[i].id, other)
        }
    }

    /// A lone number where the curve crosses an axis is the intercept.
    private func checkIntercepts(_ function: GraphFunction?, _ wrong: [UInt64: String], into result: inout GraphChecker.Result) {
        guard let function, let curve = graph.curves.indices.first(where: { _ in graph.curves.count == 1 }).map({ graph.curves[$0] }) else { return }
        let u = curve.map { Double($0.x - axes.origin.x) }, v = curve.map { Double(axes.origin.y - $0.y) }
        func crossings(_ a: [Double], _ b: [Double]) -> [Double] {
            a.indices.dropLast().compactMap { b[$0] * b[$0 + 1] <= 0 && b[$0] != b[$0 + 1] ? a[$0] - b[$0] * (a[$0 + 1] - a[$0]) / (b[$0 + 1] - b[$0]) : nil }
        }
        func say(_ tick: Tick, _ hint: String) {
            if wrong[tick.id] == nil { result.marks[tick.id] = CheckMark(level: .wrong, hint: hint, kind: .graphLabel) }
        }
        func shown(_ value: Double) -> String { Solver.written(value).latex }
        if ticks.x.count <= 2 {
            let zeros = crossings(u, v)
            for tick in ticks.x where zeros.contains(where: { abs($0 - tick.place) < 13 }) {
                let value = function.value(at: tick.value)
                guard value.isFinite, abs(value) > 0.05, abs(function.value(at: tick.value * 1.02) - value) < abs(value) else { continue }
                say(tick, "The curve crosses the axis here, but at $x=\(shown(tick.value))$ this function is $\(shown(value))$, not $0$.")
            }
        }
        if ticks.y.count <= 1, let tick = ticks.y.first, crossings(v, u).contains(where: { abs($0 - tick.place) < 13 }) {
            let value = function.value(at: 0)
            if value.isFinite, abs(value - tick.value) > 0.02 * max(1, abs(value)) { say(tick, "The curve crosses the axis here, so this should be the value at $x=0$.") }
        }
    }

    // MARK: Points, lines and slopes

    private func misplacedPoints() -> [UInt64: String] {
        var result: [UInt64: String] = [:]
        for isX in [true, false] {
            let all = points.map { ($0.label.id, (isX ? $0.x : $0.y).plainValue ?? 0, Double(isX ? $0.place.x : -$0.place.y)) }
            for (id, other) in Self.misplaced(all, slack: 2 * (points.map(\.slack).max() ?? 0)) {
                guard let own = all.first(where: { $0.0 == id }) else { continue }
                let side = isX ? own.2 > all[other].2 ? "right of" : "left of" : own.2 > all[other].2 ? "above" : "below"
                result[id] = "This point lies \(side) $\(points[other].label.latex)$, but its $\(isX ? "x" : "y")$ value is \(own.1 > all[other].1 ? "larger" : "smaller")."
            }
        }
        return result
    }

    /// `nil` if there is nothing to say; no hint if the point is right.
    private func checkPoint(_ point: Point, _ function: GraphFunction?) -> (hint: String?, correction: String?)? {
        guard let x = point.x.plainValue, let y = point.y.plainValue else { return nil }
        let dx = Double(point.place.x - axes.origin.x), dy = Double(axes.origin.y - point.place.y)
        func fits(_ x: Double, _ y: Double) -> Bool {
            (x == 0 ? abs(dx) < point.slack + 0.08 * Double(frame.width) : dx * x > 0 || abs(dx) < point.slack)
                && (y == 0 ? abs(dy) < point.slack + 0.08 * Double(frame.height) : dy * y > 0 || abs(dy) < point.slack)
        }
        func pair(_ x: Expr, _ y: Expr) -> String { "(\(x.latex),\(y.latex))" }
        func isOn(_ f: GraphFunction, _ x: Expr, _ y: Double, _ places: Double) -> Bool {
            let value = f.exactValue(at: x)
            return !value.value.isFinite || abs(value.value - y) <= value.error + places + 1e-6 * max(1, abs(y))
        }
        // A rounded value is as good as its last digit.
        var room = 0.0
        if case .decimal(_, let places) = point.y { room = 0.51 * pow(10, -Double(places)) }
        let isOnCurve = function.map { isOn($0, point.x, y, room) }

        if !fits(x, y) || isOnCurve == false, fits(y, x), function.map({ isOn($0, point.y, x, 0) }) ?? true, x != y {
            return ("Write the $x$ value first and the $y$ value second.", pair(point.y, point.x))
        }
        if !fits(x, y) {
            if x != 0, dx * x < 0, abs(dx) >= point.slack { return ("This point lies \(dx > 0 ? "right" : "left") of the $y$ axis, so its $x$ value is \(dx > 0 ? "positive" : "negative").", nil) }
            if y != 0, dy * y < 0, abs(dy) >= point.slack { return ("This point lies \(dy > 0 ? "above" : "below") the $x$ axis, so its $y$ value is \(dy > 0 ? "positive" : "negative").", nil) }
            return (x == 0 ? "A point with $x=0$ lies on the $y$ axis." : "A point with $y=0$ lies on the $x$ axis.", nil)
        }
        guard let function, isOnCurve == false else { return function == nil ? nil : (nil, nil) }
        // The lowest or highest point of a parabola.
        if let curve = point.curve, let vertex = function.vertex, let turn = turningPoint(graph.curves[curve]), Graph.distance(turn, point.place) < 30 {
            return ("This is the vertex, where the squared bracket of $\(function.latex)$ is zero. Check its signs.", pair(Expr(vertex.x), Expr(vertex.y)))
        }
        let value = function.exactValue(at: point.x).value
        return ("This point is not on $\(function.latex)$: put $x=\(point.x.latex)$ in.", "(\(point.x.latex),\(Solver.written(value).latex))")
    }

    private func turningPoint(_ curve: [CGPoint]) -> CGPoint? {
        for best in [curve.min { $0.y < $1.y }, curve.max { $0.y < $1.y }] {
            guard let best, let a = curve.first, let b = curve.last, min(abs(a.y - best.y), abs(b.y - best.y)) > 0.08 * frame.height else { continue }
            return best
        }
        return nil
    }

    /// Asymptotes and lines of symmetry.
    private func checkLine(_ value: Expr, _ isUpright: Bool, _ place: CGFloat, _ function: GraphFunction?) -> (hint: String?, correction: String?)? {
        guard let number = value.plainValue else { return nil }
        let offset = Double(isUpright ? place - axes.origin.x : axes.origin.y - place)
        if number * offset < 0, abs(offset) > 14 {
            return isUpright ? ("This line is \(offset > 0 ? "right" : "left") of the $y$ axis, so $x$ is \(offset > 0 ? "positive" : "negative") on it.", nil)
                : ("This line is \(offset > 0 ? "above" : "below") the $x$ axis, so $y$ is \(offset > 0 ? "positive" : "negative") on it.", nil)
        }
        guard let function else { return nil }
        func isSame(_ a: Double) -> Bool { abs(a - number) < 0.006 * max(1, abs(a)) }
        func text(_ a: Double) -> String { Solver.written(a).latex }
        if isUpright {
            if let vertex = function.vertex {
                guard let turn = graph.curves.compactMap(turningPoint).first, abs(turn.x - place) < 16 else { return nil }
                return isSame(vertex.x.double) ? (nil, nil) : ("The line of symmetry goes through the vertex of $\(function.latex)$.", "x=\(Expr(vertex.x).latex)")
            }
            var poles: [Double] = []
            for place in Scan.run(function.expr, function.variable, Env()).breaks where !poles.contains(where: { abs($0 - place) < 1e-6 * max(1, abs(place)) }) { poles.append(place) }
            poles.removeAll { !(abs(function.value(at: $0 + 1e-7)) > 20 || abs(function.value(at: $0 - 1e-7)) > 20) }
            guard !poles.isEmpty, poles.count < 5 else { return nil }
            if poles.contains(where: isSame) { return (nil, nil) }
            guard !graph.curves.contains(where: { curve in curve.contains { $0.x < place - 4 } && curve.contains { $0.x > place + 4 } }) else { return nil }
            return ("$\(function.latex)$ has a value at $x=\(value.latex)$. The vertical asymptote is where the function is not defined.", poles.map { "x=\(text($0))" }.joined(separator: ",\\ "))
        }
        let ends = [1e7, -1e7].map(function.value).filter { abs($0) < 1e4 }
        guard !ends.isEmpty else { return nil }
        if ends.contains(where: isSame) { return (nil, nil) }
        return ("Far out, $\(function.latex)$ gets close to another value than $\(value.latex)$. Look at it for very large $x$.", "y=\(text((ends[0] * 1e5).rounded() / 1e5))")
    }

    private func checkSlope(_ value: Expr, _ trace: CurveFit.Trace, _ function: GraphFunction?) -> (hint: String?, correction: String?)? {
        guard let number = value.plainValue else { return nil }
        if let function, function.degree == 1 {
            let slope = function.coefficients[1]
            return abs(slope.double - number) < 0.006 * max(1, abs(number)) ? (nil, nil) : ("The slope is the number in front of $\(function.variable)$ in $\(function.latex)$.", "m=\(Expr(slope).latex)")
        }
        guard function == nil, let line = CurveFit.Direction(trace) else { return nil }
        if number > 0, line.isFalling { return ("This line falls from left to right, so its slope is negative.", nil) }
        if number < 0, line.isRising { return ("This line rises from left to right, so its slope is positive.", nil) }
        return nil
    }

    private func checkCircle(_ label: GraphChecker.Label, _ x: Double, _ y: Double, _ radius: Double) -> String? {
        // The round one: closed, and about as wide as high.
        let round = graph.curves.filter { curve in
            let box = Graph.box(curve)
            return Graph.distance(curve[0], curve[curve.count - 1]) < 0.25 * max(box.width, box.height) && max(box.width, box.height) < 1.5 * min(box.width, box.height)
        }
        guard let curve = round.min(by: { Graph.distance($0, label.bounds) < Graph.distance($1, label.bounds) }) else { return nil }
        let box = Graph.box(curve), size = Double(box.width + box.height) / 4
        let drawn = (x: Double(box.midX - axes.origin.x) / size * radius, y: Double(axes.origin.y - box.midY) / size * radius)
        func isAt(_ x: Double, _ y: Double) -> Bool { hypot(drawn.x - x, drawn.y - y) < 0.4 * radius }
        if isAt(x, y) { return "" }
        guard hypot(drawn.x - x, drawn.y - y) > 0.6 * radius else { return nil }
        return isAt(-x, -y) || isAt(-x, y) || isAt(x, -y) ? "The centre of $(x-a)^{2}+(y-b)^{2}=r^{2}$ is $(a,b)$: check the signs." : "Your circle has its centre in another place than this equation."
    }
}
