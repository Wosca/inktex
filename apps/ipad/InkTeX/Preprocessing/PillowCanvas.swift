import Foundation

/// An 8-bit image with the two Pillow 12.3 drawing calls that the training rasteriser uses:
/// `ImageDraw.line(width:)` for one segment and `ImageDraw.ellipse(fill:)`.
///
/// This is a pixel-exact port of `ImagingDrawWideLine`, `polygon_generic` and `ellipseNew` from Pillow's
/// `src/libImaging/Draw.c`. Rounding quirks are intentional, and `Float` stays `Float` where the C code uses `float`.
final class PillowCanvas {
    private(set) var width = 0
    private(set) var height = 0
    /// Row-major, `width * height` bytes.
    private(set) var pixels: UnsafeMutablePointer<UInt8>
    /// Everything outside these rows and columns is still 0.
    private(set) var drawnRows = 0..<0
    private(set) var drawnColumns = 0..<0

    private var capacity = 1
    private var discs: [Int: [Span]] = [:]
    private let edges = UnsafeMutablePointer<Edge>.allocate(capacity: 4)
    private let crossings = UnsafeMutablePointer<Float>.allocate(capacity: 8)

    private struct Span { let x0, x1, y: Int }

    private struct Edge {
        let x0, y0, xmin, xmax, ymin, ymax: Int
        let dx: Float

        init(_ a: (x: Int, y: Int), _ b: (x: Int, y: Int)) {
            (x0, y0) = a
            (xmin, xmax) = (min(a.x, b.x), max(a.x, b.x))
            (ymin, ymax) = (min(a.y, b.y), max(a.y, b.y))
            dx = a.y == b.y ? 0 : Float(b.x - a.x) / Float(b.y - a.y)
        }

        func x(at y: Int) -> Float { Float(y - y0) * dx + Float(x0) }
        func spans(_ y: Int) -> Bool { y >= ymin && y <= ymax }
    }

    init() {
        pixels = .allocate(capacity: 1)
        pixels.initialize(to: 0)
    }

    deinit {
        pixels.deallocate()
        edges.deallocate()
        crossings.deallocate()
    }

    /// Gives a black canvas of this size. Memory is reused and only the rows drawn last time are cleared.
    func reset(width: Int, height: Int) {
        if width * height > capacity {
            pixels.deallocate()
            capacity = width * height
            pixels = .allocate(capacity: capacity)
            pixels.initialize(repeating: 0, count: capacity)
        } else {
            memset(pixels + drawnRows.lowerBound * self.width, 0, drawnRows.count * self.width)
        }
        self.width = width
        self.height = height
        drawnRows = 0..<0
        drawnColumns = 0..<0
    }

    // MARK: Drawing

    func line(from start: (x: Double, y: Double), to end: (x: Double, y: Double), width lineWidth: Int, value: UInt8) {
        let (x0, y0, x1, y1) = (Int(start.x), Int(start.y), Int(end.x), Int(end.y))
        let dx = x1 - x0, dy = y1 - y0
        if dx == 0 && dy == 0 { return fillRow(y0, x0, x0, value) }

        let length = hypot(Double(dx), Double(dy))
        let half = Double(lineWidth - 1) / 2
        let ratioMax = Double(Self.roundUp(half)) / length
        let ratioMin = Double(Self.roundDown(half)) / length
        let dxMin = Self.roundDown(ratioMin * Double(dy)), dxMax = Self.roundDown(ratioMax * Double(dy))
        let dyMin = Self.roundDown(ratioMin * Double(dx)), dyMax = Self.roundDown(ratioMax * Double(dx))
        let a = (x: x0 - dxMin, y: y0 + dyMax), b = (x: x1 - dxMin, y: y1 + dyMax)
        let c = (x: x1 + dxMax, y: y1 - dyMin), d = (x: x0 + dxMax, y: y0 - dyMin)
        edges[0] = Edge(a, b)
        edges[1] = Edge(b, c)
        edges[2] = Edge(c, d)
        edges[3] = Edge(d, a)
        fillQuadrilateral(value)
    }

    func ellipse(x0: Double, y0: Double, x1: Double, y1: Double, value: UInt8) {
        let left = Int(x0), top = Int(y0)
        let a = Int(x1) - left, b = Int(y1) - top
        guard a >= 0, b >= 0 else { return }
        let key = a << 32 | b
        let spans = discs[key] ?? Self.ellipseSpans(a, b)
        discs[key] = spans
        for span in spans { fillRow(top + span.y, left + span.x0, left + span.x1, value) }
    }

    /// `hline8`: both ends included, clipped to the image.
    private func fillRow(_ y: Int, _ x0: Int, _ x1: Int, _ value: UInt8) {
        guard y >= 0, y < height else { return }
        let from = max(x0, 0), to = min(x1, width - 1)
        guard from <= to else { return }
        memset(pixels + y * width + from, Int32(value), to - from + 1)
        if drawnRows.isEmpty {
            drawnRows = y..<y + 1
            drawnColumns = from..<to + 1
        } else {
            drawnRows = min(drawnRows.lowerBound, y)..<max(drawnRows.upperBound, y + 1)
            drawnColumns = min(drawnColumns.lowerBound, from)..<max(drawnColumns.upperBound, to + 1)
        }
    }

    /// `polygon_generic` for the four `edges`.
    private func fillQuadrilateral(_ value: UInt8) {
        var top = height - 1, bottom = 0, sloped = 0
        for i in 0..<4 {
            let edge = edges[i]
            top = min(top, edge.ymin)
            bottom = max(bottom, edge.ymax)
            if edge.ymin == edge.ymax {
                fillRow(edge.ymin, edge.xmin, edge.xmax, value)
            } else {
                edges[sloped] = edge
                sloped += 1
            }
        }
        top = max(top, 0)
        bottom = min(bottom, height)
        guard top <= bottom else { return }

        for y in top...bottom {
            var count = 0
            for i in 0..<sloped {
                let edge = edges[i]
                guard edge.spans(y) else { continue }
                crossings[count] = edge.x(at: y)
                count += 1
                if y == edge.ymax && y < bottom {
                    crossings[count] = crossings[count - 1]
                    count += 1
                } else if (y == edge.ymin || y == edge.ymax) && edge.dx != 0 {
                    crossings[count - 1] = joinCorner(edge, index: i, y: y, x: crossings[count - 1])
                }
            }
            sortCrossings(count)
            for i in stride(from: 1, to: count, by: 2) {
                fillRow(y, Self.roundUp(crossings[i - 1]), Self.roundDown(crossings[i]), value)
            }
        }
    }

    /// Where two edges meet in a corner, moves the crossing next to the crossings of the neighbouring row.
    private func joinCorner(_ edge: Edge, index: Int, y: Int, x: Float) -> Float {
        for k in 0..<index {
            let other = edges[k]
            guard y == other.ymin || y == other.ymax, other.dx != 0, x.rounded() == other.x(at: y).rounded() else { continue }
            let next = y + (y == edge.ymax ? -1 : 1)
            guard other.spans(next) else { continue }
            let mine = edge.x(at: next), others = other.x(at: next)
            if x > mine + 1 && x > others + 1 { return max(mine, others).rounded() + 1 }
            if x < mine - 1 && x < others - 1 { return min(mine, others).rounded() - 1 }
            return x
        }
        return x
    }

    private func sortCrossings(_ count: Int) {
        for i in stride(from: 1, to: count, by: 1) {
            let value = crossings[i]
            var j = i
            while j > 0, crossings[j - 1] > value {
                crossings[j] = crossings[j - 1]
                j -= 1
            }
            crossings[j] = value
        }
    }

    // MARK: Rounding

    /// `ROUND_UP`: halves go away from zero.
    private static func roundUp(_ v: Double) -> Int { Int(v >= 0 ? floor(v + 0.5) : -floor(-v + 0.5)) }
    /// `ROUND_DOWN`: halves go towards zero.
    private static func roundDown(_ v: Double) -> Int { Int(v >= 0 ? ceil(v - 0.5) : -ceil(-v - 0.5)) }
    // The C macros add 0.5F in single precision for positive floats, and in double precision after `fabs`.
    private static func roundUp(_ v: Float) -> Int { v >= 0 ? Int(floor(v + 0.5)) : roundUp(Double(v)) }
    private static func roundDown(_ v: Float) -> Int { v >= 0 ? Int(ceil(v - 0.5)) : roundDown(Double(v)) }

    // MARK: Ellipse

    /// Rows of a filled ellipse with diameters `a` and `b`, relative to its bounding box.
    private static func ellipseSpans(_ a: Int, _ b: Int) -> [Span] {
        var quarter = Quarter(a, b)
        guard var (right, y) = quarter.next() else { return [] }
        var spans: [Span] = []
        while true {
            // A filled ellipse is mirrored in both axes, so each row runs from -right to right.
            for row in y == 0 ? [0] : [-y, y] {
                spans.append(Span(x0: (a - right) / 2, x1: (a + right) / 2, y: (row + b) / 2))
            }
            var following = quarter.next()
            while let point = following, point.y <= y { following = quarter.next() }
            guard let point = following else { return spans }
            (right, y) = (point.x, point.y)
        }
    }

    /// `quarter_state`: walks the top right quarter on a grid with step 2, from the x axis upwards.
    private struct Quarter {
        private let a2, b2, endX, endY: Int
        private var x, y: Int
        private var finished = false

        init(_ a: Int, _ b: Int) {
            (a2, b2, endX, endY) = (a * a, b * b, a % 2, b)
            (x, y) = (a, b % 2)
        }

        private func error(_ x: Int, _ y: Int) -> Int { abs(a2 * y * y + b2 * x * x - a2 * b2) }

        mutating func next() -> (x: Int, y: Int)? {
            if finished { return nil }
            let current = (x: x, y: y)
            if x == endX && y == endY {
                finished = true
                return current
            }
            var best = (x: x, y: y + 2)
            if x > 1 {
                for candidate in [(x: x - 2, y: y + 2), (x: x - 2, y: y)]
                where error(best.x, best.y) > error(candidate.x, candidate.y) {
                    best = candidate
                }
            }
            (x, y) = best
            return current
        }
    }
}
