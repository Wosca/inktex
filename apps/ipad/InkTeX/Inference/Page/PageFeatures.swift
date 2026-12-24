import Foundation

/// Model inputs for one page. A port of `resample`, `page_scale`, `candidate_links` and `featurize` in
/// `ml/v4/coordinator/pages.py`, in the same 32-bit arithmetic. All arrays are row-major.
struct PageFeatures: Sendable {
    let strokeCount: Int
    /// `[S, nInk, 2]`: evenly spaced points in handwriting units, measured from the page's top-left ink.
    let ink: [Float]
    /// `[S, nPoints, 4]`: points relative to the stroke's own box, and steps between them.
    let shape: [Float]
    /// `[S, 8]`: position, size and direction of each stroke.
    let geom: [Float]
    /// `[S, 4]`: left, top, right, bottom in handwriting units.
    let box: [Float]
    /// `[E, 2]`: stroke pairs that may belong together, sorted, first < second.
    let links: [Int64]

    /// Every stroke needs at least one point.
    init(strokes: [RawStroke], settings: CoordinatorManifest.Preprocessing) {
        let count = strokes.count, dense = settings.nInk, sparse = settings.nPoints
        strokeCount = count

        var points: [Float] = []
        points.reserveCapacity(count * dense * 2)
        for stroke in strokes { Self.resample(stroke, count: dense, into: &points) }

        let scale = Self.handwritingSize(points, pointsPerStroke: dense, dotFraction: settings.pageScaleDotFraction)
        for i in points.indices { points[i] /= scale }

        // Positions between dense points; thinning by index keeps the spacing equal.
        let samples = (0..<sparse).map { i -> (index: Int, fraction: Float) in
            let at = i == sparse - 1 ? Double(dense - 1) : Double(i) * (Double(dense - 1) / Double(sparse - 1))
            let index = min(Int(at), dense - 2)
            return (index, Float(at - Double(index)))
        }
        var thin = [Float](repeating: 0, count: count * sparse * 2)
        var box = [Float](repeating: 0, count: count * 4)
        for s in 0..<count {
            var low = SIMD2<Float>(repeating: .infinity), high = -low
            for (p, sample) in samples.enumerated() {
                let a = Self.point(points, s * dense + sample.index), b = Self.point(points, s * dense + sample.index + 1)
                let value = a * (1 - sample.fraction) + b * sample.fraction
                thin[(s * sparse + p) * 2] = value.x
                thin[(s * sparse + p) * 2 + 1] = value.y
                low = pointwiseMin(low, value)
                high = pointwiseMax(high, value)
            }
            box.replaceSubrange(s * 4..<s * 4 + 4, with: [low.x, low.y, high.x, high.y])
        }

        var origin = SIMD2<Float>(repeating: .infinity)
        for s in 0..<count { origin = pointwiseMin(origin, SIMD2(box[s * 4], box[s * 4 + 1])) }

        var shape: [Float] = [], geom: [Float] = []
        shape.reserveCapacity(count * sparse * 4)
        geom.reserveCapacity(count * 8)
        for s in 0..<count {
            let low = SIMD2(box[s * 4], box[s * 4 + 1]), high = SIMD2(box[s * 4 + 2], box[s * 4 + 3])
            let centre = (low + high) / 2, size = high - low
            let side = max(size.max(), settings.minSide)
            let first = Self.point(thin, s * sparse), last = Self.point(thin, s * sparse + sparse - 1)
            var length: Float = 0
            var previous = first, previousLocal = (first - centre) / side
            for p in 0..<sparse {
                let value = Self.point(thin, s * sparse + p)
                let local = (value - centre) / side, step = local - previousLocal
                shape += [local.x, local.y, step.x, step.y]
                length += hypotf(value.x - previous.x, value.y - previous.y)
                previous = value
                previousLocal = local
            }
            let position = (centre - origin) / settings.positionDivisor, reach = (last - first) / side
            geom += [position.x, position.y, log1pf(size.x), log1pf(size.y), log1pf(length),
                     log1pf(size.max() / settings.minSide), reach.x, reach.y]
        }

        var corner = SIMD2<Float>(repeating: .infinity)
        for i in 0..<count * dense { corner = pointwiseMin(corner, Self.point(points, i)) }
        for i in 0..<count * dense {
            points[i * 2] -= corner.x
            points[i * 2 + 1] -= corner.y
        }

        ink = points
        self.shape = shape
        self.geom = geom
        self.box = box
        links = Self.candidateLinks(box, settings: settings.links)
    }

    private static func point(_ values: [Float], _ index: Int) -> SIMD2<Float> {
        SIMD2(values[index * 2], values[index * 2 + 1])
    }

    /// Appends `count` points at equal arc-length spacing.
    static func resample(_ stroke: RawStroke, count: Int, into output: inout [Float]) {
        let points = stroke.points
        var distance = [0.0]
        distance.reserveCapacity(points.count)
        for i in 1..<max(points.count, 1) {
            distance.append(distance[i - 1] + hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y))
        }
        let total = distance[distance.count - 1]
        var segment = 0
        for i in 0..<count {
            let target = i == count - 1 ? total : Double(i) * (total / Double(count - 1))
            while segment < points.count - 1, distance[segment + 1] <= target { segment += 1 }
            // A stroke without length keeps its first point, like the reference.
            let from = points[total > 0 ? segment : 0]
            guard total > 0, segment < points.count - 1 else {
                output += [Float(from.x), Float(from.y)]
                continue
            }
            let to = points[segment + 1], width = distance[segment + 1] - distance[segment], along = target - distance[segment]
            output += [Float((to.x - from.x) / width * along + from.x), Float((to.y - from.y) / width * along + from.y)]
        }
    }

    /// Median of the larger stroke side, ignoring dots.
    static func handwritingSize(_ points: [Float], pointsPerStroke: Int, dotFraction: Float) -> Float {
        let sides = (0..<points.count / (pointsPerStroke * 2)).map { s -> Float in
            var low = SIMD2<Float>(repeating: .infinity), high = -low
            for p in 0..<pointsPerStroke {
                let value = point(points, s * pointsPerStroke + p)
                low = pointwiseMin(low, value)
                high = pointwiseMax(high, value)
            }
            return (high - low).max()
        }
        guard !sides.isEmpty else { return 1 }
        let limit = dotFraction * median(sides)
        let large = sides.filter { $0 > limit }
        return large.isEmpty ? 1 : max(median(large), 1e-3)
    }

    private static func median(_ values: [Float]) -> Float {
        let sorted = values.sorted(), middle = sorted.count / 2
        return sorted.count % 2 == 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2
    }

    /// Links each stroke to the nearest boxes and to its neighbours in writing order.
    static func candidateLinks(_ box: [Float], settings: CoordinatorManifest.Preprocessing.Links) -> [Int64] {
        let count = box.count / 4
        guard count > 1 else { return [] }
        let nearest = min(settings.kSpace, count - 1)
        var pairs = Set<Int>()
        box.withUnsafeBufferPointer { box in
            var best: [(distance: Float, index: Int)] = []
            for i in 0..<count {
                best.removeAll(keepingCapacity: true)
                for j in 0..<count where j != i {
                    let gapX = max(0, box[i * 4] - box[j * 4 + 2], box[j * 4] - box[i * 4 + 2])
                    let gapY = max(0, box[i * 4 + 1] - box[j * 4 + 3], box[j * 4 + 1] - box[i * 4 + 3])
                    let centreX = (box[i * 4] + box[i * 4 + 2]) / 2 - (box[j * 4] + box[j * 4 + 2]) / 2
                    let centreY = (box[i * 4 + 1] + box[i * 4 + 3]) / 2 - (box[j * 4 + 1] + box[j * 4 + 3]) / 2
                    // The centre distance only breaks ties between overlapping boxes.
                    let distance = hypotf(gapX, gapY) + settings.centreWeight * hypotf(centreX, centreY)
                    if best.count == nearest, distance >= best[nearest - 1].distance { continue }
                    if best.count == nearest { best.removeLast() }
                    let position = best.firstIndex { $0.distance > distance } ?? best.count
                    best.insert((distance, j), at: position)
                }
                for (_, j) in best { pairs.insert(min(i, j) * count + max(i, j)) }
            }
        }
        for step in 1...min(settings.kTime, count - 1) {
            for i in 0..<count - step { pairs.insert(i * count + i + step) }
        }
        return pairs.sorted().flatMap { [Int64($0 / count), Int64($0 % count)] }
    }
}
