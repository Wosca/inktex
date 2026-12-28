import Foundation

/// Lays out a hand-drawn underline and arrow next to the student's work, then fits the margin note
/// to the canvas as the math and words arrive.
enum FeedbackComposer {
    private struct WordPiece {
        var strokes: [TStroke]
        var times: [[Double]]?
    }

    // MARK: - small helpers

    /// Smoothed noise of std `amp` (moving average of white noise, like the demo's `_noise`).
    static func noise(_ rng: inout TutorRNG, _ n: Int, _ amp: Double, k: Int = 9) -> [Double] {
        guard n > 0 else { return [] }
        let raw = (0..<(n + k)).map { _ in rng.normal() }
        var v = [Double](repeating: 0, count: n)
        for i in 0..<n {
            var s = 0.0
            for j in 0..<k { s += raw[i + j] }
            v[i] = s / Double(k)
        }
        let mean = v.reduce(0, +) / Double(n)
        let std = (v.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(n)).squareRoot()
        return v.map { $0 / (std + 1e-9) * amp }
    }

    static func linspace(_ a: TPoint, _ b: TPoint, _ n: Int) -> TStroke {
        guard n > 1 else { return [a] }
        return (0..<n).map { i in
            let t = Double(i) / Double(n - 1)
            return TPoint(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
        }
    }

    /// NumPy `gradient` (central differences, one-sided at the ends).
    static func gradient(_ v: [Double]) -> [Double] {
        let n = v.count
        guard n > 1 else { return [0] }
        return (0..<n).map { i in
            if i == 0 { return v[1] - v[0] }
            if i == n - 1 { return v[n - 1] - v[n - 2] }
            return 0.5 * (v[i + 1] - v[i - 1])
        }
    }

    /// Letter-body size of a written word: geometric mean of its ink band (15th-85th percentile of y, sampled
    /// evenly along the ink) and its width per letter. Matches the offline word cache's `body`.
    static func wordScaleBody(_ strokes: [TStroke], text: String) -> Double {
        let segs = strokes.filter { $0.count >= 2 }
        let total = segs.reduce(0) { $0 + (InkGeometry.arcLengths($1).last ?? 0) }
        var band = 1.0
        if total > 1e-9 {
            let step = total / 400
            var ys: [Double] = []
            for s in segs {
                let cum = InkGeometry.arcLengths(s)
                let yv = s.map(\.y)
                var u = 0.0
                while u <= cum[cum.count - 1] + 1e-9 {
                    ys.append(TutorMath.interp(u, cum, yv))
                    u += step
                }
            }
            band = (TutorMath.percentile(ys, 85) - TutorMath.percentile(ys, 15)) * 1.15 + 1e-6
        }
        let units = max(1.0, Double(text.filter { $0 != " " }.count) + 0.7 * Double(text.filter { $0 == " " }.count))
        let perLetter = InkGeometry.bbox(strokes).width / (units * 0.85)
        return (max(band, 1e-6) * max(perLetter, 1e-6)).squareRoot()
    }

    static func baseline(_ strokes: [TStroke]) -> Double { TutorMath.percentile(strokes.flatMap { $0.map(\.y) }, 82) }

    /// Catmull-Rom smoothing that carries per-point times along (linear in each original segment).
    static func smooth(_ s: TStroke, times: [Double]?, subdivisions: Int) -> (TStroke, [Double]?) {
        let pts = InkGeometry.catmullRom(s, subdivisions: subdivisions)
        guard let t = times, t.count == s.count else { return (pts, nil) }
        if pts.count == s.count { return (pts, t) }
        var out: [Double] = [t[0]]
        for i in 0..<(s.count - 1) {
            for k in 1...subdivisions { out.append(t[i] + (t[i + 1] - t[i]) * Double(k) / Double(subdivisions)) }
        }
        return (pts, out)
    }

    private static func shifted(_ strokes: [TStroke], dx: Double, dy: Double, scale k: Double = 1, origin: TPoint = TPoint(0, 0)) -> [TStroke] {
        strokes.map { $0.map { TPoint(($0.x - origin.x) * k + dx, ($0.y - origin.y) * k + dy) } }
    }

    // MARK: - immediate marks and a fixed margin anchor

    struct Margin: Sendable {
        let origin: TPoint
        let glyphHeight: Double
        let canvas: TBox
        let mathBottom: Double

        func mathPoint(_ point: TPoint) -> TPoint {
            guard point.x.isFinite, point.y.isFinite else { return origin }
            return TPoint(TutorMath.clamp(origin.x + point.x * glyphHeight, canvas.x0, canvas.x1),
                          TutorMath.clamp(origin.y + point.y * glyphHeight, canvas.y0, mathBottom))
        }

        func mathInk(_ stroke: TStroke, mode: TutorPlaybackMode, learnedTimes: (TStroke) -> [Double]) -> TutorInkStroke {
            let points = InkGeometry.catmullRom(stroke, subdivisions: 3).map(mathPoint)
            switch mode {
            case .streamHuman:
                let ink = TutorInkStroke(points: points, times: learnedTimes(points), role: .hintMath)
                return ink.retimed(to: (ink.endMs - ink.startMs) * TutorPlaybackMode.humanDrawScale)
            case .streamMaxSpeed:
                let times = InkTiming.heuristicTimes([points], glyphHeight: glyphHeight, curvatureWeight: 0.15)[0]
                let duration = TutorMath.clamp((times.last ?? 0) * TutorPlaybackMode.humanDrawScale / 3.75, 45, 85)
                return TutorInkStroke(points: points, times: times, role: .hintMath).retimed(to: duration)
            }
        }
    }

    struct Opening {
        let strokes: [TutorInkStroke]
        let margin: Margin?
        var notes: [String] = []
        /// Estimated area the hint will fill (math + words), in canvas points.
        var footprint: TBox? = nil
        /// The error region the underline sits under (canvas points).
        var focus: TBox? = nil
        /// The matching region on the line above the error, when the slip carried over from it.
        var reference: TBox? = nil
    }

    static func begin(page: [TStroke], lines: [TutorLine], verdict: TutorVerdict,
                      canvasWidth: Double, canvasHeight: Double, mode: TutorPlaybackMode, seed: UInt64) -> Opening {
        guard canvasWidth > 0, canvasHeight > 0 else { return Opening(strokes: [], margin: nil) }
        var rng = TutorRNG(seed: seed &+ 5)
        let XH = TutorMath.clamp(InkGeometry.glyphScale(page), 14, 160)
        let insetX = min(12, canvasWidth * 0.1), insetY = min(12, canvasHeight * 0.1)
        let canvas = TBox(x0: insetX, y0: insetY, x1: canvasWidth - insetX, y1: canvasHeight - insetY)

        func clamped(_ p: TPoint) -> TPoint {
            TPoint(TutorMath.clamp(p.x, canvas.x0, canvas.x1), TutorMath.clamp(p.y, canvas.y0, canvas.y1))
        }

        if verdict.status == .correct, let last = lines.last {
            let b = last.box
            let cy = b.midY
            let sz = TutorMath.clamp(0.55 * b.height + 0.35 * XH, 0.8 * XH, 1.6 * XH)
            let kx = min(b.x1 + 0.8 * XH, canvasWidth - 1.4 * sz)
            let pa = TPoint(kx, cy - 0.05 * sz), pb = TPoint(kx + 0.33 * sz, cy + 0.38 * sz)
            let pc = TPoint(kx + 1.05 * sz, cy - 0.68 * sz)
            var check = linspace(pa, pb, 12) + Array(linspace(pb, pc, 26).dropFirst())
            let nx = noise(&rng, check.count, 0.6, k: 5), ny = noise(&rng, check.count, 0.6, k: 5)
            for i in check.indices { check[i] = clamped(check[i] + TPoint(nx[i], ny[i])) }
            let ticks = InkTiming.heuristicTimes([check], glyphHeight: XH)[0]
            let duration = mode == .streamMaxSpeed ? 150 : min(520, ticks.last ?? 0) * TutorPlaybackMode.humanDrawScale
            let stroke = TutorInkStroke(points: check, times: ticks, role: .check).retimed(to: duration)
            return Opening(strokes: [stroke], margin: nil)
        }
        guard verdict.status == .error, !lines.isEmpty else { return Opening(strokes: [], margin: nil) }

        let li = max(1, min(verdict.errorLine == 0 ? lines.count : verdict.errorLine, lines.count)) - 1
        let line = lines[li]
        let lstrokes = line.strokeIndices.map { page[$0] }.filter { !$0.isEmpty }
        let lb = line.box

        // Estimate the footprint from the verdict so marks never wait on generated geometry.
        let scale = 0.60 * XH
        let wordCount = verdict.hintWords.split(separator: " ").count
        let mathTokens = InkForgeTokenizer.tokenizeRaw(verdict.hintMath).count
        let estimatedWidth = scale * TutorMath.clamp(max(Double(mathTokens) * 0.75, Double(wordCount) * 2.0), 3, 12)
        let estimatedHeight = scale * (mathTokens > 0 && wordCount > 0 ? 3.5 : 1.8)
        let width = min(estimatedWidth, canvas.width)
        let height = min(estimatedHeight, canvas.height)
        let pad = 0.35 * XH
        let boxes = page.filter { !$0.isEmpty }.map { InkGeometry.bbox($0) }
        func collisions(_ x: Double, _ y: Double) -> Double {
            boxes.reduce(0) { acc, b in
                let ix = max(0, min(b.x1, x + width + pad) - max(b.x0, x - pad))
                let iy = max(0, min(b.y1, y + height + pad) - max(b.y0, y - pad))
                return acc + ix * iy
            }
        }

        enum Side: String { case right, below, above }
        let right = lb.x1 + 2.5 * XH
        let rightFits = right + width <= canvas.x1
        let belowFits = lb.y1 + 0.8 * XH + height <= canvas.y1
        let aboveFits = lb.y0 - 0.8 * XH - height >= canvas.y0
        var candidates: [(Side, TPoint, Double)] = [
            (.right, TPoint(right, lb.midY - 0.5 * scale), rightFits ? 0 : 3),
            (.above, TPoint(lb.x0 + 0.3 * lb.width, lb.y0 - 0.8 * XH - height), aboveFits ? 2 : 4),
        ]
        for fraction in [0.0, 0.3, 0.6] {
            candidates.append((.below, TPoint(lb.x0 + fraction * lb.width, lb.y1 + 0.8 * XH), belowFits ? 1 : 3))
        }
        var best = (side: Side.right, origin: TPoint(0, 0), score: Double.infinity)
        for (side, point, preference) in candidates {
            let x = TutorMath.clamp(point.x, canvas.x0, canvas.x1 - width)
            let y = TutorMath.clamp(point.y, canvas.y0, canvas.y1 - height)
            let score = collisions(x, y) * 50 + preference * 1500 + abs(y - lb.midY) * 0.5
            if score < best.score { best = (side, TPoint(x, y), score) }
        }
        // Reserve space at the bottom for the words even if a generated point hits the clamp.
        let reserve = wordCount > 0 ? min(2.0 * scale + 3, canvas.height * 0.42) : 0
        let mathBottom = canvas.y1 - reserve
        let origin = TPoint(best.origin.x, min(best.origin.y, mathBottom))
        let margin = Margin(origin: origin, glyphHeight: scale, canvas: canvas, mathBottom: mathBottom)

        // ---------------------------------------------------------------- marks anchored to the error line
        func regionStrokes(_ strokes: [TStroke], box: TBox) -> [TStroke] {
            let equals = LineSegmenter.findEquals(strokes, glyph: XH)
            let picked: [TStroke]
            switch verdict.errorRegion {
            case .right: picked = strokes.filter { InkGeometry.bbox($0).midX > (equals?.1 ?? box.midX) }
            case .left: picked = strokes.filter { InkGeometry.bbox($0).midX < (equals?.0 ?? box.midX) }
            case .whole: picked = strokes
            }
            return picked.isEmpty ? strokes : picked
        }
        let sel = regionStrokes(lstrokes, box: lb)
        let rb = InkGeometry.bbox(sel)
        var reference: TBox? = nil
        if li > 0 {
            let previous = lines[li - 1]
            let pstrokes = previous.strokeIndices.map { page[$0] }.filter { !$0.isEmpty }
            if !pstrokes.isEmpty { reference = InkGeometry.bbox(regionStrokes(pstrokes, box: previous.box)) }
        }
        let bottoms = sel.filter { !InkGeometry.isHorizontal($0) }.map { InkGeometry.bbox($0).y1 }
        let base = bottoms.isEmpty ? lb.y1 : TutorMath.median(bottoms)
        let n = 46
        let un = noise(&rng, n, 0.025 * XH)
        let ux0 = rb.x0 - 0.15 * XH, ux1 = rb.x1 + 0.18 * XH
        let underline: TStroke = (0..<n).map { i in
            let u = Double(i) / Double(n - 1)
            return TPoint(ux0 + u * (ux1 - ux0), base + 0.30 * XH - u * 0.05 * XH + un[i] + 0.03 * XH * sin(u * Double.pi))
        }

        let uLast = underline[underline.count - 1], uFirst = underline[0]
        let P0: TPoint, P3: TPoint
        switch best.side {
        case .right:
            P0 = TPoint(uLast.x + 0.30 * XH, uLast.y - 0.25 * XH)
            P3 = TPoint(origin.x - 0.30 * XH, origin.y + 0.25 * XH)
        case .below:
            P0 = TPoint(0.5 * (uFirst.x + uLast.x), uLast.y + 0.30 * XH)
            P3 = TPoint(TutorMath.clamp(P0.x, origin.x, origin.x + width), origin.y - 0.30 * XH)
        case .above:
            P0 = TPoint(0.5 * (uFirst.x + uLast.x), lb.y0 - 0.25 * XH)
            P3 = TPoint(TutorMath.clamp(P0.x, origin.x, origin.x + width), origin.y + height + 0.30 * XH)
        }
        let d = P3 - P0
        let dd = max(d.length, 1e-3)
        let nrm = TPoint(-d.y / dd, d.x / dd)
        let bend = 0.22 * dd * (best.side == .right ? 1 : -1)
        let P1 = P0 + d * 0.30 + nrm * bend
        let P2 = P0 + d * 0.75 + nrm * (bend * 0.6)
        var shaft: TStroke = (0..<48).map { i in
            let t = Double(i) / 47.0, a = 1 - t
            return P0 * (a * a * a) + P1 * (3 * a * a * t) + P2 * (3 * a * t * t) + P3 * (t * t * t)
        }
        let gx = gradient(shaft.map(\.x)), gy = gradient(shaft.map(\.y))
        let sn = noise(&rng, shaft.count, 0.02 * XH, k: 11)
        for i in shaft.indices {
            let l = (gx[i] * gx[i] + gy[i] * gy[i]).squareRoot() + 1e-9
            shaft[i].x += -gy[i] / l * sn[i]
            shaft[i].y += gx[i] / l * sn[i]
        }
        let tip = shaft[shaft.count - 1]
        var tang = tip - shaft[shaft.count - 5]
        tang = tang * (1 / (tang.length + 1e-9))
        var heads: [TStroke] = []
        for sgn in [1.0, -1.0] {
            let a = 152 * sgn * Double.pi / 180
            let dv = TPoint(tang.x * cos(a) - tang.y * sin(a), tang.x * sin(a) + tang.y * cos(a))
            heads.append(linspace(tip + dv * (0.38 * XH), tip, 10))
        }
        let marks = ([underline, shaft] + heads).map { $0.map(clamped) }
        let markTimes = InkTiming.heuristicTimes(marks, glyphHeight: XH)
        let marksInk = zip(marks, markTimes).enumerated().map { i, pair in
            TutorInkStroke(points: pair.0, times: pair.1, role: i == 0 ? .underline : .arrow)
        }
        let strokes: [TutorInkStroke]
        switch mode {
        case .streamHuman:
            let run = markTimes.last?.last ?? 0
            let factor = TutorPlaybackMode.humanDrawScale * min(1, 700 / max(1, run))
            strokes = marksInk.map { $0.retimed(to: ($0.endMs - $0.startMs) * factor) }
        case .streamMaxSpeed:
            let arrow = marksInk.dropFirst()
            let weights = arrow.map { max(1, $0.endMs - $0.startMs) }
            let weightSum = weights.reduce(0, +)
            let minimum = 12.0
            let remaining = 140 - Double(arrow.count - 1) * mode.strokeLiftMs - Double(arrow.count) * minimum
            strokes = [marksInk[0].retimed(to: 100)] + zip(arrow, weights).map { stroke, weight in
                stroke.retimed(to: minimum + remaining * weight / weightSum)
            }
        }
        let footprint = TBox(x0: origin.x, y0: origin.y, x1: origin.x + width, y1: min(canvas.y1, origin.y + height))
        return Opening(strokes: strokes, margin: margin,
                       notes: ["note \(best.side.rawValue) · fixed glyph height \(Int(scale)) pt"], footprint: footprint,
                       focus: rb, reference: reference)
    }

    // MARK: - cached words

    static func words(_ words: [(text: String, ink: WordInk)], below math: TBox?, in margin: Margin,
                      mode: TutorPlaybackMode) -> [TutorInkStroke] {
        let scale = margin.glyphHeight
        let gap = 0.55 * scale
        var pieces: [WordPiece] = []

        for (text, ink) in words where !ink.strokes.isEmpty {
            let b = InkGeometry.bbox(ink.strokes)
            if text == "?", var previous = pieces.popLast() {
                let pb = InkGeometry.bbox(previous.strokes)
                let target = 1.55 * 0.58 * scale
                let k = target / max(b.height, 1e-6)
                let question = shifted(ink.strokes, dx: pb.x1 + 0.18 * scale, dy: baseline(previous.strokes) - target,
                                       scale: k, origin: TPoint(b.x0, b.y0))
                previous.strokes += question
                if let previousTimes = previous.times, let times = ink.times {
                    let start = (previousTimes.last?.last ?? 0) + 150
                    previous.times = previousTimes + times.map { $0.map { $0 + start } }
                } else {
                    previous.times = nil
                }
                pieces.append(previous)
            } else {
                let k = (0.58 * scale) / max(ink.body, 1e-6)
                pieces.append(WordPiece(strokes: shifted(ink.strokes, dx: 0, dy: 0, scale: k,
                                                         origin: TPoint(b.x0, b.y0)), times: ink.times))
            }
        }
        guard !pieces.isEmpty else { return [] }

        let availableWidth = margin.canvas.x1 - margin.origin.x
        let maxRow = min(availableWidth, max((math?.width ?? 0) * 1.25, 12.0 * scale))
        var rows: [[WordPiece]] = []
        var row: [WordPiece] = []
        var rowWidth = 0.0
        for piece in pieces {
            var points: [TStroke] = [], times: [[Double]] = []
            for (i, stroke) in piece.strokes.enumerated() {
                let ticks = piece.times.flatMap { $0.indices.contains(i) ? $0[i] : nil }
                let (s, t) = smooth(stroke, times: ticks, subdivisions: 3)
                points.append(s)
                if let t { times.append(t) }
            }
            let word = WordPiece(strokes: points, times: times.count == points.count ? times : nil)
            let width = InkGeometry.bbox(points).width
            if !row.isEmpty && rowWidth + gap + width > maxRow {
                rows.append(row)
                row = []
                rowWidth = 0
            }
            rowWidth += (row.isEmpty ? 0 : gap) + width
            row.append(word)
        }
        if !row.isEmpty { rows.append(row) }

        var placed: [WordPiece] = []
        var y = 0.0
        for row in rows {
            var x = 0.0
            let aligned = row.map { word -> WordPiece in
                let b = InkGeometry.bbox(word.strokes)
                let strokes = shifted(word.strokes, dx: x - b.x0, dy: -baseline(word.strokes))
                x += b.width + gap
                return WordPiece(strokes: strokes, times: word.times)
            }
            let box = InkGeometry.bbox(aligned.flatMap(\.strokes))
            placed += aligned.map { WordPiece(strokes: shifted($0.strokes, dx: 0, dy: y - box.y0), times: $0.times) }
            y += box.height + 0.55 * scale
        }

        // Position from the delivered, smoothed/clamped math, and fit to the remaining page.
        let wordGap = min(0.45 * scale + 3, (margin.canvas.y1 - (math?.y1 ?? margin.origin.y)) * 0.5)
        let top = math.map { $0.y1 + wordGap } ?? margin.origin.y
        let bounds = InkGeometry.bbox(placed.flatMap(\.strokes))
        let fit = min(1, availableWidth / max(bounds.width, 1), (margin.canvas.y1 - top) / max(bounds.height, 1))
        var strokes: [TutorInkStroke] = []
        var cursor = 0.0
        let scaleTime = TutorPlaybackMode.humanDrawScale
        for word in placed {
            let points = shifted(word.strokes, dx: margin.origin.x, dy: top, scale: fit)
            let times = word.times ?? InkTiming.heuristicTimes(word.strokes, glyphHeight: 0.58 * scale)
            var previousEnd: Double?
            for (s, t) in zip(points, times) where !s.isEmpty {
                let ink = TutorInkStroke(points: s, times: t, role: .hintWords)
                if let previousEnd {
                    cursor += TutorMath.clamp((ink.startMs - previousEnd) * scaleTime, 35, 105)
                }
                let timed = ink.retimed(to: (ink.endMs - ink.startMs) * scaleTime).delayed(by: cursor)
                strokes.append(timed)
                cursor = timed.endMs
                previousEnd = ink.endMs
            }
            cursor += 125 * scaleTime
        }
        guard mode == .streamMaxSpeed else { return strokes }
        let speed = min(1.0 / 4.5, 320 / max(strokes.last?.endMs ?? 0, 1))
        return strokes.map { TutorInkStroke(points: $0.points, times: $0.times.map { $0 * speed }, role: .hintWords) }
    }
}

/// A reverse pass starts at the ink actually visible when the user interrupted playback.
struct TutorInkRubOut {
    let id = UUID()
    let start: Date
    let strokes: [TutorInkStroke]
    let durationMs: Double

    init?(playback: TutorInkPlayback, at date: Date) {
        let playhead = playback.playheadMs(at: date)
        let visible = playback.strokes.enumerated().sorted {
            ($0.element.startMs, $0.offset) < ($1.element.startMs, $1.offset)
        }.compactMap { entry -> (TStroke, TutorInkRole)? in
            let points = entry.element.visiblePoints(at: playhead)
            return points.isEmpty ? nil : (points, entry.element.role)
        }
        guard !visible.isEmpty else { return nil }
        start = date
        let points = visible.map { $0.0 }
        let times = InkTiming.heuristicTimes(points)
        let total = times.last?.last ?? 0
        durationMs = min(550, max(80, total / 3.5))
        let scale = durationMs / max(1, total)
        strokes = zip(visible, times).map { ink, times in
            TutorInkStroke(points: ink.0, times: times.map { $0 * scale }, role: ink.1)
        }
    }

    func playheadMs(at date: Date) -> Double {
        let elapsed = max(0, date.timeIntervalSince(start) * 1000)
        return elapsed >= durationMs ? -1 : durationMs - elapsed
    }
}
