import Foundation

/// Lays out the tutor's margin note and marks next to the student's work (port of the web demo's
/// `build_feedback`): a hand-drawn underline under the mistake, a leader arrow, and the note
/// (hint math on top, the question below), placed in open space without covering any ink.
enum FeedbackComposer {
    typealias Timer = ([TStroke]) -> [[Double]]

    struct NotePiece {
        var role: TutorInkRole
        var strokes: [TStroke]
        var times: [[Double]]?
    }

    struct Result {
        var strokes: [TutorInkStroke]
        var notes: [String]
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

    static func capLifts(_ T: [[Double]], capMs: Double = 240) -> [[Double]] {
        guard let first = T.first, let t0 = first.first else { return T }
        var out: [[Double]] = [first.map { $0 - t0 }]
        var shift = 0.0
        for i in 1..<max(1, T.count) {
            let prevEnd = T[i - 1].last ?? t0
            let start = T[i].first ?? prevEnd
            shift += max(0, (start - prevEnd) - capMs)
            out.append(T[i].map { $0 - t0 - shift })
        }
        return out
    }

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

    // MARK: - compose

    static func compose(page: [TStroke], lines: [TutorLine], verdict: TutorVerdict,
                        canvasWidth: Double, canvasHeight: Double,
                        math: (strokes: [TStroke], glyphScale: Double)?,
                        words: [(text: String, ink: WordInk)],
                        timer: Timer, seed: UInt64) -> Result {
        var rng = TutorRNG(seed: seed &+ 5)
        var notes: [String] = []
        let nonEmpty = page.filter { !$0.isEmpty }
        let XH = TutorMath.clamp(nonEmpty.isEmpty ? 40 : InkGeometry.glyphScale(nonEmpty), 14, 160)
        var ai: [TutorInkStroke] = []

        if verdict.status == .correct, let last = lines.last {
            let b = last.box
            let cy = b.midY
            let sz = TutorMath.clamp(0.55 * b.height + 0.35 * XH, 0.8 * XH, 1.6 * XH)
            let kx = min(b.x1 + 0.8 * XH, canvasWidth - 1.4 * sz)
            let pa = TPoint(kx, cy - 0.05 * sz), pb = TPoint(kx + 0.33 * sz, cy + 0.38 * sz)
            let pc = TPoint(kx + 1.05 * sz, cy - 0.68 * sz)
            var check = linspace(pa, pb, 12) + Array(linspace(pb, pc, 26).dropFirst())
            let nx = noise(&rng, check.count, 0.6, k: 5), ny = noise(&rng, check.count, 0.6, k: 5)
            for i in check.indices { check[i].x += nx[i]; check[i].y += ny[i] }
            let T = capLifts(timer([check]))
            let k = min(1.0, 520.0 / max(T[0].last ?? 1, 1))
            ai.append(TutorInkStroke(points: check, times: T[0].map { $0 * k }, role: .check))
            return Result(strokes: ai, notes: notes)
        }
        guard verdict.status == .error, !lines.isEmpty else { return Result(strokes: [], notes: notes) }

        let li = max(1, min(verdict.errorLine == 0 ? lines.count : verdict.errorLine, lines.count)) - 1
        let line = lines[li]
        let lstrokes = line.strokeIndices.map { page[$0] }.filter { !$0.isEmpty }
        let lb = line.box

        // ---------------------------------------------------------------- note layout (note-local, y down)
        let MXH = 0.62 * XH
        var pieces: [NotePiece] = []
        var yCursor = 0.0
        var mathWidth = 0.0
        if let m = math, !m.strokes.isEmpty {
            let k = MXH / max(m.glyphScale, 1e-6) * 1.40
            let b = InkGeometry.bbox(m.strokes)
            let A = shifted(m.strokes, dx: 0, dy: 0, scale: k, origin: TPoint(b.x0, b.y0))
            pieces.append(NotePiece(role: .hintMath, strokes: A, times: nil))
            let ab = InkGeometry.bbox(A)
            yCursor = ab.y1 + 0.45 * MXH
            mathWidth = ab.x1
        }

        // scale each word by its letter body; a trailing '?' joins the word before it
        var rowWords: [NotePiece] = []
        for (text, ink) in words where !ink.strokes.isEmpty {
            let b = InkGeometry.bbox(ink.strokes)
            if text == "?", var prev = rowWords.popLast() {
                let pb = InkGeometry.bbox(prev.strokes)
                let target = 1.55 * 0.58 * MXH
                let k = target / max(b.height, 1e-6)
                let qBase = baseline(prev.strokes)
                let q = shifted(ink.strokes, dx: pb.x1 + 0.18 * MXH, dy: qBase - target, scale: k, origin: TPoint(b.x0, b.y0))
                let prevEnd = prev.times?.last?.last ?? 0
                let qTimes = ink.times.map { $0.map { $0.map { $0 + prevEnd + 150 } } }
                prev.strokes += q
                if let pt = prev.times, let qt = qTimes { prev.times = pt + qt } else { prev.times = nil }
                rowWords.append(prev)
                continue
            }
            let k = (0.58 * MXH) / max(ink.body, 1e-6)
            rowWords.append(NotePiece(role: .hintWords,
                                      strokes: shifted(ink.strokes, dx: 0, dy: 0, scale: k, origin: TPoint(b.x0, b.y0)),
                                      times: ink.times))
        }
        if !rowWords.isEmpty {
            // balanced line breaking: as few rows as fit ~maxRow, with similar widths
            let maxRow = max(mathWidth * 1.25, 12.0 * MXH)
            let gap = 0.55 * MXH
            let widths = rowWords.map { InkGeometry.bbox($0.strokes).x1 }
            let total = widths.reduce(0, +) + gap * Double(max(0, widths.count - 1))
            let nRows = max(1, Int((total / maxRow).rounded(.up)))
            let target = total / Double(nRows)
            var rows: [[NotePiece]] = []
            var cur: [NotePiece] = []
            var curW = 0.0
            for (W, w) in zip(rowWords, widths) {
                var newW = curW + (cur.isEmpty ? 0 : gap) + w
                if !cur.isEmpty && rows.count < nRows - 1 && abs(newW - target) > abs(curW - target) {
                    rows.append(cur)
                    cur = []
                    newW = w
                }
                curW = newW
                cur.append(W)
            }
            if !cur.isEmpty { rows.append(cur) }
            for (r, row) in rows.enumerated() {
                let bases = row.map { baseline($0.strokes) }
                let topRef = max(bases.max() ?? 0, 0)
                var x = (0.10 + 0.12 * Double(r)) * MXH
                var rowBottom = yCursor
                for (W, b) in zip(row, bases) {
                    let jit = (rng.uniform() * 0.08 - 0.04) * MXH
                    let dy = yCursor + (topRef - b) + jit
                    var placed = W
                    placed.strokes = shifted(W.strokes, dx: x, dy: dy)
                    pieces.append(placed)
                    x = InkGeometry.bbox(placed.strokes).x1 + gap
                    rowBottom = max(rowBottom, yCursor + topRef + jit)
                }
                yCursor = rowBottom + 0.85 * MXH
            }
        }
        guard !pieces.isEmpty else { return Result(strokes: [], notes: notes) }
        let nb0 = InkGeometry.bbox(pieces.flatMap(\.strokes))
        for i in pieces.indices { pieces[i].strokes = shifted(pieces[i].strokes, dx: -nb0.x0, dy: -nb0.y0) }
        let nw = nb0.width, nh = nb0.height

        // ---------------------------------------------------------------- place the note in open space
        let pad = 0.35 * XH
        let boxes = nonEmpty.map { InkGeometry.bbox($0) }
        func collisions(_ x: Double, _ y: Double, _ w: Double, _ h: Double) -> Double {
            boxes.reduce(0) { acc, b in
                let ix = max(0, min(b.x1, x + w + pad) - max(b.x0, x - pad))
                let iy = max(0, min(b.y1, y + h + pad) - max(b.y0, y - pad))
                return acc + ix * iy
            }
        }
        let lcy = lb.midY
        let margin = 12.0
        let rightRoom = canvasWidth - (lb.x1 + 2.5 * XH) - margin
        var cands: [(side: String, sc: Double, x: Double, y: Double, pref: Double)] = []
        for sc in [1.0, 0.85, 0.72] {
            let w = nw * sc, h = nh * sc
            for dyf in [0.0, -0.35, 0.35, -0.7, 0.7] {
                cands.append(("right", sc, lb.x1 + 2.5 * XH, lcy - h / 2 + dyf * h, rightRoom >= max(260, w) ? 0 : 1))
            }
            for dxf in [0.0, 0.3, 0.6] {
                cands.append(("below", sc, lb.x0 + dxf * lb.width, lb.y1 + 0.8 * XH, 2))
            }
            cands.append(("above", sc, lb.x0 + 0.3 * lb.width, lb.y0 - 0.8 * XH - h, 3))
        }
        var best = cands[0]
        var bestScore = Double.infinity
        for c in cands {
            let w = nw * c.sc, h = nh * c.sc
            let x = TutorMath.clamp(c.x, margin, max(margin, canvasWidth - w - margin))
            let y = TutorMath.clamp(c.y, margin, max(margin, canvasHeight - h - margin))
            let col = collisions(x, y, w, h)
            let off = max(0, x + w - (canvasWidth - margin)) + max(0, y + h - (canvasHeight - margin))
            let score = col * 50 + off * 1e3 + c.pref * 1500 + (1 - c.sc) * 4000 + abs(y + h / 2 - lcy) * 0.5
            if score < bestScore { best = (c.side, c.sc, x, y, c.pref); bestScore = score }
        }
        notes.append("note \(best.side) scale \(best.sc) collisions \(Int(collisions(best.x, best.y, nw * best.sc, nh * best.sc)))")
        let rot = (best.side == "right" ? -1.4 : -0.8) * Double.pi / 180
        let (cr, sr) = (cos(rot), sin(rot))
        let c0y = nh * best.sc / 2
        for i in pieces.indices {
            pieces[i].strokes = pieces[i].strokes.map { $0.map { p in
                let x = p.x * best.sc, y = p.y * best.sc - c0y
                return TPoint(cr * x - sr * y + best.x, sr * x + cr * y + c0y + best.y)
            } }
        }

        // ---------------------------------------------------------------- marks anchored to the error line
        let eq = LineSegmenter.findEquals(lstrokes, glyph: XH)
        var sel = lstrokes
        switch verdict.errorRegion {
        case .right:
            let cut = eq?.1 ?? lb.midX
            sel = lstrokes.filter { InkGeometry.bbox($0).midX > cut }
        case .left:
            let cut = eq?.0 ?? lb.midX
            sel = lstrokes.filter { InkGeometry.bbox($0).midX < cut }
        case .whole:
            break
        }
        if sel.isEmpty { sel = lstrokes }
        let rb = InkGeometry.bbox(sel)
        let bottoms = sel.filter { !InkGeometry.isHorizontal($0) }.map { InkGeometry.bbox($0).y1 }
        let base = bottoms.isEmpty ? lb.y1 : TutorMath.median(bottoms)
        let n = 46
        let un = noise(&rng, n, 0.025 * XH)
        let ux0 = rb.x0 - 0.15 * XH, ux1 = rb.x1 + 0.18 * XH
        let underline: TStroke = (0..<n).map { i in
            let u = Double(i) / Double(n - 1)
            return TPoint(ux0 + u * (ux1 - ux0), base + 0.30 * XH - u * 0.05 * XH + un[i] + 0.03 * XH * sin(u * Double.pi))
        }

        let nb = InkGeometry.bbox(pieces.flatMap(\.strokes))
        let uLast = underline[underline.count - 1], uFirst = underline[0]
        let P0: TPoint, P3: TPoint
        switch best.side {
        case "right":
            P0 = TPoint(uLast.x + 0.30 * XH, uLast.y - 0.25 * XH)
            P3 = TPoint(nb.x0 - 0.30 * XH, nb.midY + 0.15 * XH)
        case "below":
            P0 = TPoint(0.5 * (uFirst.x + uLast.x), uLast.y + 0.30 * XH)
            P3 = TPoint(TutorMath.clamp(P0.x, nb.x0 + 0.3 * XH, max(nb.x0 + 0.3 * XH, nb.x1 - 0.3 * XH)), nb.y0 - 0.30 * XH)
        default:
            P0 = TPoint(0.5 * (uFirst.x + uLast.x), lb.y0 - 0.25 * XH)
            P3 = TPoint(TutorMath.clamp(P0.x, nb.x0 + 0.3 * XH, max(nb.x0 + 0.3 * XH, nb.x1 - 0.3 * XH)), nb.y1 + 0.30 * XH)
        }
        let d = P3 - P0
        let dd = max(d.length, 1e-3)
        let nrm = TPoint(-d.y / dd, d.x / dd)
        let bend = 0.22 * dd * (best.side == "right" ? 1 : -1)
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
        let arrowOK = dd > 0.9 * XH

        // ---------------------------------------------------------------- timing + playback order
        let smoothed: [NotePiece] = pieces.map { p in
            var out = p
            var ts: [[Double]] = []
            var ss: [TStroke] = []
            for (j, s) in p.strokes.enumerated() {
                let (sp, st) = smooth(s, times: p.times?[j], subdivisions: 3)
                ss.append(sp)
                if let st { ts.append(st) }
            }
            out.strokes = ss
            out.times = (p.times != nil && ts.count == ss.count) ? ts : nil
            return out
        }
        let tUnder = timer([underline])
        let tArrow = arrowOK ? timer([shaft] + heads) : []
        let tPieces: [[[Double]]] = smoothed.map { $0.times ?? timer($0.strokes) }

        var seq: [(role: TutorInkRole, strokes: [TStroke], T: [[Double]], target: Double?)] = [(.underline, [underline], tUnder, 520)]
        if arrowOK { seq.append((.arrow, [shaft] + heads, tArrow, 720)) }
        let capped = tPieces.map { capLifts($0) }
        let rawNote = capped.reduce(0) { $0 + ($1.last?.last ?? 0) }
        let nStrokes = Double(smoothed.reduce(0) { $0 + $1.strokes.count })
        let budget = TutorMath.clamp(300 * nStrokes, 2400, 5200)
        let kNote = min(1.0, budget / max(rawNote, 1))
        notes.append(String(format: "note speed-up x%.2f", 1 / kNote))
        for (p, c) in zip(smoothed, capped) { seq.append((p.role, p.strokes, c, nil)) }

        var tCursor = 0.0
        for item in seq {
            let T = item.target != nil ? capLifts(item.T) : item.T
            let end = T.last?.last ?? 1
            let k = item.target.map { min(1.0, $0 / max(end, 1)) } ?? kNote
            for (s, ts) in zip(item.strokes, T) where !s.isEmpty && ts.count == s.count {
                ai.append(TutorInkStroke(points: s, times: ts.map { $0 * k + tCursor }, role: item.role))
            }
            if let last = ai.last {
                tCursor = last.endMs + ((item.role == .hintMath || item.role == .hintWords) ? 220 : 160)
            }
        }
        return Result(strokes: ai, notes: notes)
    }
}
