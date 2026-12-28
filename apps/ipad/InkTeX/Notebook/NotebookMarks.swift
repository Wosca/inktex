import InkTeXCAS
import SwiftUI

/// A slip on the page: where its underline goes, and what the hint ladder may say about it.
struct NotebookSlip {
    let mark: CheckMark
    let verdict: TutorVerdict
    let opening: FeedbackComposer.Opening
    let underline: [CGPoint]
    let frame: CGRect

    /// The slips by equation id. Each exercise is looked at on its own, so that no arrow points into another one.
    static func all(_ content: PageContent, _ review: PageReview, paper: CGSize, vocabulary: Set<String>, mode: TutorPlaybackMode) -> [UInt64: NotebookSlip] {
        guard review.mistakes > 0, paper.width > 0, paper.height > 0 else { return [:] }
        var page: [TStroke] = [], lines: [UInt64: TutorLine] = [:]
        for object in content.objects {
            let first = page.count
            page += object.strokes.map { $0.points.map { TPoint($0.x, $0.y) } }
            guard object.kind == .equation else { continue }
            let box = object.bounds
            lines[object.id] = TutorLine(
                index: 0, latex: object.latex ?? "", strokeIndices: Array(first..<page.count),
                box: TBox(x0: box.minX, y0: box.minY, x1: box.maxX, y1: box.maxY))
        }
        // Labels of a graph stand in no working.
        let columns = review.columns + Set(review.marks.keys).subtracting(review.columns.joined()).map { [$0] }
        var slips: [UInt64: NotebookSlip] = [:]
        for column in columns {
            for (row, id) in column.enumerated() {
                guard let mark = review.marks[id], mark.level == .wrong else { continue }
                let start = column[...row].lastIndex { review.starts.contains($0) } ?? 0
                let working = column[start...row].compactMap { lines[$0] }
                guard working.count == row - start + 1 else { continue }
                let verdict = TutorCASDiagnoser.slip(mark, line: working.count - 1, page: working.map(\.latex), vocabulary)
                let opening = FeedbackComposer.begin(
                    page: page, lines: working, verdict: verdict, canvasWidth: paper.width, canvasHeight: paper.height, mode: mode, seed: id & 0xFFFF_FFFF)
                let points = opening.strokes.first { $0.role == .underline }?.points.map { CGPoint(x: $0.x, y: $0.y) } ?? []
                slips[id] = NotebookSlip(
                    mark: mark, verdict: verdict, opening: opening, underline: points,
                    frame: Path { $0.addLines(points) }.boundingRect)
            }
        }
        return slips
    }
}

/// A small sign in the margin beside a line.
struct NotebookSign: Identifiable, Equatable {
    enum Kind {
        case right
        /// Right in itself, on top of a slip further up.
        case carried
        case unfinished, misread
    }

    static let size = CGSize(width: 20, height: 20)

    let id: UInt64
    let kind: Kind
    let frame: CGRect

    /// Signs of the same working stand below each other, as a teacher would write them.
    static func all(_ content: PageContent, _ review: PageReview, paper: CGSize) -> [NotebookSign] {
        let bounds = Dictionary(content.equations.map { ($0.id, $0.bounds) }, uniquingKeysWith: { a, _ in a })
        let margins = Dictionary(review.columns.flatMap { column in
            let margin = column.compactMap { bounds[$0]?.minX }.min() ?? 0
            return column.map { ($0, margin) }
        }, uniquingKeysWith: { a, _ in a })
        return content.equations.compactMap { equation in
            guard let mark = review.marks[equation.id], let kind = Kind(mark) else { return nil }
            let line = equation.bounds, margin = margins[equation.id] ?? line.minX
            func frame(_ x: CGFloat) -> CGRect { CGRect(origin: CGPoint(x: x, y: line.midY - size.height / 2), size: size) }
            let choices = [line.minX - margin < 90 ? margin : line.minX, line.minX].map { frame($0 - size.width - 14) } + [frame(line.maxX + 14)]
            let isFree = { (sign: CGRect) in
                sign.minX >= 4 && sign.maxX <= paper.width - 4
                    && !content.objects.contains { $0.id != equation.id && $0.kind != .box && $0.bounds.intersects(sign) }
            }
            return NotebookSign(id: equation.id, kind: kind, frame: choices.first(where: isFree) ?? choices[1])
        }
    }
}

private extension NotebookSign.Kind {
    init?(_ mark: CheckMark) {
        switch mark.level {
        case .correct: self = mark.follows == nil ? .right : .carried
        case .incomplete: self = .unfinished
        case .misread: self = .misread
        // It has its underline.
        case .wrong: return nil
        }
    }
}

/// What the check says about the page, drawn by a calm pen below the ink.
struct NotebookMarks: View {
    let content: PageContent
    let review: PageReview
    let signs: [NotebookSign]
    let slips: [UInt64: NotebookSlip]
    /// The hint ladder draws the underline of this one.
    let opened: UInt64?
    let paper: CGSize
    let showsStructure: Bool

    var body: some View {
        ZStack {
            if showsStructure { structure }
            ForEach(signs) { sign in
                SignView(kind: sign.kind)
                    .frame(width: sign.frame.width, height: sign.frame.height)
                    .position(x: sign.frame.midX, y: sign.frame.midY)
                    .id("\(sign.id) \(sign.kind)")
                    .transition(.opacity)
            }
            ForEach(slips.sorted { $0.key < $1.key }, id: \.key) { id, slip in
                Underline(points: slip.underline, pips: TutorEscalationTarget.pipRect(underline: slip.frame, canvas: CGRect(origin: .zero, size: paper)))
                    .opacity(opened == id ? 0 : 1)
                    .transition(.opacity)
            }
        }
        .animation(.easeOut(duration: 0.25), value: signs)
        .animation(.easeOut(duration: 0.25), value: slips.keys.sorted())
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    /// Boxes and arrows as the page model sees them, no louder than a highlighter.
    private var structure: some View {
        Canvas { context, _ in
            for object in content.objects {
                switch object.kind {
                case .box:
                    context.fill(Path(roundedRect: object.bounds, cornerRadius: 10, style: .continuous), with: .color(NotebookPalette.slate.opacity(0.07)))
                case .arrow where !review.graphs.contains(where: { $0.intersects(object.bounds) }):
                    context.stroke(object.inkPath, with: .color(NotebookPalette.amber.opacity(0.18)),
                                   style: StrokeStyle(lineWidth: 12, lineCap: .round, lineJoin: .round))
                case .arrow, .equation, .text, .drawing, .mark: break
                }
            }
        }
    }
}

private struct Underline: View {
    let points: [CGPoint]
    let pips: CGRect

    var body: some View {
        ZStack {
            PenStroke(path: Path { $0.addLines(points) }, color: EscalationInkOverlay.markColor, seconds: 0.5)
            HStack(spacing: 4.3) {
                Circle().fill(NotebookPalette.terracotta.opacity(0.62))
                Circle().stroke(NotebookPalette.terracotta.opacity(0.42))
                Circle().stroke(NotebookPalette.terracotta.opacity(0.42))
            }
            .frame(width: pips.width, height: 5.2)
            .position(x: pips.midX, y: pips.midY)
        }
    }
}

private struct SignView: View {
    let kind: NotebookSign.Kind

    private static let tick = Path { path in
        path.move(to: CGPoint(x: 2.5, y: 11))
        path.addQuadCurve(to: CGPoint(x: 7, y: 16.5), control: CGPoint(x: 5, y: 13))
        path.addQuadCurve(to: CGPoint(x: 18, y: 3), control: CGPoint(x: 10, y: 9))
    }

    var body: some View {
        switch kind {
        case .right: PenStroke(path: Self.tick, color: NotebookPalette.sage, seconds: 0.32)
        case .carried: PenStroke(path: Self.tick, color: NotebookPalette.sage.opacity(0.36), seconds: 0.32)
        case .unfinished:
            HStack(spacing: 3) {
                ForEach(0..<3) { _ in Circle().frame(width: 4, height: 4) }
            }
            .foregroundStyle(NotebookPalette.amber)
        case .misread: Text("?").font(.system(size: 19, weight: .semibold, design: .serif)).foregroundStyle(NotebookPalette.slate)
        }
    }
}

/// Drawn once, when it appears.
private struct PenStroke: View {
    let path: Path
    let color: Color
    let seconds: Double

    @Environment(\.accessibilityReduceMotion) private var reducesMotion
    @State private var progress: CGFloat = 0

    var body: some View {
        path.trim(from: 0, to: progress)
            .stroke(color, style: StrokeStyle(lineWidth: 2.2, lineCap: .round, lineJoin: .round))
            .onAppear { withAnimation(reducesMotion ? nil : .easeInOut(duration: seconds)) { progress = 1 } }
    }
}
