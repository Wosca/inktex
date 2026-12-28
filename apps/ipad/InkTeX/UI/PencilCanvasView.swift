import PencilKit
import SwiftUI
import UIKit

/// PencilKit registers undo with the nearest responder's undo manager, which all canvases in a window would share.
private final class InkCanvas: PKCanvasView {
    private let ownUndoManager = UndoManager()
    override var undoManager: UndoManager? { ownUndoManager }

    private var drawnSize = CGSize.zero

    override func layoutSubviews() {
        super.layoutSubviews()
        guard bounds.size != drawnSize else { return }
        drawnSize = bounds.size
        scheduleRedraw()
    }

    override func didMoveToWindow() {
        super.didMoveToWindow()
        if window != nil { scheduleRedraw() }
    }

    func scheduleRedraw() {
        NSObject.cancelPreviousPerformRequests(withTarget: self, selector: #selector(redraw), object: nil)
        perform(#selector(redraw), with: nil, afterDelay: 0.1)
    }

    /// After a change of size, style or window PencilKit can leave part of the ink undrawn until the drawing is set again.
    @objc private func redraw() {
        guard window != nil, !drawing.strokes.isEmpty else { return }
        // Setting the drawing now would cut off the stroke under the pen.
        if [.began, .changed].contains(drawingGestureRecognizer.state) { return scheduleRedraw() }
        let listener = delegate, ink = drawing
        delegate = nil
        // The same drawing again: undo no longer finds its strokes in a rebuilt one.
        drawing = PKDrawing()
        drawing = ink
        delegate = listener
    }
}

public final class PencilCanvasController: ObservableObject {
    /// Owned here, so the ink outlives the view that shows it.
    private(set) var canvasView: PKCanvasView?
    @Published public private(set) var canUndo: Bool = false
    @Published public private(set) var canRedo: Bool = false
    @Published public private(set) var strokeCount: Int = 0

    /// A stroke starts or ends, before the drawing changes.
    var onPenDown: () -> Void = {}
    var onPenUp: () -> Void = {}

    /// A finger just came down on something that can be tapped. PencilKit reports that as the start of a stroke, too.
    var isTapLikely: Bool { targetTouch.map { $0.duration(to: .now) < .milliseconds(400) } ?? false }
    private var targetTouch: ContinuousClock.Instant?
    func fingerLandedOnTarget() { targetTouch = .now }

    /// PencilKit may resample the path of a stroke it did not record itself, so the points of added strokes are kept.
    private struct AddedStroke {
        let points: [RawStrokePoint]
        let pathCount: Int
    }
    private var addedStrokes: [Date: AddedStroke] = [:]
    private var partialLayer: CAShapeLayer?

    static let penWidth: CGFloat = 3.5
    /// PencilKit turns black into white in Dark Mode, but not `.label`, which it would turn twice.
    var penColor = UIColor.black

    public init() {}

    public func clear() {
        guard let canvasView else { return }
        partialLayer?.removeFromSuperlayer()
        partialLayer = nil
        addedStrokes = [:]
        canvasView.drawing = PKDrawing()
        canvasView.undoManager?.removeAllActions()
        canvasView.setNeedsDisplay()
        // Update synchronously on main thread so UI state clears with zero delay
        canUndo = false
        canRedo = false
        strokeCount = 0
    }

    public func undo() {
        canvasView?.undoManager?.undo()
        syncState()
    }

    public func redo() {
        canvasView?.undoManager?.redo()
        syncState()
    }

    public func extractRawStrokes() -> [RawStroke] {
        guard let drawing = canvasView?.drawing else { return [] }
        var result: [RawStroke] = []
        result.reserveCapacity(drawing.strokes.count)

        for stroke in drawing.strokes {
            let path = stroke.path
            guard path.count > 0 else { continue }
            let transform = stroke.transform
            if transform.isIdentity, let added = addedStrokes[path.creationDate], added.pathCount == path.count {
                result.append(RawStroke(points: added.points))
                continue
            }
            let baseMs = path.creationDate.timeIntervalSince1970 * 1000.0
            var pts: [RawStrokePoint] = []
            pts.reserveCapacity(path.count)
            for idx in 0..<path.count {
                let sample = path[idx]
                let loc = sample.location.applying(transform)
                pts.append(
                    RawStrokePoint(
                        x: Double(loc.x),
                        y: Double(loc.y),
                        timeMs: baseMs + sample.timeOffset * 1000.0
                    )
                )
            }
            if !pts.isEmpty {
                result.append(RawStroke(points: pts))
            }
        }
        return result
    }

    func syncState() {
        DispatchQueue.main.async { [weak self] in
            guard let self, let canvasView = self.canvasView else { return }
            self.canUndo = canvasView.undoManager?.canUndo ?? false
            self.canRedo = canvasView.undoManager?.canRedo ?? false
            self.strokeCount = canvasView.drawing.strokes.count
        }
    }

    @MainActor
    func canvas() -> PKCanvasView {
        if let canvasView { return canvasView }
        let canvas = InkCanvas()
        canvas.backgroundColor = .clear
        canvas.isOpaque = false
        canvas.tool = PKInkingTool(.pen, color: penColor, width: Self.penWidth)
        canvas.alwaysBounceVertical = false
        canvas.alwaysBounceHorizontal = false
        canvas.registerForTraitChanges([UITraitUserInterfaceStyle.self]) { (canvas: InkCanvas, _) in canvas.scheduleRedraw() }
        canvasView = canvas
        return canvas
    }

    // MARK: - Strokes from code

    /// The canvas holds strokes that did not come from `addStrokes`.
    var hasUserInk: Bool {
        canvasView?.drawing.strokes.contains { addedStrokes[$0.path.creationDate] == nil } ?? false
    }

    /// Adds finished strokes as if they had been written. `extractRawStrokes()` returns their points unchanged.
    /// Every point needs a time, and every stroke its own start time.
    @MainActor
    func addStrokes(_ strokes: [RawStroke]) {
        let added = strokes.compactMap { stroke -> PKStroke? in
            guard let start = stroke.points.first?.timeMs else { return nil }
            let points = stroke.points.map { point in
                PKStrokePoint(
                    location: CGPoint(x: point.x, y: point.y), timeOffset: ((point.timeMs ?? start) - start) / 1000,
                    size: CGSize(width: Self.penWidth, height: Self.penWidth), opacity: 1, force: 1, azimuth: 0,
                    altitude: .pi / 2)
            }
            let path = PKStrokePath(controlPoints: points, creationDate: Date(timeIntervalSince1970: start / 1000))
            addedStrokes[path.creationDate] = AddedStroke(points: stroke.points, pathCount: path.count)
            return PKStroke(ink: PKInk(.pen, color: penColor), path: path)
        }
        let canvas = canvas()
        canvas.drawing = PKDrawing(strokes: canvas.drawing.strokes + added)
        syncState()
    }

    /// Shows the stroke being written in a layer over the canvas; PencilKit would redraw the whole drawing for each point.
    @MainActor
    func showPartialStroke(_ points: ArraySlice<RawStrokePoint>) {
        guard let first = points.first else { return }
        let path = CGMutablePath()
        path.move(to: CGPoint(x: first.x, y: first.y))
        // A line to the start itself makes a single point show up as a dot.
        path.addLines(between: (points.prefix(1) + points).map { CGPoint(x: $0.x, y: $0.y) })

        let canvas = canvas()
        let layer = partialLayer ?? CAShapeLayer()
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        if partialLayer == nil {
            layer.fillColor = nil
            layer.lineWidth = Self.penWidth
            layer.lineCap = .round
            layer.lineJoin = .round
            layer.zPosition = 1
            layer.strokeColor = (penColor == .black ? UIColor.label : penColor).resolvedColor(with: canvas.traitCollection).cgColor
            canvas.layer.addSublayer(layer)
            partialLayer = layer
        }
        layer.path = path
        CATransaction.commit()
    }

    /// Call after `addStrokes` with the finished stroke.
    @MainActor
    func removePartialStroke() {
        guard let layer = partialLayer else { return }
        partialLayer = nil
        // PencilKit draws the finished stroke a few frames later; until then the layer stays, or the stroke would blink.
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.2) { layer.removeFromSuperlayer() }
    }
}

public struct PencilCanvasView: UIViewRepresentable {
    @ObservedObject var controller: PencilCanvasController
    var pencilOnly: Bool
    var isDark: Bool
    var onDrawingChanged: ([RawStroke]) -> Void
    var onBeginStroke: (() -> Void)? = nil
    var onEndStroke: ((ContinuousClock.Instant) -> Void)? = nil

    public func makeCoordinator() -> Coordinator {
        Coordinator(controller: controller, onDrawingChanged: onDrawingChanged,
                    onBeginStroke: onBeginStroke, onEndStroke: onEndStroke)
    }

    public func makeUIView(context: Context) -> PKCanvasView {
        let canvas = controller.canvas()
        canvas.overrideUserInterfaceStyle = isDark ? .dark : .light
        canvas.drawingPolicy = pencilOnly ? .pencilOnly : .anyInput
        canvas.delegate = context.coordinator
        return canvas
    }

    public func updateUIView(_ uiView: PKCanvasView, context: Context) {
        let targetStyle: UIUserInterfaceStyle = isDark ? .dark : .light
        if uiView.overrideUserInterfaceStyle != targetStyle {
            uiView.overrideUserInterfaceStyle = targetStyle
        }
        uiView.drawingPolicy = pencilOnly ? .pencilOnly : .anyInput
        context.coordinator.onDrawingChanged = onDrawingChanged
        context.coordinator.onBeginStroke = onBeginStroke
        context.coordinator.onEndStroke = onEndStroke
    }

    public final class Coordinator: NSObject, PKCanvasViewDelegate {
        let controller: PencilCanvasController
        var onDrawingChanged: ([RawStroke]) -> Void
        var onBeginStroke: (() -> Void)?
        var onEndStroke: ((ContinuousClock.Instant) -> Void)?

        init(controller: PencilCanvasController, onDrawingChanged: @escaping ([RawStroke]) -> Void,
             onBeginStroke: (() -> Void)?, onEndStroke: ((ContinuousClock.Instant) -> Void)?) {
            self.controller = controller
            self.onDrawingChanged = onDrawingChanged
            self.onBeginStroke = onBeginStroke
            self.onEndStroke = onEndStroke
        }

        public func canvasViewDrawingDidChange(_ canvasView: PKCanvasView) {
            controller.syncState()
            onDrawingChanged(controller.extractRawStrokes())
        }

        public func canvasViewDidBeginUsingTool(_ canvasView: PKCanvasView) {
            controller.onPenDown()
            onBeginStroke?()
        }

        public func canvasViewDidEndUsingTool(_ canvasView: PKCanvasView) {
            controller.onPenUp()
            onEndStroke?(.now)
        }
    }
}
