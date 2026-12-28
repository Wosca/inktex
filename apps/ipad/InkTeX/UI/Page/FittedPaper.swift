import PencilKit
import SwiftUI

/// Paper that covers its window. It shrinks if the ink does not fit into the window, for example after a rotation; the
/// ink keeps its coordinates whatever the scale is.
struct FittedPaper<Layers: View>: View {
    @ObservedObject var canvas: PencilCanvasController
    /// In the coordinates of the ink.
    @Binding var size: CGSize
    @ViewBuilder let layers: Layers

    @State private var window = CGSize.zero
    @State private var scale: CGFloat = 1

    private var paper: CGSize { CGSize(width: window.width / scale, height: window.height / scale) }

    var body: some View {
        ZStack { layers }
            .frame(width: paper.width, height: paper.height)
            .scaleEffect(scale, anchor: .topLeading)
            .frame(minWidth: 0, maxWidth: .infinity, minHeight: 0, maxHeight: .infinity, alignment: .topLeading)
            .background {
                GeometryReader { geometry in
                    Color.clear
                        .onAppear { window = geometry.size }
                        .onChange(of: geometry.size) { _, size in window = size }
                }
            }
            // Clearing the canvas and playing a demo change the drawing without a pen.
            .onChange(of: canvas.strokeCount) { fitInk() }
            .onChange(of: window) { fitInk(again: true) }
            .onChange(of: paper) { size = paper }
    }

    /// Shrinks the paper until all ink is in the window.
    /// - Parameter again: Also enlarges it again, which would be a surprise while writing.
    private func fitInk(again: Bool = false) {
        guard window.width > 0, window.height > 0 else { return }
        guard let ink = canvas.canvasView?.drawing.bounds, !ink.isEmpty else { return scale = 1 }
        // The pen's width may reach over the edge.
        func fits(_ size: CGSize) -> Bool { ink.maxX <= size.width + 8 && ink.maxY <= size.height + 8 }
        if fits(window) {
            if again { scale = 1 }
        } else if again || !fits(paper) {
            scale = min(1, window.width / (ink.maxX + 24), window.height / (ink.maxY + 24))
        }
    }
}
