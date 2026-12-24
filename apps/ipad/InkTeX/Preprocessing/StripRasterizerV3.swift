import Foundation

/// The image input of `inktex-onnx-v3` models: channel 0 is ink, channel 1 is stroke order.
struct StripV3: Sendable {
    /// Two planes of `height * width` bytes.
    let pixels: [UInt8]
    let height: Int
    /// A width bucket. Columns from `imageWidth` on are padding.
    let width: Int
    let imageWidth: Int
    let scale: Double

    var ink: ArraySlice<UInt8> { pixels[..<(height * width)] }
    var order: ArraySlice<UInt8> { pixels[(height * width)...] }
}

/// Byte-exact port of `render_strokes_to_strip_v3` (`ml/v3/vision_raster_v3.py`).
/// Keeps its supersampled canvas between calls, so use one instance per queue.
final class StripRasterizerV3 {
    private static let supersample = 3
    /// Pillow's BOX filter for n of 9 subpixels at 255.
    private static let inkLevels: [UInt8] = [0, 28, 57, 85, 113, 142, 170, 198, 227, 255]

    private let config: ModelManifestV3.Vision
    /// Holds the order channel only: ink is wherever it is not 0, because progress starts at 1.
    private var canvas = PillowCanvas()

    init(config: ModelManifestV3.Vision) { self.config = config }

    /// Gives the canvas memory back.
    func releaseMemory() { canvas = PillowCanvas() }

    func render(_ strokes: [RawStroke]) -> StripV3 {
        let height = config.height, padding = Double(config.padding), buckets = config.widthBuckets
        let clean = strokes.map { $0.points.filter { $0.x.isFinite && $0.y.isFinite } }.filter { !$0.isEmpty }
        let points = clean.joined()
        guard let minX = points.map(\.x).min(), let maxX = points.map(\.x).max(),
              let minY = points.map(\.y).min(), let maxY = points.map(\.y).max() else {
            return StripV3(
                pixels: [UInt8](repeating: 0, count: 2 * height * buckets[0]), height: height, width: buckets[0],
                imageWidth: max(config.widthMultiple, 2 * config.padding), scale: 1)
        }

        // Aim for a fixed glyph height, but never outgrow the strip.
        let extentX = maxX - minX, extentY = maxY - minY
        let glyphScale = config.targetGlyphPx / max(InkPreprocessorV2.estimateGlyphScale(strokes: strokes), 1e-6)
        let heightScale = extentY > 1e-9 ? (Double(height) - 2 * padding) / extentY : glyphScale
        let widthScale = extentX > 1e-9 ? (Double(buckets[buckets.count - 1]) - 2 * padding) / extentX : glyphScale
        let scale = min(glyphScale, heightScale, widthScale)
        let usedWidth = Int(ceil(extentX * scale + 2 * padding))
        let width = buckets.first { usedWidth <= $0 } ?? buckets[buckets.count - 1]
        let offsetX = padding - minX * scale
        let offsetY = (Double(height) - extentY * scale) / 2 - minY * scale

        let ss = Self.supersample
        let strokeWidth = max(1.6, min(3.6, config.targetGlyphPx / 14))
        let lineWidth = max(1, Int((strokeWidth * Double(ss)).rounded(.toNearestOrEven)))
        let radius = Double(lineWidth) / 2
        let lastIndex = Double(max(points.count - 1, 1))
        canvas.reset(width: width * ss, height: height * ss)

        var index = 0
        for stroke in clean {
            var previous: (x: Double, y: Double)?
            for (i, point) in stroke.enumerated() {
                let x = (point.x * scale + offsetX) * Double(ss), y = (point.y * scale + offsetY) * Double(ss)
                let value = UInt8(1 + Int((254 * Double(index) / lastIndex).rounded(.toNearestOrEven)))
                index += 1
                if let previous {
                    // Skip points that moved less than one subpixel, except the last.
                    if i < stroke.count - 1, max(abs(x - previous.x), abs(y - previous.y)) < 1 { continue }
                    canvas.line(from: previous, to: (x, y), width: lineWidth, value: value)
                }
                canvas.ellipse(x0: x - radius, y0: y - radius, x1: x + radius, y1: y + radius, value: value)
                previous = (x, y)
            }
        }
        return StripV3(
            pixels: downsample(height: height, width: width), height: height, width: width,
            imageWidth: min(width, max(config.widthMultiple, usedWidth)), scale: scale)
    }

    /// 3x3 blocks: mean for ink, maximum for order.
    private func downsample(height: Int, width: Int) -> [UInt8] {
        var pixels = [UInt8](repeating: 0, count: 2 * height * width)
        guard !canvas.drawnRows.isEmpty else { return pixels }
        let stride = canvas.width
        let rows = canvas.drawnRows.lowerBound / 3...(canvas.drawnRows.upperBound - 1) / 3
        let columns = canvas.drawnColumns.lowerBound / 3...(canvas.drawnColumns.upperBound - 1) / 3
        pixels.withUnsafeMutableBufferPointer { out in
            Self.inkLevels.withUnsafeBufferPointer { levels in
                for y in rows {
                    let source = canvas.pixels + 3 * y * stride
                    for x in columns {
                        var lit = 0
                        var latest: UInt8 = 0
                        for row in 0..<3 {
                            let block = source + row * stride + 3 * x
                            let (a, b, c) = (block[0], block[1], block[2])
                            if a | b | c == 0 { continue }
                            lit += (a != 0 ? 1 : 0) + (b != 0 ? 1 : 0) + (c != 0 ? 1 : 0)
                            latest = max(latest, a, b, c)
                        }
                        out[y * width + x] = levels[lit]
                        out[(height + y) * width + x] = latest
                    }
                }
            }
        }
        return pixels
    }
}
