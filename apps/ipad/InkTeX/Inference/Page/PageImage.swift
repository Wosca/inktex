import Accelerate
import Foundation

/// The page drawn from its strokes, as the vision graph expects it. A port of `draw` and the sampling grid of
/// `BimodalCoordinator.look` in `ml/v4/coordinator/bimodal.py`.
struct PageImage: Sendable {
    let height: Int
    let width: Int
    let pixelsPerUnit: Float
    /// `[height, width]`, ink = 1.
    let pixels: [Float]
    /// `[S, points, 2]`: where each stroke reads the image, in -1...1.
    let samplePoints: [Float]

    init(features: PageFeatures, settings: CoordinatorManifest.Preprocessing) {
        let ink = features.ink, perStroke = settings.nInk
        var extent = SIMD2<Float>(repeating: 0)
        for i in 0..<ink.count / 2 { extent = pointwiseMax(extent, SIMD2(ink[i * 2], ink[i * 2 + 1])) }
        extent += settings.canvasExtraUnits

        // The canvas that shows the page largest; the first one wins a tie.
        var (height, width, scale) = (0, 0, -Float.infinity)
        for canvas in settings.canvases {
            let fit = min(Float(canvas[1]) / extent.x, Float(canvas[0]) / extent.y, settings.pxPerUnit)
            if fit > scale { (height, width, scale) = (canvas[0], canvas[1], fit) }
        }

        let margin = settings.drawMarginUnits
        let maxX = Float(width) - 1.001, maxY = Float(height) - 1.001
        let steps = (0..<settings.drawSubdivisions).map { Float($0) / Float(settings.drawSubdivisions) }
        var drawn = [Float](repeating: 0, count: height * width)
        ink.withUnsafeBufferPointer { ink in
            drawn.withUnsafeMutableBufferPointer { image in
                for s in 0..<features.strokeCount {
                    for p in 0..<perStroke - 1 {
                        let at = (s * perStroke + p) * 2
                        for t in steps {
                            let x = min(max((ink[at] * (1 - t) + ink[at + 2] * t + margin) * scale, 0), maxX)
                            let y = min(max((ink[at + 1] * (1 - t) + ink[at + 3] * t + margin) * scale, 0), maxY)
                            let column = Int(x), row = Int(y)
                            let right = x - Float(column), below = y - Float(row)
                            let pixel = row * width + column
                            image[pixel] += (1 - right) * (1 - below)
                            image[pixel + 1] += right * (1 - below)
                            image[pixel + width] += (1 - right) * below
                            image[pixel + width + 1] += right * below
                        }
                    }
                }
            }
        }

        self.height = height
        self.width = width
        pixelsPerUnit = scale
        pixels = Self.blur(drawn, height: height, width: width, kernel: settings.blurKernel, gain: settings.blurGain)
        samplePoints = (0..<features.strokeCount).flatMap { s in
            settings.visionPointIndices.flatMap { p -> [Float] in
                let at = (s * perStroke + p) * 2
                return [(ink[at] + margin) * scale / Float(width) * 2 - 1,
                        (ink[at + 1] + margin) * scale / Float(height) * 2 - 1]
            }
        }
    }

    private static func blur(_ image: [Float], height: Int, width: Int, kernel: [Float], gain: Float) -> [Float] {
        var input = image, output = image
        var low: Float = 0, high: Float = 1
        let count = vDSP_Length(image.count), size = UInt32(kernel.count)
        let kernel2D = kernel.flatMap { row in kernel.map { row * $0 * gain } }
        input.withUnsafeMutableBufferPointer { input in
            output.withUnsafeMutableBufferPointer { output in
                vDSP_vclip(input.baseAddress!, 1, &low, &high, input.baseAddress!, 1, count)
                var from = vImage_Buffer(data: input.baseAddress!, height: vImagePixelCount(height),
                                         width: vImagePixelCount(width), rowBytes: width * 4)
                var to = vImage_Buffer(data: output.baseAddress!, height: vImagePixelCount(height),
                                       width: vImagePixelCount(width), rowBytes: width * 4)
                vImageConvolve_PlanarF(&from, &to, nil, 0, 0, kernel2D, size, size, 0, vImage_Flags(kvImageBackgroundColorFill))
                vDSP_vclip(output.baseAddress!, 1, &low, &high, output.baseAddress!, 1, count)
            }
        }
        return output
    }
}
