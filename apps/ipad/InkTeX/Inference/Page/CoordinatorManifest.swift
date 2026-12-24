import Foundation

/// The parts of `coordinator_manifest.json` that the app needs.
struct CoordinatorManifest: Decodable, Sendable {
    struct Thresholds: Decodable, Sendable { let link, relation: Double }
    struct GraphFile: Decodable, Sendable { let file: String }

    struct Preprocessing: Decodable, Sendable {
        struct Links: Decodable, Sendable { let kSpace, kTime: Int; let centreWeight: Float }

        let nPoints, nInk: Int
        /// `[height, width]` of every image size the vision graph was trained on.
        let canvases: [[Int]]
        let pxPerUnit: Float
        let drawSubdivisions: Int
        let drawMarginUnits, canvasExtraUnits: Float
        let blurKernel: [Float]
        let blurGain: Float
        let visionPointIndices: [Int]
        let links: Links
        let pageScaleDotFraction, minSide, positionDivisor: Float
    }

    static let supportedFormat = "inktex-coordinator-onnx-v1"

    let format: String
    let classes: [String]
    let relations: [String]
    let thresholds: Thresholds
    let preprocessing: Preprocessing
    /// Precision, then graph name.
    let files: [String: [String: GraphFile]]

    init(contentsOf url: URL) throws {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        self = try decoder.decode(Self.self, from: Data(contentsOf: url))
        guard format == Self.supportedFormat else { throw PageCoordinatorError.unsupportedFormat(format) }
    }
}

enum PageCoordinatorError: LocalizedError, Equatable {
    case unsupportedFormat(String)
    case incompleteBundle(String)
    case tooManyStrokes(Int, limit: Int)

    var errorDescription: String? {
        switch self {
        case let .unsupportedFormat(format): return "This page model has an unknown format (\(format))."
        case let .incompleteBundle(missing): return "The page model is incomplete: \(missing) is missing."
        case let .tooManyStrokes(count, limit):
            return "This page has \(count) strokes. The page model handles up to \(limit)."
        }
    }
}
