import XCTest
@testable import InkTeX

enum PageFixtures {
    static var modelsFolder: URL? {
        ProcessInfo.processInfo.environment["INKTEX_DEV_MODELS"].flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0) }
    }

    static func coordinatorFolder() throws -> URL {
        guard let root = modelsFolder else { throw XCTSkip("INKTEX_DEV_MODELS is not set") }
        let folders = try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
        guard let folder = folders.sorted(by: { $0.path < $1.path }).first(where: {
            FileManager.default.fileExists(atPath: $0.appendingPathComponent(CoordinatorBundle.manifestName).path)
        }) else { throw XCTSkip("No coordinator bundle in INKTEX_DEV_MODELS") }
        return folder
    }

    /// A parity fixture from the test bundle, or from `INKTEX_DEV_MODELS/transfer`.
    static func json(_ name: String) throws -> Any {
        let bundle = Bundle(for: PageSessionTests.self)
        let candidates = [
            bundle.url(forResource: name, withExtension: "json"),
            bundle.url(forResource: name, withExtension: "json", subdirectory: "Fixtures"),
            modelsFolder?.appendingPathComponent("transfer/\(name).json"),
        ]
        guard let url = candidates.compactMap({ $0 }).first(where: { FileManager.default.fileExists(atPath: $0.path) }) else {
            throw XCTSkip("\(name).json is missing")
        }
        return try JSONSerialization.jsonObject(with: Data(contentsOf: url))
    }

    static func demo(_ id: String) throws -> InkDemo {
        let url = try XCTUnwrap(Bundle.main.url(forResource: id, withExtension: "json", subdirectory: "Demos"))
        return try JSONDecoder().decode(InkDemo.self, from: Data(contentsOf: url))
    }

    /// The preprocessing block of the released manifest, for tests that run without a model.
    static let settings: CoordinatorManifest.Preprocessing = {
        let json = """
        {"n_points":24,"n_ink":64,"canvases":[[640,640],[768,544],[544,768],[928,448],[448,928]],"px_per_unit":10,
         "draw_subdivisions":8,"draw_margin_units":1,"canvas_extra_units":2,"blur_kernel":[0.25,0.5,0.25],"blur_gain":1.8,
         "vision_point_indices":[0,9,18,27,36,45,54,63],"links":{"k_space":12,"k_time":3,"centre_weight":0.05},
         "page_scale_dot_fraction":0.15,"min_side":0.05,"position_divisor":20}
        """
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try! decoder.decode(CoordinatorManifest.Preprocessing.self, from: Data(json.utf8))
    }()
}

/// A tensor in the fixture encoding: base64 of raw DEFLATE.
struct FixtureTensor {
    let shape: [Int]
    let values: [Double]

    init(_ json: Any?) throws {
        let object = try XCTUnwrap(json as? [String: Any])
        shape = try XCTUnwrap(object["shape"] as? [Int])
        let packed = try XCTUnwrap(Data(base64Encoded: XCTUnwrap(object["data"] as? String)))
        // Foundation refuses to decompress nothing.
        let bytes = shape.contains(0) ? Data() : try (packed as NSData).decompressed(using: .zlib) as Data
        switch object["dtype"] as? String {
        case "f32": values = bytes.withUnsafeBytes { $0.bindMemory(to: Float.self).map(Double.init) }
        case "f64": values = bytes.withUnsafeBytes { Array($0.bindMemory(to: Double.self)) }
        case "i64": values = bytes.withUnsafeBytes { $0.bindMemory(to: Int64.self).map(Double.init) }
        case "u8", "bool": values = bytes.map(Double.init)
        default: throw XCTSkip("Unknown fixture type")
        }
        XCTAssertEqual(values.count, shape.reduce(1, *))
    }
}

/// Largest absolute difference, or infinity if the counts differ.
func maxDifference(_ a: [Float], _ b: FixtureTensor) -> Double {
    guard a.count == b.values.count else { return .infinity }
    return zip(a, b.values).reduce(0) { max($0, abs(Double($1.0) - $1.1)) }
}

func stroke(_ points: [(Double, Double)]) -> RawStroke {
    RawStroke(points: points.map { RawStrokePoint(x: $0.0, y: $0.1, timeMs: nil) })
}

/// A square-ish stroke that fills a rectangle.
func boxStroke(_ x: Double, _ y: Double, _ width: Double = 40, _ height: Double = 30) -> RawStroke {
    stroke([(x, y), (x + width, y), (x + width, y + height), (x, y + height), (x, y)])
}

func reading(_ latex: String, _ phase: RecognitionPhase = .greedy, ms: Double = 10) -> EquationReading {
    var timings = RecognitionTimings()
    timings.totalMs = ms
    return EquationReading(latex: latex, confidence: 0.9, phase: phase, timings: timings, changedFromGreedy: false)
}
