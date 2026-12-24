import XCTest
@testable import InkTeX

/// Parity data written by `ml/export_ipad_fixtures.py`. Files are looked up in the test bundle, then in the folder
/// `INKTEX_FIXTURES`, then in `INKTEX_DEV_MODELS/transfer`.
enum Fixture {
    struct Tensor: Decodable {
        let dtype: String
        let shape: [Int]
        private let bytes: Data

        private enum CodingKeys: CodingKey { case dtype, shape, data }

        init(from decoder: Decoder) throws {
            let values = try decoder.container(keyedBy: CodingKeys.self)
            dtype = try values.decode(String.self, forKey: .dtype)
            shape = try values.decode([Int].self, forKey: .shape)
            let packed = try values.decode(Data.self, forKey: .data)
            bytes = packed.isEmpty ? packed : try (packed as NSData).decompressed(using: .zlib) as Data
        }

        func elements<Element>(_: Element.Type) -> [Element] {
            XCTAssertEqual(bytes.count, shape.reduce(MemoryLayout<Element>.stride, *))
            return [Element](unsafeUninitializedCapacity: bytes.count / MemoryLayout<Element>.stride) { buffer, count in
                count = bytes.copyBytes(to: buffer) / MemoryLayout<Element>.stride
            }
        }
    }

    struct Raster: Decodable {
        let image_width, bucket_width: Int
        let scale: Double
        let tensor: Tensor
    }

    struct Ink: Decodable {
        let valid_chunks, bucket: Int
        let coarsened: Bool
        let glyph_scale: Double
        let chunk_points, chunk_point_mask, chunk_meta, chunk_mask: Tensor
    }

    struct Case: Decodable {
        let id: String
        let strokes: [[[Double?]]]
        let raster: Raster?
        let ink: Ink?
        var rawStrokes: [RawStroke] { Fixture.rawStrokes(strokes) }
    }

    struct RasterCases: Decodable { let cases: [Case] }

    struct Expression: Decodable {
        struct Beam: Decodable { let ids: [[Int]] }
        struct Scores: Decodable {
            let sum_lp, mean_lp, min_lp: [Double]
            var scores: AppRerank.LanguageScores { .init(sum: sum_lp, mean: mean_lp, min: min_lp) }
        }
        struct LanguageModel: Decodable { let bodies: [[Int]]; let l2r, r2l: Scores }
        struct Rerank: Decodable { let scores: [Double]; let winner: Int }

        let id, final_latex: String
        let strokes: [[[Double?]]]
        let raster: Raster
        let ink: Ink
        let greedy_ids: [Int]
        let beam: Beam
        let l2r_token_logps, r2l_token_logps: [[Float]]
        let lm: LanguageModel
        let app_rerank: Rerank

        var rawStrokes: [RawStroke] { Fixture.rawStrokes(strokes) }
    }

    struct Recognizer: Decodable { let expressions: [Expression] }

    static func rawStrokes(_ strokes: [[[Double?]]]) -> [RawStroke] {
        strokes.map { stroke in
            RawStroke(points: stroke.map {
                RawStrokePoint(x: $0[0] ?? .nan, y: $0[1] ?? .nan, timeMs: $0.count > 2 ? $0[2] : nil)
            })
        }
    }

    static func load<Value: Decodable>(_: Value.Type, _ name: String) throws -> Value {
        let environment = ProcessInfo.processInfo.environment
        let folders = [
            environment["INKTEX_FIXTURES"].map { URL(fileURLWithPath: $0) },
            environment["INKTEX_DEV_MODELS"].map { URL(fileURLWithPath: $0).appendingPathComponent("transfer") },
        ].compactMap { $0 }
        let bundle = Bundle(for: RasterParityTests.self)
        let bundled = bundle.url(forResource: name, withExtension: "json")
            ?? bundle.url(forResource: name, withExtension: "json", subdirectory: "Fixtures")
        let candidates = [bundled].compactMap { $0 } + folders.map { $0.appendingPathComponent("\(name).json") }
        guard let url = candidates.first(where: { FileManager.default.fileExists(atPath: $0.path) }) else {
            throw XCTSkip("\(name).json is not available")
        }
        return try JSONDecoder().decode(Value.self, from: Data(contentsOf: url))
    }
}

enum DevModels {
    /// The v3 bundles below `INKTEX_DEV_MODELS`, best first.
    static func bundles() throws -> [LocatedModelBundle] {
        guard let root = ProcessInfo.processInfo.environment["INKTEX_DEV_MODELS"], !root.isEmpty else {
            throw XCTSkip("INKTEX_DEV_MODELS is not set")
        }
        let folders = try FileManager.default.contentsOfDirectory(at: URL(fileURLWithPath: root), includingPropertiesForKeys: nil)
        let bundles = folders.sorted { $0.path < $1.path }
            .compactMap { ModelBundleLocator.validateBundle(at: $0, sourceDescription: "test") }.filter(\.isV3)
        return try XCTUnwrap(bundles.isEmpty ? nil : bundles, "no v3 bundles in \(root)")
    }

    static func recognizer(_ bundle: LocatedModelBundle) throws -> RecognizerV3 {
        try RecognizerV3(bundle: XCTUnwrap(bundle.v3), tokenizer: LatexTokenizer(manifest: bundle.manifest))
    }

    static func demos(_ mode: InkDemo.Mode) throws -> [InkDemo] {
        let folder = try XCTUnwrap(Bundle.main.url(forResource: "Demos", withExtension: nil))
        let names = try JSONDecoder().decode([String].self, from: Data(contentsOf: folder.appendingPathComponent("index.json")))
        return try names.map {
            try JSONDecoder().decode(InkDemo.self, from: Data(contentsOf: folder.appendingPathComponent($0)))
        }.filter { $0.mode == mode }
    }
}

/// The parts of a v3 manifest that do not depend on real files.
enum TestManifest {
    static func json(files: [String: [String: [String: Any]]] = [:], preset: String = "v4_mini", tokens: [String]? = nil) -> [String: Any] {
        [
            "format": "inktex-onnx-v3",
            "source": ["checkpoint": ["file": "a.pt", "sha256": "aa"], "lm_checkpoint": ["file": "b.pt", "sha256": "bb"]],
            "model_config": [
                "preset": preset, "pad_id": 0, "bos_l2r_id": 1, "bos_r2l_id": 2, "eos_id": 3, "unk_id": 4, "max_tokens": 256,
                "point_dim": 20, "chunk_meta_dim": 10, "chunk_size": 8, "style_dim": 64, "stroke_layers": 8, "stroke_dim": 576,
                "d_model": 512, "decoder_layers": 4, "decoder_heads": 8,
            ] as [String: Any],
            "tokenizer": [
                "format": "inktex-tokenizer-v3",
                "tokens": tokens ?? ["<PAD>", "<BOS_L2R>", "<BOS_R2L>", "<EOS>", "<UNK>", "\\alpha", "x", "2", "\\{", "^"],
            ] as [String: Any],
            "vision": [
                "height": 192, "width_buckets": [256, 512, 768, 1024, 1536], "padding": 12, "width_multiple": 16, "target_glyph_px": 40.0,
            ] as [String: Any],
            "ink": [
                "resample_spacing": 0.05, "chunk_size": 8, "chunk_hop": 7, "buckets": [128, 256, 512, 768], "max_chunks": 768,
                "dedupe_eps": 0.001, "coord_clip": 32.0, "max_delta_ms": 2000.0, "use_timing": true,
            ] as [String: Any],
            "files": files,
        ]
    }

    static func manifest() throws -> ModelManifestV3 {
        try ModelManifestV3.decode(JSONSerialization.data(withJSONObject: json()))
    }

    /// Writes a bundle folder with one small file per graph.
    static func writeBundle(
        to folder: URL, precisions: [String] = ["fp16"], preset: String = "v4_mini", tokens: [String]? = nil
    ) throws {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var files: [String: [String: [String: Any]]] = [:]
        for precision in precisions {
            for graph in ["encoder", "decoder_step", "lm"] {
                let name = "\(graph)_\(precision).onnx", data = Data(name.utf8)
                try data.write(to: folder.appendingPathComponent(name))
                files[precision, default: [:]][graph] = ["file": name, "bytes": data.count, "sha256": "00"]
            }
        }
        try JSONSerialization.data(withJSONObject: json(files: files, preset: preset, tokens: tokens))
            .write(to: folder.appendingPathComponent("manifest.json"))
    }
}
