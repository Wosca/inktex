import Foundation

/// `manifest.json` of an `inktex-onnx-v3` bundle, written by `ml/v3/export_onnx_v3.py`.
public struct ModelManifestV3: Decodable, Sendable {
    public static let format = "inktex-onnx-v3"
    public static let tokenizerFormat = "inktex-tokenizer-v3"

    public struct Source: Decodable, Sendable {
        public struct Checkpoint: Decodable, Sendable { public let sha256: String }
        public let checkpoint: Checkpoint
        public let lmCheckpoint: Checkpoint?
    }

    public struct Config: Decodable, Sendable {
        public let preset: String
        public let padId, bosL2RId, bosR2LId, eosId, unkId: Int
        public let maxTokens: Int
        public let pointDim, chunkMetaDim, chunkSize, styleDim: Int
        public let strokeLayers, strokeDim: Int
        public let dModel, decoderLayers, decoderHeads: Int
    }

    public struct Tokenizer: Decodable, Sendable {
        public let format: String
        public let tokens: [String]
    }

    public struct Vision: Decodable, Sendable {
        public let height: Int
        public let widthBuckets: [Int]
        public let padding: Int
        public let widthMultiple: Int
        public let targetGlyphPx: Double
    }

    public struct Ink: Decodable, Sendable {
        public let resampleSpacing: Double
        public let chunkSize, chunkHop: Int
        public let buckets: [Int]
        public let maxChunks: Int
        public let dedupeEps, coordClip, maxDeltaMs: Double
        public let useTiming: Bool
    }

    public enum Graph: String, Sendable, CaseIterable {
        case encoder, decoderStep = "decoder_step", lm
    }

    public let format: String
    public let source: Source
    public let modelConfig: Config
    public let tokenizer: Tokenizer
    public let vision: Vision
    public let ink: Ink
    /// Precision -> graph -> file.
    public let files: [String: [String: ModelManifest.FileMetadata]]

    static func decode(_ data: Data) throws -> ModelManifestV3 {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let manifest = try decoder.decode(ModelManifestV3.self, from: data)
        guard manifest.format == format, manifest.tokenizer.format == tokenizerFormat,
              !manifest.vision.widthBuckets.isEmpty, !manifest.ink.buckets.isEmpty else {
            throw CocoaError(.fileReadCorruptFile)
        }
        return manifest
    }

    var modelName: String {
        switch modelConfig.preset {
        case "v4_mini": return "InkTeX v4-Mini"
        case "inktex_v3_base_170m": return "InkTeX v4 Base"
        case "inktex_v3_125m": return "InkTeX v3 Tiny"
        default: return "InkTeX (\(modelConfig.preset))"
        }
    }
}

/// A v3 bundle on disk: the manifest and the precision that will be loaded.
public struct BundleV3: Sendable {
    public let manifest: ModelManifestV3
    public let precision: ModelPrecision
    private let directory: URL
    /// All files the manifest names that are present, for every precision.
    let installedFiles: [URL]

    /// `nil` unless the encoder and decoder of at least one precision are complete.
    init?(directory: URL, manifest: ModelManifestV3) {
        func isComplete(_ file: ModelManifest.FileMetadata) -> Bool {
            let path = directory.appendingPathComponent(file.file).path
            let size = try? FileManager.default.attributesOfItem(atPath: path)[.size] as? NSNumber
            return size?.intValue == file.bytes && !file.file.contains("/")
        }
        let usable = [ModelPrecision.fp16, .int8, .fp32].first { precision in
            [ModelManifestV3.Graph.encoder, .decoderStep].allSatisfy {
                manifest.files[precision.rawValue]?[$0.rawValue].map(isComplete) ?? false
            }
        }
        guard let usable else { return nil }
        self.directory = directory
        self.manifest = manifest
        precision = usable
        installedFiles = manifest.files.values.flatMap(\.values).filter(isComplete)
            .map { directory.appendingPathComponent($0.file) }
    }

    /// `nil` for a language model that is not part of the bundle.
    func url(_ graph: ModelManifestV3.Graph) -> URL? {
        guard let file = manifest.files[precision.rawValue]?[graph.rawValue] else { return nil }
        return installedFiles.first { $0.lastPathComponent == file.file }
    }

    /// The Core ML version of the encoder, a zip that newer bundles have besides the ONNX graphs.
    var coreMLEncoder: URL? {
        guard let file = manifest.files["coreml"]?[ModelManifestV3.Graph.encoder.rawValue] else { return nil }
        return installedFiles.first { $0.lastPathComponent == file.file }
    }

    func sizeMB(_ graph: ModelManifestV3.Graph) -> Double { url(graph).map(MemoryMonitor.fileSizeMB) ?? 0 }

    /// The parts that the shared UI reads, in the older manifest's terms.
    var legacyManifest: ModelManifest {
        let config = manifest.modelConfig, ink = manifest.ink, vision = manifest.vision
        return ModelManifest(
            format: manifest.format, modelName: manifest.modelName, preset: config.preset, stage: nil, epoch: nil,
            quantization: precision.rawValue, hasR2L: true, sharedR2LDecoder: true, supportsBatchedDecoder: true,
            supportsPrefixVerify: false, staticKvLen: nil, staticShapes: false, r2lDecoderLayers: nil,
            dModel: config.dModel, decoderLayers: config.decoderLayers, attentionHeads: config.decoderHeads,
            headDim: config.dModel / max(config.decoderHeads, 1), strokeLayers: config.strokeLayers,
            strokeDim: config.strokeDim, vocabSize: manifest.tokenizer.tokens.count, bosId: config.bosL2RId,
            bosL2RId: config.bosL2RId, bosR2LId: config.bosR2LId, eosId: config.eosId, padId: config.padId,
            unkId: config.unkId, maxPoints: ink.maxChunks * ink.chunkSize, maxTokens: config.maxTokens,
            inputDim: config.pointDim,
            vision: ModelManifest.VisionConfig(
                height: vision.height, minWidth: vision.widthBuckets.min() ?? 0, maxWidth: vision.widthBuckets.max() ?? 0,
                widthBuckets: vision.widthBuckets, padding: vision.padding, widthMultiple: vision.widthMultiple,
                channels: 2, targetGlyphPx: vision.targetGlyphPx, verticalStride: nil, horizontalStride: nil),
            preprocessing: ModelManifest.PreprocessingManifest(
                maxPoints: ink.maxChunks * ink.chunkSize, minPointsPerStroke: 1, resamplingEnabled: true,
                resampleSpacing: ink.resampleSpacing, minResampledPointsPerStroke: 1, useTiming: ink.useTiming,
                usePressure: false, maxDeltaMs: ink.maxDeltaMs, normalization: "glyph",
                maxPointsPerStroke: ink.maxChunks * ink.chunkSize, chunkSize: ink.chunkSize, chunkHop: ink.chunkHop,
                chunkBuckets: ink.buckets, maxChunks: ink.maxChunks, dedupeEps: ink.dedupeEps, coordClip: ink.coordClip,
                pointFeatureDim: config.pointDim, chunkMetaDim: config.chunkMetaDim),
            personalization: nil, tokens: manifest.tokenizer.tokens, metrics: nil, files: nil)
    }
}
