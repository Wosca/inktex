import Accelerate
import Foundation
import os

/// Runs one `inktex-onnx-v3` bundle. Swift counterpart of `OnnxRecognizerV3` (`ml/v3/export_onnx_v3.py`) and of
/// `decode_beam_cached` / `score_sequences_cached` (`ml/v3/model_v3.py`).
///
/// Not thread-safe: it reuses its buffers, so all calls must come from one queue.
final class RecognizerV3 {
    /// Everything the decoder needs to know about one equation.
    struct Encoded {
        /// Cross-attention keys and values and `memory_mask`, keyed by decoder input name.
        let memory: [String: InkOrtValue]
        let strip: StripV3
        let strokeCount: Int
        let pointCount: Int
        let chunkBucket: Int

        var byteCount: Int { memory.values.reduce(strip.pixels.count) { $0 + $1.byteCount } }
    }

    struct Hypothesis: Equatable {
        /// Without start and end tokens.
        var body: [Int] = []
        /// One log-probability per decoded token, EOS included.
        var logProbs: [Float] = []
        var isFinished = false

        /// Geometric mean of the token probabilities.
        var confidence: Float {
            logProbs.isEmpty ? 0 : Float(exp(logProbs.reduce(0) { $0 + Double($1) } / Double(logProbs.count)))
        }
    }

    enum Direction { case l2r, r2l }

    let bundle: BundleV3
    let tokenizer: LatexTokenizer
    private var components: [MemoryComponent] = []
    var memoryComponents: [MemoryComponent] {
        // Its sizes come and go.
        guard let coreMLEncoder, !coreMLEncoder.loaded.isEmpty else { return components }
        return components + [MemoryComponent(
            id: "encoder_coreml", name: "Encoder on the GPU", ramMB: coreMLEncoder.megabytes,
            diskMB: bundle.coreMLEncoder.map(MemoryMonitor.fileSizeMB) ?? 0, coreMLEnabled: true, colorRGB: (0.13, 0.45, 0.65))]
    }

    /// What ran the last encoder pass. The decoder always runs on the CPU.
    private(set) var provider = ComputeProvider.cpu

    private let config: ModelManifestV3.Config
    private let preprocessing: ModelManifest.PreprocessingManifest
    private let rasterizer: StripRasterizerV3
    private let encoder: InkOrtSession
    /// Faster, but it takes more memory, needs time to get ready and does not cover every size.
    let coreMLEncoder: CoreMLGraph?
    private let decoder: InkOrtSession
    private var languageModel: InkOrtSession?
    private var didLogLanguageFailure = false
    private static let logger = Logger(subsystem: "com.wosca.inktex", category: "recognizer")
    private let rule: AppRerank.Rule?

    /// What the decoder takes from the encoder.
    private let encoderOutputs: [String: InkOrtElementType]
    private let vocabulary: Int
    /// Tokens the beam search never writes.
    private let banned: Set<Int>
    private let cache: DecoderCache
    private let encoderSlots = [
        "images": TensorSlot(.float), "image_widths": TensorSlot(.int64), "chunk_points": TensorSlot(.float),
        "chunk_point_mask": TensorSlot(.bool), "chunk_meta": TensorSlot(.float), "chunk_mask": TensorSlot(.bool),
        "writer_style": TensorSlot(.float),
    ]
    /// What one buffer may keep between equations. The widest strip takes 2.3 MB.
    private static let slotBytes = 4 << 20
    private let tokenSlot = TensorSlot(.int64), positionSlot = TensorSlot(.int64), logitSlot = TensorSlot(.float)

    // MARK: Loading

    /// Loads the encoder and the decoder. The language model follows on first use.
    init(bundle: BundleV3, tokenizer: LatexTokenizer) throws {
        guard let encoderURL = bundle.url(.encoder), let decoderURL = bundle.url(.decoderStep) else {
            throw CocoaError(.fileNoSuchFile)
        }
        self.bundle = bundle
        self.tokenizer = tokenizer
        config = bundle.manifest.modelConfig
        preprocessing = bundle.legacyManifest.preprocessing
        rasterizer = StripRasterizerV3(config: bundle.manifest.vision)
        rule = AppRerank.rule(
            checkpoint: bundle.manifest.source.checkpoint.sha256, lm: bundle.manifest.source.lmCheckpoint?.sha256)
        banned = [config.padId, config.bosL2RId, config.bosR2LId, config.unkId]

        // Loading leaves freed memory behind, which would be counted as the model's.
        let start = MemoryMonitor.trim()
        encoder = try InkOrtModelCache.shared.session(modelPath: encoderURL.path, options: Self.sessionOptions(.encoder))
        coreMLEncoder = Self.coreMLEncoder(of: bundle)
        let afterEncoder = MemoryMonitor.trim()
        decoder = try InkOrtModelCache.shared.session(modelPath: decoderURL.path, options: Self.sessionOptions(.decoderStep))
        let afterDecoder = MemoryMonitor.trim()
        cache = try DecoderCache(decoder: decoder)

        encoderOutputs = Dictionary(uniqueKeysWithValues: decoder.inputs
            .filter { !["token_ids", "position"].contains($0.name) && !$0.name.hasPrefix("past_") }
            .map { ($0.name, $0.elementType) })
        guard case let .fixed(vocabulary)? = decoder.outputs.first(where: { $0.name == "logits" })?.shape.last,
              vocabulary == bundle.manifest.tokenizer.tokens.count else {
            throw InkOrtError.invalidArgument("The decoder does not match the tokenizer")
        }
        self.vocabulary = vocabulary
        components = [
            component(.encoder, "Encoder (image and ink)", ramMB: afterEncoder - start, color: (0.22, 0.74, 0.97)),
            component(.decoderStep, "Decoder (both directions)", ramMB: afterDecoder - afterEncoder, color: (0.75, 0.52, 0.99)),
        ]
    }

    /// `nil` if the bundle has none or this system cannot run it.
    private static func coreMLEncoder(of bundle: BundleV3) -> CoreMLGraph? {
        guard let url = bundle.coreMLEncoder else { return nil }
        do {
            // Not the Neural Engine, whose compiler rejects this graph.
            return try CoreMLGraph(archive: url, fastUnits: .cpuAndGPU, usesCPU: false)
        } catch {
            logger.error("No Core ML encoder: \(error.localizedDescription, privacy: .public)")
            return nil
        }
    }

    /// Loads that still run in the background would hold on to the memory.
    deinit { coreMLEncoder?.releaseMemory() }

    /// The only place for these settings. They are chosen by design, not yet tuned on an iPad.
    static func sessionOptions(_ graph: ModelManifestV3.Graph) -> InkOrtSessionOptions {
        var options = InkOrtSessionOptions()
        options.allowSpinning = false
        options.intraOpThreads = graph == .encoder ? 4 : 2
        // An arena keeps the memory of the largest run for good. That costs the encoder hundreds of MB and the
        // language model 60. The decoder needs little and runs for every token, so there it saves time.
        options.useCpuArena = graph == .decoderStep
        options.useSharedArena = graph == .decoderStep
        options.useMemoryPattern = false
        return options
    }

    /// First runs are slow because ONNX Runtime sets up its threads and kernels. Read a dot to get that done.
    func warmUp() throws {
        let options = try InkOrtRunOptions()
        var timings = RecognitionTimings()
        let dot = RawStroke(points: [RawStrokePoint(x: 0, y: 0, timeMs: nil)])
        let encoded = try encode([dot], modality: .bimodal, options: options, timings: &timings)
        _ = try greedy(encoded, options: options, timings: &timings, maxTokens: 3)
    }

    /// Shrinks the buffers after an unusually long equation. Cheap enough to call after every reading.
    func trim() {
        cache.trim(toBytes: Self.slotBytes)
        for slot in Array(encoderSlots.values) + [tokenSlot, positionSlot, logitSlot] { slot.trim(toBytes: Self.slotBytes) }
    }

    /// Frees everything that can be rebuilt, the language model last.
    func releaseMemory() {
        rasterizer.releaseMemory()
        cache.release()
        coreMLEncoder?.releaseMemory()
        encoderSlots.values.forEach { $0.release() }
        [tokenSlot, positionSlot, logitSlot].forEach { $0.release() }
        languageModel = nil
        components.removeAll { $0.id == ModelManifestV3.Graph.lm.rawValue }
    }

    private func component(
        _ graph: ModelManifestV3.Graph, _ name: String, ramMB: Double, color: (Double, Double, Double)
    ) -> MemoryComponent {
        MemoryComponent(
            id: graph.rawValue, name: name, ramMB: max(0, ramMB), diskMB: bundle.sizeMB(graph), coreMLEnabled: false,
            colorRGB: color)
    }

    // MARK: Encoder

    /// - Parameter onGPU: Use the Core ML encoder if there is one. It saves about 0.1 s, which counts while someone
    ///   writes. A page has equations of many sizes, so it would cost 150 MB there, and time to load each size.
    func encode(
        _ strokes: [RawStroke], modality: ModalityMode, onGPU: Bool = false, options: InkOrtRunOptions, timings: inout RecognitionTimings
    ) throws -> Encoded {
        let start = CFAbsoluteTimeGetCurrent()
        // A modality that is switched off gets the exporter's stand-in: an empty image of width 0, or fully masked ink.
        let strip = rasterizer.render(modality == .stroke ? [] : strokes)
        let ink = InkPreprocessorV2.chunkInk(strokes: modality == .vision ? [] : strokes, config: preprocessing)
        let inputs = try encoderInputs(strip: strip, imageWidth: modality == .stroke ? 0 : strip.imageWidth, ink: ink)
        let ready = CFAbsoluteTimeGetCurrent()
        timings.preprocessMs += (ready - start) * 1000

        let memory = try runEncoder(inputs, size: "w\(strip.width)_c\(ink.bucket)", onGPU: onGPU, options: options)
        timings.encodeMs += (CFAbsoluteTimeGetCurrent() - ready) * 1000
        return Encoded(
            memory: memory, strip: strip,
            strokeCount: strokes.count, pointCount: strokes.reduce(0) { $0 + $1.points.count }, chunkBucket: ink.bucket)
    }

    private func runEncoder(
        _ inputs: [String: InkOrtValue], size: String, onGPU: Bool, options: InkOrtRunOptions
    ) throws -> [String: InkOrtValue] {
        let names = Array(encoderOutputs.keys)
        if !onGPU { coreMLEncoder?.releaseMemory() }
        // Unlike ONNX Runtime, Core ML does not look at the options, neither before a run nor during it.
        if options.isTerminated { throw InkOrtError.cancelled }
        if onGPU, let outputs = coreMLEncoder?.run(size, inputs, outputs: names) {
            provider = .mixed
            if options.isTerminated { throw InkOrtError.cancelled }
            return try Dictionary(uniqueKeysWithValues: outputs.map { name, value in
                (name, try value.converted(to: encoderOutputs[name] ?? value.elementType))
            })
        }
        provider = .cpu
        let values = try encoder.run(inputs: inputs, outputs: names, runOptions: options)
        return Dictionary(uniqueKeysWithValues: zip(names, values))
    }

    private func encoderInputs(strip: StripV3, imageWidth: Int, ink: InkPreprocessorV2.ChunkedOutput) throws -> [String: InkOrtValue] {
        func slot(_ name: String) throws -> TensorSlot {
            guard let slot = encoderSlots[name] else { throw InkOrtError.unknownInput(name) }
            return slot
        }
        let images = try slot("images").tensor([1, 2, strip.height, strip.width])
        try Self.scaleToUnit(strip.pixels, into: images)
        let style = try slot("writer_style").tensor([1, config.styleDim])
        style.withUnsafeMutableBytes { _ = $0.initializeMemory(as: UInt8.self, repeating: 0) }
        let chunks = ink.bucket, size = ink.chunkSize
        return [
            "images": images,
            "image_widths": try slot("image_widths").tensor([1], copying: [Int64(imageWidth)]),
            "chunk_points": try slot("chunk_points").tensor([1, chunks, size, config.pointDim], copying: ink.chunkPoints),
            "chunk_point_mask": try slot("chunk_point_mask").tensor([1, chunks, size], copying: ink.chunkPointMask),
            "chunk_meta": try slot("chunk_meta").tensor([1, chunks, config.chunkMetaDim], copying: ink.chunkMeta),
            "chunk_mask": try slot("chunk_mask").tensor([1, chunks], copying: ink.chunkMask),
            "writer_style": style,
        ]
    }

    private static let unitLevels = (0...255).map { Float($0) / 255 }

    private static func scaleToUnit(_ pixels: [UInt8], into value: InkOrtValue) throws {
        precondition(value.elementType == .float && value.elementCount == pixels.count)
        let count = vImagePixelCount(pixels.count)
        let error = pixels.withUnsafeBufferPointer { source in
            value.withUnsafeMutableBytes { target in
                var input = vImage_Buffer(
                    data: UnsafeMutableRawPointer(mutating: source.baseAddress), height: 1, width: count, rowBytes: pixels.count)
                var output = vImage_Buffer(data: target.baseAddress, height: 1, width: count, rowBytes: target.count)
                return vImageLookupTable_Planar8toPlanarF(&input, &output, unitLevels, 0)
            }
        }
        guard error == kvImageNoError else { throw InkOrtError.runtime(code: .fail, message: "vImage error \(error)") }
    }

    // MARK: Decoder

    /// Feeds one block of tokens per row. The returned `[rows, tokens, vocabulary]` logits are valid until the next run.
    private func step(
        _ tokens: [Int64], rows: Int, position: Int, encoded: Encoded, keepCache: Bool = true,
        options: InkOrtRunOptions, timings: inout RecognitionTimings
    ) throws -> InkOrtValue {
        let count = tokens.count / rows
        let logits = try logitSlot.tensor([rows, count, vocabulary])
        var inputs = encoded.memory.merging(cache.past) { $1 }
        inputs["token_ids"] = try tokenSlot.tensor([rows, count], copying: tokens)
        inputs["position"] = try positionSlot.tensor([1], copying: [Int64(position)])
        var outputs = keepCache ? try cache.outputs(adding: count) : [:]
        outputs["logits"] = logits
        try decoder.run(inputs: inputs, into: outputs, runOptions: options)
        timings.decodeSteps += keepCache ? 1 : 0
        return logits
    }

    /// Most likely token at every position. `maxTokens` counts the start token.
    func greedy(
        _ encoded: Encoded, options: InkOrtRunOptions, timings: inout RecognitionTimings, maxTokens: Int? = nil
    ) throws -> Hypothesis {
        let start = CFAbsoluteTimeGetCurrent()
        defer { timings.decodeMs += (CFAbsoluteTimeGetCurrent() - start) * 1000 }
        var result = Hypothesis()
        var current = config.bosL2RId
        try cache.reset(rows: 1)
        for position in 0..<(maxTokens ?? config.maxTokens) - 1 {
            let logits = try step(
                [Int64(current)], rows: 1, position: position, encoded: encoded, options: options, timings: &timings)
            let logProbs = logSoftmax(logits, row: 0)
            current = Int(vDSP.indexOfMaximum(logProbs).0)
            result.logProbs.append(logProbs[current])
            if current == config.eosId {
                result.isFinished = true
                break
            }
            result.body.append(current)
            try cache.advance(parents: [0])
        }
        return result
    }

    /// Beam search, best candidate first by length-normalised log-probability.
    func beam(_ encoded: Encoded, options: InkOrtRunOptions, timings: inout RecognitionTimings) throws -> [Hypothesis] {
        let start = CFAbsoluteTimeGetCurrent()
        defer { timings.decodeMs += (CFAbsoluteTimeGetCurrent() - start) * 1000 }
        struct Beam {
            var hypothesis = Hypothesis()
            var score: Float = 0
            var rank: Float { score / pow(Float(max(hypothesis.logProbs.count, 1)), Float(AppRerank.lengthPenalty)) }
        }
        var beams = [Beam()]
        try cache.reset(rows: 1)
        for position in 0..<config.maxTokens - 1 {
            // Finished beams stay in the race but need no more decoder work.
            let live = beams.indices.filter { !beams[$0].hypothesis.isFinished }
            if live.isEmpty { break }
            let tokens = live.map { Int64(beams[$0].hypothesis.body.last ?? config.bosL2RId) }
            let logits = try step(
                tokens, rows: live.count, position: position, encoded: encoded, options: options, timings: &timings)

            var candidates: [(beam: Beam, row: Int?)] = []
            for (index, beam) in beams.enumerated() {
                guard let row = live.firstIndex(of: index) else {
                    candidates.append((beam, nil))
                    continue
                }
                let logProbs = logSoftmax(logits, row: row)
                for token in best(logProbs, count: AppRerank.beamSize) {
                    var next = beam
                    next.score += logProbs[token]
                    next.hypothesis.logProbs.append(logProbs[token])
                    if token == config.eosId { next.hypothesis.isFinished = true } else { next.hypothesis.body.append(token) }
                    candidates.append((next, row))
                }
            }
            let chosen = Self.descending(candidates, by: \.beam.rank).prefix(AppRerank.beamSize)
            beams = chosen.map(\.beam)
            let parents = chosen.filter { !$0.beam.hypothesis.isFinished }.compactMap(\.row)
            if !parents.isEmpty { try cache.advance(parents: parents) }
        }
        return Self.descending(beams, by: \.rank).map(\.hypothesis)
    }

    /// Log-probability of every token of each body and of the end token, in left-to-right order for both directions.
    func score(
        _ bodies: [[Int]], _ direction: Direction, encoded: Encoded, options: InkOrtRunOptions
    ) throws -> [[Float]] {
        guard let longest = bodies.map(\.count).max() else { return [] }
        let columns = longest + 1
        let start = direction == .l2r ? config.bosL2RId : config.bosR2LId
        let ordered = bodies.map { direction == .l2r ? $0 : $0.reversed() }
        var tokens = [Int64](repeating: Int64(config.padId), count: bodies.count * columns)
        for (row, body) in ordered.enumerated() {
            for (column, token) in ([start] + body).enumerated() { tokens[row * columns + column] = Int64(token) }
        }
        try cache.reset(rows: bodies.count)
        var unused = RecognitionTimings()
        let logits = try step(
            tokens, rows: bodies.count, position: 0, encoded: encoded, keepCache: false, options: options, timings: &unused)
        return ordered.enumerated().map { row, body in
            let scores = (body + [config.eosId]).enumerated().map { column, token in
                logSoftmax(logits, row: row * columns + column)[token]
            }
            return direction == .l2r ? scores : scores.dropLast().reversed() + scores.suffix(1)
        }
    }

    /// Log-probabilities at position `row`, counted over all rows and tokens of `logits`.
    private func logSoftmax(_ logits: InkOrtValue, row: Int) -> [Float] {
        logits.withUnsafeBytes { bytes in
            let row = UnsafeBufferPointer(rebasing: bytes.bindMemory(to: Float.self)[row * vocabulary..<(row + 1) * vocabulary])
            let peak = vDSP.maximum(row)
            let shifted = vDSP.add(-peak, row)
            return vDSP.add(-log(vDSP.sum(vForce.exp(shifted))), shifted)
        }
    }

    /// The most likely allowed tokens, best first. The lower id wins ties.
    private func best(_ logProbs: [Float], count: Int) -> [Int] {
        var top: [Int] = []
        for token in logProbs.indices where !banned.contains(token) {
            if top.count == count, logProbs[token] <= logProbs[top[count - 1]] { continue }
            let place = top.firstIndex { logProbs[token] > logProbs[$0] } ?? top.count
            top.insert(token, at: place)
            if top.count > count { top.removeLast() }
        }
        return top
    }

    /// Stable, so earlier elements win ties.
    private static func descending<Element>(_ elements: [Element], by key: (Element) -> Float) -> [Element] {
        let keyed = elements.enumerated().map { (offset: $0.offset, key: key($0.element), element: $0.element) }
        return keyed.sorted { $0.key != $1.key ? $0.key > $1.key : $0.offset < $1.offset }.map(\.element)
    }

    // MARK: Choosing between candidates

    struct Refinement {
        /// In beam order.
        let candidates: [Hypothesis]
        let l2r, r2l: [[Float]]
        let decision: AppRerank.Decision
    }

    /// Beam search, right-to-left rescoring, then the language model if this bundle has constants for it.
    func refine(_ encoded: Encoded, options: InkOrtRunOptions, timings: inout RecognitionTimings) throws -> Refinement {
        let candidates = try beam(encoded, options: options, timings: &timings)
        let bodies = candidates.map(\.body)
        var start = CFAbsoluteTimeGetCurrent()
        // The search already scored finished candidates; one cut off at the token limit still lacks its end token.
        let l2r = candidates.allSatisfy(\.isFinished)
            ? candidates.map(\.logProbs) : try score(bodies, .l2r, encoded: encoded, options: options)
        let r2l = try score(bodies, .r2l, encoded: encoded, options: options)
        timings.r2lMs += (CFAbsoluteTimeGetCurrent() - start) * 1000

        start = CFAbsoluteTimeGetCurrent()
        var language: (l2r: AppRerank.LanguageScores, r2l: AppRerank.LanguageScores)?
        if rule != nil {
            do {
                language = try languageScores(bodies, options: options)
            } catch {
                if options.isTerminated { throw error }
                // The beam and R2L scores are enough for a decision.
                if !didLogLanguageFailure { Self.logger.error("Reading without the language model: \(error.localizedDescription)") }
                didLogLanguageFailure = true
            }
        }
        timings.lmMs += (CFAbsoluteTimeGetCurrent() - start) * 1000
        let decision = AppRerank.decide(l2r: l2r, r2l: r2l, lmL2R: language?.l2r, lmR2L: language?.r2l, rule: rule)
        return Refinement(candidates: candidates, l2r: l2r, r2l: r2l, decision: decision)
    }

    /// `nil` if the bundle has no language model file.
    func languageScores(
        _ bodies: [[Int]], options: InkOrtRunOptions
    ) throws -> (l2r: AppRerank.LanguageScores, r2l: AppRerank.LanguageScores)? {
        guard let model = try loadLanguageModel() else { return nil }
        let clipped = bodies.map { Array($0.prefix(config.maxTokens - 2)) }
        let sequences = clipped.map { [config.bosL2RId] + $0 + [config.eosId] }
            + clipped.map { [config.bosR2LId] + $0.reversed() + [config.eosId] }
        let columns = sequences.map(\.count).max() ?? 0
        let ids = sequences.flatMap { $0 + Array(repeating: config.padId, count: columns - $0.count) }.map(Int64.init)
        let outputs = try model.run(
            inputs: ["seq_ids": tokenSlot.tensor([sequences.count, columns], copying: ids)],
            outputs: ["sum_lp", "mean_lp", "min_lp"], runOptions: options
        ).map { try $0.floats().map(Double.init) }
        func scores(_ rows: Range<Int>) -> AppRerank.LanguageScores {
            AppRerank.LanguageScores(sum: Array(outputs[0][rows]), mean: Array(outputs[1][rows]), min: Array(outputs[2][rows]))
        }
        return (scores(0..<bodies.count), scores(bodies.count..<2 * bodies.count))
    }

    private func loadLanguageModel() throws -> InkOrtSession? {
        if let languageModel { return languageModel }
        guard let url = bundle.url(.lm) else { return nil }
        let before = MemoryMonitor.trim()
        let session = try InkOrtModelCache.shared.session(modelPath: url.path, options: Self.sessionOptions(.lm))
        languageModel = session
        components.append(component(
            .lm, "Language model", ramMB: MemoryMonitor.trim() - before, color: (0.98, 0.75, 0.14)))
        return session
    }
}
