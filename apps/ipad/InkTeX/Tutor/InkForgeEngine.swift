import Foundation
@preconcurrency import OnnxRuntimeBindings

/// ONNX Runtime backend for the InkForge step graph. The self-attention cache lives in two app-owned buffers
/// ([layers, rows, heads, S, head_dim]); each step returns only that step's K/V, which is copied in at `offset`,
/// so no step ever copies the whole cache.
final class InkForgeORTBackend: InkForgeStepBackend {
    private let textSession: ORTSession
    private let stepSession: ORTSession
    private let layers: Int, heads: Int, headDim: Int, styleDim: Int

    private var rows = 0
    private var slots = 0
    private var crossK: ORTValue?, crossV: ORTValue?, anchors: ORTValue?, textEnd: ORTValue?
    private var spatial: ORTValue?, padMask: ORTValue?, styleZ: ORTValue?
    private var low: ORTValue?, high: ORTValue?, start: ORTValue?, liftPrev: ORTValue?, cursor: ORTValue?
    private var pastK = NSMutableData()
    private var pastV = NSMutableData()

    init(textSession: ORTSession, stepSession: ORTSession, manifest: InkForgeManifest) {
        self.textSession = textSession
        self.stepSession = stepSession
        layers = manifest.config.decLayers
        heads = manifest.config.nHeads
        headDim = manifest.config.headDim
        styleDim = manifest.config.styleDim
    }

    static func floatTensor(_ values: [Float], _ shape: [Int]) throws -> ORTValue {
        let data = values.withUnsafeBufferPointer { NSMutableData(bytes: $0.baseAddress, length: $0.count * MemoryLayout<Float>.stride) }
        return try ORTValue(tensorData: data, elementType: .float, shape: shape.map { NSNumber(value: $0) })
    }

    static func int64Tensor(_ values: [Int64], _ shape: [Int]) throws -> ORTValue {
        let data = values.withUnsafeBufferPointer { NSMutableData(bytes: $0.baseAddress, length: $0.count * MemoryLayout<Int64>.stride) }
        return try ORTValue(tensorData: data, elementType: .int64, shape: shape.map { NSNumber(value: $0) })
    }

    static func floats(_ value: ORTValue) throws -> [Float] {
        let data = try value.tensorData() as Data
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    func begin(tokenRows: [[Int64]], style: [Float], maxSteps: Int) throws {
        rows = tokenRows.count
        slots = maxSteps
        let L = tokenRows.first?.count ?? 0
        let out = try textSession.run(
            withInputs: ["token_ids": try Self.int64Tensor(tokenRows.flatMap { $0 }, [rows, L])],
            outputNames: ["cross_k", "cross_v", "anchors", "text_end", "spatial", "pad_mask"],
            runOptions: nil)
        crossK = out["cross_k"]; crossV = out["cross_v"]; anchors = out["anchors"]
        textEnd = out["text_end"]; spatial = out["spatial"]; padMask = out["pad_mask"]
        var z = [Float](repeating: 0, count: rows * styleDim)
        for r in 0..<rows { for d in 0..<min(styleDim, style.count) { z[r * styleDim + d] = style[d] } }
        styleZ = try Self.floatTensor(z, [rows, styleDim])
        low = try Self.floatTensor(.init(repeating: 0, count: rows * 2), [rows, 1, 2])
        high = try Self.floatTensor(.init(repeating: 0, count: rows * 2), [rows, 1, 2])
        start = try Self.floatTensor(.init(repeating: 0, count: rows * 2), [rows, 1, 2])
        liftPrev = try Self.floatTensor(.init(repeating: 0, count: rows), [rows, 1, 1])
        cursor = try Self.floatTensor(.init(repeating: 0, count: rows), [rows, 1])
        let bytes = layers * rows * heads * slots * headDim * MemoryLayout<Float>.stride
        pastK = NSMutableData(length: bytes) ?? NSMutableData()   // zero-filled
        pastV = NSMutableData(length: bytes) ?? NSMutableData()
    }

    func step(features: [[Float]], offset: Int, cfgScale: Float) throws -> [Float] {
        guard let crossK, let crossV, let anchors, let textEnd, let spatial, let padMask, let styleZ,
              let low, let high, let start, let liftPrev, let cursor else {
            throw NSError(domain: "InkTeX.Tutor", code: 30, userInfo: [NSLocalizedDescriptionKey: "InkForge batch not started"])
        }
        let feat = (features + features).flatMap { $0 }   // conditioned rows, then the unconditioned copy
        let cacheShape = [layers, rows, heads, slots, headDim].map { NSNumber(value: $0) }
        let inputs: [String: ORTValue] = [
            "feat": try Self.floatTensor(feat, [rows, 1, 7]),
            "offset": try Self.int64Tensor([Int64(offset)], [1]),
            "low": low, "high": high, "start": start, "lift_prev": liftPrev, "cursor": cursor,
            "past_k": try ORTValue(tensorData: pastK, elementType: .float, shape: cacheShape),
            "past_v": try ORTValue(tensorData: pastV, elementType: .float, shape: cacheShape),
            "cross_k": crossK, "cross_v": crossV, "anchors": anchors, "text_end": textEnd, "spatial": spatial,
            "pad_mask": padMask, "style_z": styleZ,
            "cfg_scale": try Self.floatTensor([cfgScale], [1]),
        ]
        let out = try stepSession.run(
            withInputs: inputs,
            outputNames: ["geom", "new_k", "new_v", "low_out", "high_out", "start_out", "lift_out", "cursor_out"],
            runOptions: nil)
        guard let geom = out["geom"], let nk = out["new_k"], let nv = out["new_v"] else {
            throw NSError(domain: "InkTeX.Tutor", code: 31, userInfo: [NSLocalizedDescriptionKey: "InkForge step returned no output"])
        }
        self.low = out["low_out"]; self.high = out["high_out"]; self.start = out["start_out"]
        self.liftPrev = out["lift_out"]; self.cursor = out["cursor_out"]
        try insert(nk, into: pastK, at: offset)
        try insert(nv, into: pastV, at: offset)
        return try Self.floats(geom)
    }

    /// Copy one step's [layers, rows, heads, 1, hd] into the cache at slot `offset`.
    private func insert(_ value: ORTValue, into cache: NSMutableData, at offset: Int) throws {
        let src = try value.tensorData()
        let floatSize = MemoryLayout<Float>.stride
        let span = headDim * floatSize
        guard offset < slots, src.length >= layers * rows * heads * span else { return }
        let dst = cache.mutableBytes
        let s = src.bytes
        for l in 0..<layers {
            for r in 0..<rows {
                for h in 0..<heads {
                    let i = (l * rows + r) * heads + h
                    memcpy(dst + (i * slots + offset) * span, s + i * span, span)
                }
            }
        }
    }

    func end() {
        crossK = nil; crossV = nil; anchors = nil; textEnd = nil; spatial = nil; padMask = nil; styleZ = nil
        low = nil; high = nil; start = nil; liftPrev = nil; cursor = nil
        pastK = NSMutableData()
        pastV = NSMutableData()
    }
}

/// Loads the InkForge bundle (handwriting + pen timing) and runs it off the main thread.
@MainActor
final class InkForgeEngine: ObservableObject {
    enum Status: Equatable {
        case missing
        /// Not loaded, because nobody asked for handwritten explanations.
        case installed
        case loading
        case ready(String)
        case failed(String)
    }

    @Published private(set) var status: Status = .missing
    private var isWanted = false
    @Published private(set) var bundleDirectory: URL?

    private let queue = DispatchQueue(label: "com.wosca.inktex.inkforge", qos: .userInitiated)
    private var runtime: Runtime?

    // Dispatch-based inference cannot see the awaiting Swift task's cancellation state.
    private final class Cancellation: @unchecked Sendable {
        private let lock = NSLock()
        private var cancelled = false

        var isCancelled: Bool { lock.withLock { cancelled } }
        func cancel() { lock.withLock { cancelled = true } }
    }

    final class Runtime: @unchecked Sendable {
        let manifest: InkForgeManifest
        let generator: InkForgeGenerator
        private let directory: URL
        private let env: ORTEnv
        // Accessed on the inference queue only when Human pace asks for learned timing.
        private lazy var timingSession = try? Self.session("timing", manifest: manifest, directory: directory, env: env)

        init(directory: URL) throws {
            let manifest = try InkForgeManifest.load(from: directory)
            let env = try ORTEnv(loggingLevel: .warning)
            let text = try Self.session("text", manifest: manifest, directory: directory, env: env)
            let step = try Self.session("step", manifest: manifest, directory: directory, env: env)
            let backend = InkForgeORTBackend(textSession: text, stepSession: step, manifest: manifest)
            self.generator = InkForgeGenerator(tokenizer: manifest.makeTokenizer(), sampling: manifest.makeSampling(),
                                               style: manifest.neatStyle, backend: backend,
                                               maxStepsCap: min(480, manifest.config.maxSteps))
            self.manifest = manifest
            self.directory = directory
            self.env = env
        }

        private static func session(_ key: String, manifest: InkForgeManifest, directory: URL, env: ORTEnv) throws -> ORTSession {
            guard let name = manifest.files[key]?.file else {
                throw NSError(domain: "InkTeX.Tutor", code: 21,
                              userInfo: [NSLocalizedDescriptionKey: "inkforge_manifest.json lists no '\(key)' graph"])
            }
            let opts = try ORTSessionOptions()
            try opts.setGraphOptimizationLevel(.all)
            try opts.setIntraOpNumThreads(4)
            return try ORTSession(env: env, modelPath: directory.appendingPathComponent(name).path, sessionOptions: opts)
        }

        /// Learned pen timing with a curvature-based fallback.
        func times(_ strokes: [TStroke], seed: UInt64, glyphHeight: Double) -> [[Double]] {
            func fallback() -> [[Double]] { InkTiming.heuristicTimes(strokes, glyphHeight: glyphHeight) }
            guard let timingSession, let prep = InkTiming.prepare(strokes, glyphHeight: glyphHeight) else { return fallback() }
            var mu: [Float] = [], ls: [Float] = []
            do {
                for w in prep.windows {
                    let out = try timingSession.run(
                        withInputs: ["feats": try InkForgeORTBackend.floatTensor(w.feats, [1, w.count, InkTiming.nFeatures]),
                                     "kinds": try InkForgeORTBackend.int64Tensor(w.kinds, [1, w.count])],
                        outputNames: ["mu", "log_sigma"], runOptions: nil)
                    guard let m = out["mu"], let l = out["log_sigma"] else { return fallback() }
                    mu += try InkForgeORTBackend.floats(m)
                    ls += try InkForgeORTBackend.floats(l)
                }
            } catch {
                return fallback()
            }
            var rng = TutorRNG(seed: seed)
            return InkTiming.times(prep, mu: mu, logSigma: ls, rng: &rng, speed: 1.0, noise: 0.6)
        }
    }

    static var importedModelsDirectory: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("models", isDirectory: true)
    }

    /// Finds a folder holding `inkforge_manifest.json`: Documents/models/*, Documents/*, then the app bundle.
    static func locateBundle() -> URL? {
        let fm = FileManager.default
        let docs = fm.urls(for: .documentDirectory, in: .userDomainMask)[0]
        var candidates: [URL] = []
        for dir in [importedModelsDirectory, docs] {
            if let items = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) { candidates += items }
        }
        candidates.append(docs)
        if let res = Bundle.main.resourceURL {
            if let items = try? fm.contentsOfDirectory(at: res, includingPropertiesForKeys: nil) { candidates += items }
            candidates.append(res)
        }
        return candidates.first { fm.fileExists(atPath: $0.appendingPathComponent(InkForgeManifest.fileName).path) }
    }

    var isInstalled: Bool { status != .missing }

    /// Loads the model if handwritten explanations are wanted, and otherwise frees it and only looks whether it is there.
    func prepare(isWanted: Bool = TutorPreferences.handwritten()) {
        self.isWanted = isWanted
        if isWanted { return load() }
        guard status != .loading else { return }
        runtime = nil
        bundleDirectory = Self.locateBundle()
        status = bundleDirectory == nil ? .missing : .installed
    }

    /// Returns at once unless the model is loading.
    func finishLoading() async {
        for await status in $status.values where status != .loading { return }
    }

    func load() {
        guard runtime == nil, status != .loading else { return }
        guard let dir = Self.locateBundle() else {
            status = .missing
            return
        }
        status = .loading
        bundleDirectory = dir
        let queue = self.queue
        Task { [weak self] in
            let result: Result<Runtime, Error> = await withCheckedContinuation { cont in
                queue.async { cont.resume(returning: Result { try Runtime(directory: dir) }) }
            }
            guard let self else { return }
            switch result {
            case .success(let rt):
                self.runtime = rt
                self.status = .ready(rt.manifest.modelName)
            case .failure(let error):
                self.status = .failed(error.localizedDescription)
            }
            // Switched off in the meantime.
            if !self.isWanted { self.prepare(isWanted: false) }
        }
    }

    /// Copies an InkForge bundle folder picked in Files into Documents/models and loads it.
    func importBundle(from folder: URL) throws {
        let accessed = folder.startAccessingSecurityScopedResource()
        defer { if accessed { folder.stopAccessingSecurityScopedResource() } }
        let manifest = try InkForgeManifest.load(from: folder)
        let fm = FileManager.default
        let dest = Self.importedModelsDirectory.appendingPathComponent(folder.lastPathComponent.isEmpty ? "inkforge-ipad-bundle" : folder.lastPathComponent, isDirectory: true)
        try fm.createDirectory(at: Self.importedModelsDirectory, withIntermediateDirectories: true)
        if fm.fileExists(atPath: dest.path) { try fm.removeItem(at: dest) }
        try fm.createDirectory(at: dest, withIntermediateDirectories: true)
        for name in [InkForgeManifest.fileName] + manifest.files.values.map(\.file) {
            try fm.copyItem(at: folder.appendingPathComponent(name), to: dest.appendingPathComponent(name))
        }
        runtime = nil
        status = .missing
        prepare()
    }

    var isReady: Bool { if case .ready = status { return true } else { return false } }

    func generate(_ pieces: [String], candidates: Int? = nil, seed: UInt64) async throws -> [GeneratedPiece] {
        guard let rt = runtime else { return [] }
        let k = candidates ?? max(1, rt.manifest.sampling.candidates)
        let cancellation = Cancellation()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { cont in
                queue.async {
                    cont.resume(with: Result {
                        try rt.generator.generate(pieces, candidates: k, seed: seed, isCancelled: { cancellation.isCancelled })
                    })
                }
            }
        } onCancel: {
            cancellation.cancel()
        }
    }

    /// Produce math on the inference queue and deliver each completed stroke in order to the canvas.
    func streamMath(_ latex: String, mode: TutorPlaybackMode, margin: FeedbackComposer.Margin, seed: UInt64,
                    receive: @MainActor (TutorInkStroke) -> Void) async throws {
        guard let rt = runtime else { return }
        let cancellation = Cancellation()
        let (strokes, continuation) = AsyncThrowingStream<TutorInkStroke, Error>.makeStream()
        try await withTaskCancellationHandler {
            queue.async {
                var timingSeed = seed
                do {
                    try rt.generator.stream(latex, seed: seed, isCancelled: { cancellation.isCancelled }) { stroke in
                        guard !cancellation.isCancelled else { return }
                        let ink = margin.mathInk(stroke, mode: mode) { points in
                            timingSeed &+= 1
                            return rt.times([points], seed: timingSeed, glyphHeight: margin.glyphHeight)[0]
                        }
                        if !cancellation.isCancelled { continuation.yield(ink) }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            for try await stroke in strokes {
                try Task.checkCancellation()
                receive(stroke)
            }
            try Task.checkCancellation()
        } onCancel: {
            cancellation.cancel()
            continuation.finish(throwing: CancellationError())
        }
    }

    func hasUnknownTokens(_ latex: String) -> Bool {
        runtime?.generator.tokenizer.hasUnknown(latex) ?? true
    }
}
