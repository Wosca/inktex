import os
import UIKit

/// Reads equations with a v3 model: the queue in front of `RecognizerV3` and the cache behind it.
final class EquationReaderV3: EquationRecognizing, @unchecked Sendable {
    /// What the UI may ask for while the model is busy.
    struct Facts: Sendable {
        var info: RecognizerInfo
        var baselineMB: Double
        var components: [MemoryComponent]
    }

    private struct CacheKey: Equatable {
        let strokes: UInt64
        let modality: ModalityMode
    }

    private struct CacheEntry {
        let key: CacheKey
        let encoded: RecognizerV3.Encoded
        var greedy: RecognizerV3.Hypothesis?
    }

    /// Enough for the equations of a page that wait for their second reading.
    private static let cacheEntries = 8
    private static let cacheBytes = 64 << 20

    private let queue: DispatchQueue
    private let readings: ReadingQueue
    private let lockedFacts: OSAllocatedUnfairLock<Facts>
    private var memoryWarnings: NSObjectProtocol?
    /// Thread-safe, unlike `model`, which owns it.
    private weak var gpuEncoder: CoreMLGraph?
    // Only touched on `queue`.
    private var model: RecognizerV3?
    /// Most recently used last.
    private var cache: [CacheEntry] = []

    var facts: Facts { lockedFacts.withLock { $0 } }

    /// What the GPU does for the encoder. `nil` if this model has no Core ML version.
    var accelerator: AcceleratorInfo? { gpuEncoder?.accelerator }

    /// Loads and warms up the model. Call on `queue`, which must be serial.
    init(bundle: LocatedModelBundle, v3: BundleV3, queue: DispatchQueue) throws {
        let baseline = MemoryMonitor.physicalFootprintMB()
        try Self.checkHeadroom(for: v3)
        let model = try RecognizerV3(bundle: v3, tokenizer: LatexTokenizer(manifest: bundle.manifest))
        try model.warmUp()
        self.queue = queue
        self.model = model
        gpuEncoder = model.coreMLEncoder
        readings = ReadingQueue(queue: queue)
        lockedFacts = OSAllocatedUnfairLock(initialState: Facts(
            info: RecognizerInfo(name: v3.manifest.modelName, precision: v3.precision, provider: model.provider),
            baselineMB: baseline, components: model.memoryComponents))
        memoryWarnings = NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification, object: nil, queue: nil
        ) { [weak self] _ in self?.releaseMemory() }
    }

    deinit { memoryWarnings.map(NotificationCenter.default.removeObserver) }

    private static func checkHeadroom(for bundle: BundleV3) throws {
        let available = MemoryMonitor.availableHeadroomMB()
        let needed = estimatedMB(for: bundle)
        // The simulator reports 0, meaning no limit.
        guard available > 0, available < needed else { return }
        throw NSError(domain: "InkTeX.Engine", code: 101, userInfo: [
            NSLocalizedDescriptionKey: String(
                format: "%@ needs about %.0f MB of memory, but only %.0f MB are free. Close other apps or choose a smaller model.",
                bundle.manifest.modelName, needed, available)
        ])
    }

    /// RAM for loading the model and reading a wide equation.
    static func estimatedMB(for bundle: BundleV3) -> Double {
        let files = ModelManifestV3.Graph.allCases.reduce(0) { $0 + bundle.sizeMB($1) }
        // Preparing the encoder takes most of this. Afterwards its weights stay on disk.
        guard let encoder = bundle.url(.encoder), InkOrtModelCache.shared.isPrepared(encoder) else { return 1.5 * files + 200 }
        return 0.5 * files + 150
    }

    // MARK: Lifecycle

    /// Cancels all readings and frees the model, even if someone still holds this object.
    func close() {
        readings.close()
        queue.async {
            self.cache = []
            self.model = nil
        }
    }

    /// Frees the Core ML encoder, which pages do not use.
    func releaseGPU() { queue.async { self.model?.coreMLEncoder?.releaseMemory() } }

    func clearCache() { queue.async { self.cache = [] } }

    func releaseMemory() {
        queue.async {
            self.cache = []
            self.model?.releaseMemory()
            self.updateFacts()
        }
    }

    private func updateFacts() {
        guard let model else { return }
        let components = model.memoryComponents, provider = model.provider
        lockedFacts.withLock {
            $0.components = components
            $0.info.provider = provider
        }
    }

    // MARK: Reading

    func readGreedy(_ strokes: [RawStroke]) async throws -> EquationReading {
        try await read(strokes, mode: .greedy, urgency: pageUrgency(.reading)).reading
    }

    func readRefined(_ strokes: [RawStroke]) async throws -> EquationReading {
        // The page keeps the final reading, so nobody asks for this encoder output again.
        try await read(strokes, mode: .beamR2L, urgency: pageUrgency(.refinement), isLast: true).reading
    }

    /// For the single-equation screen; goes ahead of page readings.
    func recognize(_ strokes: [RawStroke], modality: ModalityMode, mode: DecodingMode) async throws -> RecognitionResult {
        try await read(strokes, modality: modality, mode: mode, urgency: .live)
    }

    private func pageUrgency(_ normal: ReadingQueue.Urgency) -> ReadingQueue.Urgency {
        Task.currentPriority < .medium ? .background : normal
    }

    private func read(
        _ strokes: [RawStroke], modality: ModalityMode = .bimodal, mode: DecodingMode, urgency: ReadingQueue.Urgency,
        isLast: Bool = false
    ) async throws -> RecognitionResult {
        try await readings.run(urgency) { options in
            guard let model = self.model else { throw CancellationError() }
            defer {
                model.trim()
                self.updateFacts()
            }
            let result = try self.read(
                strokes, modality: modality, mode: mode, onGPU: urgency == .live, model: model, options: options)
            if isLast { self.cache.removeAll { $0.key == CacheKey(strokes: Self.fingerprint(strokes), modality: modality) } }
            return result
        }
    }

    private func read(
        _ strokes: [RawStroke], modality: ModalityMode, mode: DecodingMode, onGPU: Bool, model: RecognizerV3,
        options: InkOrtRunOptions
    ) throws -> RecognitionResult {
        let start = CFAbsoluteTimeGetCurrent()
        var timings = RecognitionTimings()
        let key = CacheKey(strokes: Self.fingerprint(strokes), modality: modality)
        let cached = cache.firstIndex { $0.key == key }.map { cache.remove(at: $0) }
        var entry = try cached ?? CacheEntry(
            key: key, encoded: model.encode(
                strokes, modality: modality, onGPU: onGPU, options: options, timings: &timings))
        store(entry)

        // The refined reading reports whether it changed the greedy one, so it needs both.
        let greedy = try entry.greedy ?? model.greedy(entry.encoded, options: options, timings: &timings)
        entry.greedy = greedy
        store(entry)

        var winner = greedy
        var beams: [BeamCandidate] = []
        var changedByRescoring = false
        if mode == .beam {
            let candidates = try model.beam(entry.encoded, options: options, timings: &timings)
            winner = candidates.first ?? greedy
            beams = candidates.enumerated().map { rank, candidate in
                let score = Double(candidate.logProbs.reduce(0, +)) / pow(Double(max(candidate.logProbs.count, 1)), AppRerank.lengthPenalty)
                return BeamCandidate(
                    id: rank, latex: model.tokenizer.decode(candidate.body), l2rScore: score, r2lScore: nil,
                    combinedScore: score, isWinner: rank == 0, wasPromotedByR2L: false)
            }
        } else if mode == .beamR2L {
            let refinement = try model.refine(entry.encoded, options: options, timings: &timings)
            winner = refinement.candidates[refinement.decision.winner]
            changedByRescoring = refinement.decision.winner != 0
            beams = Self.beamCandidates(refinement, tokenizer: model.tokenizer)
        }
        timings.totalMs = (CFAbsoluteTimeGetCurrent() - start) * 1000

        let encoded = entry.encoded, strip = encoded.strip
        return RecognitionResult(
            latex: model.tokenizer.decode(winner.body), decodedTokens: Self.tokens(winner, tokenizer: model.tokenizer),
            overallConfidence: winner.confidence, totalMs: timings.totalMs, encodeMs: timings.encodeMs,
            decodeMs: timings.decodeMs, r2lMs: timings.r2lMs, strokeCount: encoded.strokeCount,
            pointCount: encoded.pointCount, stripHeight: strip.height, stripWidth: strip.width, visionGridW: 0,
            visionGridH: 0, stripLumBytes: Array(strip.ink), stripOrderBytes: Array(strip.order), modality: modality,
            decodingMode: mode, r2lUsed: mode == .beamR2L, r2lChangedWinner: changedByRescoring, prefixVerifiedCount: 0,
            encoderCacheHit: cached != nil, beams: beams, truncated: !winner.isFinished, isV2Model: false,
            chunkBucket: encoded.chunkBucket, activeProfileName: nil, usedWriterStyle: false, usedLoRAAdapter: false,
            matchedCorrectionCache: false, timings: timings, phase: mode == .greedy ? .greedy : .refined,
            greedyLatex: model.tokenizer.decode(greedy.body), greedyConfidence: greedy.confidence)
    }

    private func store(_ entry: CacheEntry) {
        cache.removeAll { $0.key == entry.key }
        cache.append(entry)
        while cache.count > 1,
              cache.count > Self.cacheEntries || cache.reduce(0, { $0 + $1.encoded.byteCount }) > Self.cacheBytes {
            cache.removeFirst()
        }
    }

    private static func beamCandidates(_ refinement: RecognizerV3.Refinement, tokenizer: LatexTokenizer) -> [BeamCandidate] {
        let winner = refinement.decision.winner
        // The winner leads even where the language model fell short of its threshold.
        let order = refinement.candidates.indices.sorted {
            if ($0 == winner) != ($1 == winner) { return $0 == winner }
            return refinement.decision.scores[$0] > refinement.decision.scores[$1]
        }
        return order.enumerated().map { rank, index in
            let l2r = refinement.l2r[index], r2l = refinement.r2l[index]
            let norm = pow(Double(l2r.count), AppRerank.lengthPenalty)
            return BeamCandidate(
                id: rank, latex: tokenizer.decode(refinement.candidates[index].body),
                l2rScore: Double(l2r.reduce(0, +)) / norm, r2lScore: Double(r2l.reduce(0, +)) / norm,
                combinedScore: refinement.decision.scores[index], isWinner: index == winner,
                wasPromotedByR2L: index == winner && winner != 0)
        }
    }

    private static func tokens(_ hypothesis: RecognizerV3.Hypothesis, tokenizer: LatexTokenizer) -> [DecodedToken] {
        zip(hypothesis.body, hypothesis.logProbs).enumerated().map { index, token in
            let text = tokenizer.tokens[token.0]
            return DecodedToken(
                id: index, tokenId: token.0, text: text, confidence: exp(token.1), category: TokenCategory.classify(text),
                visionAttention: nil)
        }
    }

    /// 64-bit FNV-1a over the exact coordinates and times.
    static func fingerprint(_ strokes: [RawStroke]) -> UInt64 {
        var hash: UInt64 = 14_695_981_039_346_656_037
        func mix(_ value: UInt64) { hash = (hash ^ value) &* 1_099_511_628_211 }
        for stroke in strokes {
            mix(UInt64(stroke.points.count))
            for point in stroke.points {
                mix(point.x.bitPattern)
                mix(point.y.bitPattern)
                mix((point.timeMs ?? -1).bitPattern)
            }
        }
        return hash
    }
}

extension RecognitionResult {
    var reading: EquationReading {
        EquationReading(
            latex: latex, confidence: overallConfidence, phase: phase, timings: timings ?? RecognitionTimings(),
            changedFromGreedy: greedyLatex != nil && greedyLatex != latex, alternatives: Self.alternatives(beams))
    }

    /// Candidates that the recogniser finds nearly as likely as the winner.
    static func alternatives(_ beams: [BeamCandidate]) -> [String] {
        func score(_ beam: BeamCandidate) -> Double { beam.r2lScore.map { (1 - AppRerank.r2lAlpha) * beam.l2rScore + AppRerank.r2lAlpha * $0 } ?? beam.l2rScore }
        guard let winner = beams.first(where: \.isWinner) else { return [] }
        var seen: Set<String> = [winner.latex]
        return beams.filter { score($0) > score(winner) - AppRerank.alternativeGap }.sorted { score($0) > score($1) }.map(\.latex).filter { seen.insert($0).inserted }
    }
}
