import os
import XCTest
@testable import InkTeX

/// Tests with the released models. Skipped unless `INKTEX_DEV_MODELS` is set, see `DevModelTests`.
final class RecognizerModelTests: XCTestCase {
    private static let queue = DispatchQueue(label: "test.recognizer", qos: .userInitiated)

    /// `normalize_latex` of `ml/tokenizer/latex_tokenizer.py`, for formulas without text.
    private func normalized(_ latex: String) throws -> String {
        let pattern = try NSRegularExpression(pattern: #"\\[A-Za-z]+|\\.|\S"#)
        let text = latex as NSString
        return LatexTokenizer.detokenize(pattern.matches(in: latex, range: NSRange(location: 0, length: text.length)).map {
            text.substring(with: $0.range)
        })
    }

    private func reader(_ bundle: LocatedModelBundle) throws -> EquationReaderV3 {
        try Self.queue.sync {
            try EquationReaderV3(bundle: bundle, v3: XCTUnwrap(bundle.v3), queue: Self.queue)
        }
    }

    func testDemos() async throws {
        for bundle in try DevModels.bundles() {
            let reader = try reader(bundle)
            for demo in try DevModels.demos(.equation) {
                let name = "\(bundle.manifest.quantization ?? "") \(demo.id)"
                let expected = try normalized(XCTUnwrap(demo.expected.first))
                let greedy = try await reader.readGreedy(demo.rawStrokes)
                XCTAssertEqual(try normalized(greedy.latex), expected, "\(name) greedy")
                XCTAssertEqual(greedy.phase, .greedy)
                XCTAssertFalse(greedy.changedFromGreedy)
                XCTAssertGreaterThan(greedy.timings.encodeMs, 0)
                let refined = try await reader.readRefined(demo.rawStrokes)
                XCTAssertEqual(try normalized(refined.latex), expected, "\(name) refined")
                XCTAssertEqual(refined.phase, .refined)
                XCTAssertEqual(refined.timings.encodeMs, 0, "the encoder output is cached")
                XCTAssertGreaterThan(refined.timings.lmMs, 0)
                let (a, b) = (greedy.timings, refined.timings)
                print(String(
                    format: "V3 %@ | greedy %.0f ms: prepare %.1f, encode %.1f, decode %.1f in %d steps | "
                        + "refined +%.0f ms: beam %.1f in %d steps, R2L %.1f, LM %.1f",
                    name, a.totalMs, a.preprocessMs, a.encodeMs, a.decodeMs, a.decodeSteps,
                    b.totalMs, b.decodeMs, b.decodeSteps, b.r2lMs, b.lmMs))
            }
            reader.close()
        }
    }

    /// The fixtures hold FP32 results. FP16 must decode the same tokens; INT8 is only reported.
    func testFixtures() throws {
        let expressions = try Fixture.load(Fixture.Recognizer.self, "recognizer_fixtures").expressions
        for bundle in try DevModels.bundles() {
            let model = try DevModels.recognizer(bundle), options = try InkOrtRunOptions()
            let strict = bundle.manifest.quantization != "int8"
            var sameGreedy = 0, sameWinner = 0, sameCandidates = 0, worst: Float = 0, worstLM = 0.0
            for item in expressions {
                var timings = RecognitionTimings()
                let encoded = try model.encode(item.rawStrokes, modality: .bimodal, options: options, timings: &timings)
                let greedy = try model.greedy(encoded, options: options, timings: &timings)
                let refined = try model.refine(encoded, options: options, timings: &timings)
                let bodies = item.lm.bodies
                let winner = refined.candidates[refined.decision.winner].body
                sameGreedy += greedy.body == item.greedy_ids.filter { $0 != 3 } ? 1 : 0
                sameWinner += winner == bodies[item.app_rerank.winner] ? 1 : 0
                sameCandidates += Set(refined.candidates.map(\.body)).intersection(bodies).count
                if strict {
                    XCTAssertEqual(greedy.body, item.greedy_ids.filter { $0 != 3 }, item.id)
                    XCTAssertEqual(model.tokenizer.decode(winner), item.final_latex, item.id)
                }
                // Score the fixture's own candidates, so that a different beam cannot hide a scoring error.
                let l2r = try model.score(bodies, .l2r, encoded: encoded, options: options)
                let r2l = try model.score(bodies, .r2l, encoded: encoded, options: options)
                for (a, b) in zip((l2r + r2l).joined(), (item.l2r_token_logps + item.r2l_token_logps).joined()) {
                    worst = max(worst, abs(a - b))
                }
                // The search's running scores and a second pass over the finished text must agree.
                for (candidate, scores) in zip(refined.candidates, try model.score(
                    refined.candidates.map(\.body), .l2r, encoded: encoded, options: options)) where strict && candidate.isFinished {
                    for (a, b) in zip(candidate.logProbs, scores) { XCTAssertEqual(a, b, accuracy: 0.05, item.id) }
                }
                let lm = try XCTUnwrap(model.languageScores(bodies, options: options))
                for (a, b) in [(lm.l2r, item.lm.l2r.scores), (lm.r2l, item.lm.r2l.scores)] {
                    for (x, y) in zip(a.sum + a.mean + a.min, b.sum + b.mean + b.min) { worstLM = max(worstLM, abs(x - y)) }
                }
            }
            if strict {
                XCTAssertLessThan(worst, 0.05)
                XCTAssertLessThan(worstLM, 0.05)
            }
            print("V3 fixtures \(bundle.manifest.quantization ?? "") | \(expressions.count) expressions | same greedy \(sameGreedy), "
                + "same final \(sameWinner), shared candidates \(sameCandidates) of \(5 * expressions.count) | "
                + "largest token log-prob difference \(worst), LM \(worstLM)")
        }
    }

    /// The Core ML encoder must lead to the same text. Skipped if the bundle has none or no size runs here.
    func testTheGPUReadsTheSame() async throws {
        // On its own line, because XCTUnwrap turns the skip without models into a failure.
        let bundles = try DevModels.bundles(), options = try InkOrtRunOptions()
        let model = try DevModels.recognizer(XCTUnwrap(bundles.first))
        guard let graph = model.coreMLEncoder else { throw XCTSkip("no Core ML encoder") }
        var compared = 0
        for item in try Fixture.load(Fixture.Recognizer.self, "recognizer_fixtures").expressions {
            var timings = RecognitionTimings()
            let reference = try model.encode(item.rawStrokes, modality: .bimodal, options: options, timings: &timings)
            let size = "w\(reference.strip.width)_c\(reference.chunkBucket)", deadline = Date.now + 30
            var encoded = reference
            repeat {
                timings = RecognitionTimings()
                encoded = try model.encode(item.rawStrokes, modality: .bimodal, onGPU: true, options: options, timings: &timings)
                if model.provider == .cpu { try await Task.sleep(for: .milliseconds(100)) }
            } while model.provider == .cpu && graph.isFast(size) != false && .now < deadline
            guard model.provider == .mixed else { continue }
            compared += 1
            let encodeMs = timings.encodeMs
            let expected = try model.greedy(reference, options: options, timings: &timings)
            let greedy = try model.greedy(encoded, options: options, timings: &timings)
            XCTAssertEqual(greedy.body, expected.body, item.id)
            let difference = zip(greedy.logProbs, expected.logProbs).map { abs($0 - $1) }.max() ?? 0
            XCTAssertLessThan(difference, 0.05, item.id)
            print("COREML encoder \(size): \(String(format: "%.1f", encodeMs)) ms, largest log-prob difference \(difference)")
        }
        if compared == 0 { throw XCTSkip("no size runs on this GPU") }
    }

    func testModalitiesAndEmptyInk() async throws {
        let bundles = try DevModels.bundles() // Outside of XCTUnwrap, which reports a skip as a failure.
        let bundle = try XCTUnwrap(bundles.first)
        let reader = try reader(bundle)
        defer { reader.close() }
        let demo = try XCTUnwrap(DevModels.demos(.equation).first)
        for modality in ModalityMode.allCases {
            let result = try await reader.recognize(demo.rawStrokes, modality: modality, mode: .greedy)
            XCTAssertFalse(result.encoderCacheHit, "each modality has its own encoder output")
            XCTAssertFalse(result.latex.isEmpty)
            print("V3 \(modality.rawValue): \(result.latex)")
        }
        let beam = try await reader.recognize(demo.rawStrokes, modality: .bimodal, mode: .beam)
        XCTAssertTrue(beam.encoderCacheHit)
        XCTAssertEqual(beam.beams.count, AppRerank.beamSize)
        _ = try await reader.readRefined([])
    }

    func testCancellationStopsTheModel() async throws {
        let bundles = try DevModels.bundles()
        let reader = try reader(XCTUnwrap(bundles.first))
        defer { reader.close() }
        let demo = try XCTUnwrap(DevModels.demos(.equation).first)
        // Different ink each time, so nothing comes from the cache.
        func ink(_ i: Int) -> [RawStroke] { demo.rawStrokes + [RawStroke(points: [RawStrokePoint(x: Double(i), y: 0, timeMs: nil)])] }
        _ = try await reader.readRefined(ink(-3)) // Loads the language model.
        // The fastest of three: one slow reading would move the last cancels past the end of the others.
        var full = Double.infinity
        for i in -2...0 { full = min(full, try await reader.readRefined(ink(i)).timings.totalMs) }
        var slowest = 0.0, stopped = 0
        for i in 1...12 {
            let finished = OSAllocatedUnfairLock(initialState: false)
            let task = Task {
                _ = try await reader.readRefined(ink(i))
                finished.withLock { $0 = true }
            }
            try await Task.sleep(nanoseconds: UInt64(Double(i) / 14 * full * 1e6))
            let wasFinished = finished.withLock { $0 }
            let start = CFAbsoluteTimeGetCurrent()
            task.cancel()
            do {
                try await task.value
                XCTAssertTrue(wasFinished, "reading \(i) was not cancelled")
            } catch {
                XCTAssertTrue(error is CancellationError, "\(error)")
                stopped += 1
            }
            // The queue is free again once a new block gets its turn.
            await withCheckedContinuation { done in Self.queue.async { done.resume() } }
            slowest = max(slowest, (CFAbsoluteTimeGetCurrent() - start) * 1000)
        }
        print(String(
            format: "V3 cancellation | full reading %.0f ms | %d of 12 stopped | slowest stop %.0f ms", full, stopped, slowest))
        XCTAssertGreaterThanOrEqual(stopped, 8, "too few readings were still running when they were cancelled")
        // The reader still works afterwards.
        let reading = try await reader.readRefined(demo.rawStrokes)
        XCTAssertEqual(try normalized(reading.latex), try normalized(demo.expected[0]))
    }

    @MainActor
    func testEngineLoadsSwapsAndUnloads() async throws {
        let bundles = try DevModels.bundles(), files = FileManager.default
        let models = ModelBundleLocator.importedModelsDirectory
        try files.createDirectory(at: models, withIntermediateDirectories: true)
        let links = bundles.map { models.appendingPathComponent("test-\($0.directory.lastPathComponent)") }
        defer { links.forEach { try? files.removeItem(at: $0) } }
        for (link, bundle) in zip(links, bundles) {
            try? files.removeItem(at: link)
            try files.createSymbolicLink(at: link, withDestinationURL: bundle.directory)
        }
        func waitUntilReady(_ engine: InkTeXEngine) async throws {
            for _ in 0..<600 where engine.status == .loading { try await Task.sleep(nanoseconds: 50_000_000) }
            XCTAssertEqual(engine.status, .ready)
        }

        let suite = "InkTeXTests-\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let engine = InkTeXEngine(defaults: defaults)
        XCTAssertNil(engine.equationRecognizer)
        try await waitUntilReady(engine)
        XCTAssertEqual(engine.recognizerInfo, RecognizerInfo(name: "InkTeX v4-Mini", precision: .fp16, provider: .cpu))
        let demo = try XCTUnwrap(DevModels.demos(.equation).first)
        let greedy = try await engine.recognize(strokes: demo.rawStrokes, modality: .bimodal, decodingMode: .greedy)
        XCTAssertEqual(greedy.phase, .greedy)
        let refined = try await engine.recognize(strokes: demo.rawStrokes, modality: .bimodal)
        XCTAssertEqual(refined.phase, .refined)
        XCTAssertTrue(refined.encoderCacheHit)
        XCTAssertEqual(refined.greedyLatex, greedy.latex)
        XCTAssertNotNil(refined.greedyConfidence)

        let old = try XCTUnwrap(engine.equationRecognizer)
        let int8 = try XCTUnwrap(engine.availableBundles.first { $0.v3?.precision == .int8 })
        engine.selectBundle(int8)
        XCTAssertNil(engine.equationRecognizer)
        try await waitUntilReady(engine)
        XCTAssertEqual(engine.recognizerInfo?.precision, .int8)
        do {
            _ = try await old.readGreedy(demo.rawStrokes)
            XCTFail("the old model must be gone")
        } catch { XCTAssertTrue(error is CancellationError) }

        engine.unloadModel()
        XCTAssertNil(engine.equationRecognizer)
        XCTAssertNil(engine.recognizerInfo)
        XCTAssertEqual(engine.status, .missingModel)

        let relaunched = InkTeXEngine(defaults: defaults)
        try await waitUntilReady(relaunched)
        XCTAssertEqual(relaunched.recognizerInfo?.precision, .int8, "the chosen model is remembered")
    }

    func testMemoryReleaseAndClose() async throws {
        let bundles = try DevModels.bundles()
        let reader = try reader(XCTUnwrap(bundles.first))
        let demo = try XCTUnwrap(DevModels.demos(.equation).first)
        let before = try await reader.readRefined(demo.rawStrokes)
        XCTAssertEqual(reader.facts.components.map(\.id), ["encoder", "decoder_step", "lm"])
        await MainActor.run {
            NotificationCenter.default.post(name: UIApplication.didReceiveMemoryWarningNotification, object: nil)
        }
        await withCheckedContinuation { done in Self.queue.async { done.resume() } }
        XCTAssertEqual(reader.facts.components.map(\.id), ["encoder", "decoder_step"])
        let after = try await reader.readRefined(demo.rawStrokes)
        XCTAssertGreaterThan(after.timings.encodeMs, 0)
        XCTAssertEqual(after.latex, before.latex)
        reader.close()
        do {
            _ = try await reader.readGreedy(demo.rawStrokes)
            XCTFail("closed readers must refuse work")
        } catch { XCTAssertTrue(error is CancellationError) }
    }
}
