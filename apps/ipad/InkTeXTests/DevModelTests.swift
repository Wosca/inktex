import XCTest
@testable import InkTeX

/// Loads the released `inktex-onnx-v3` bundles and compares CPU with CoreML. Skipped unless
/// `INKTEX_DEV_MODELS` names a folder that holds unzipped bundles, e.g.
/// `TEST_RUNNER_INKTEX_DEV_MODELS=~/Library/Caches/inktex-dev-models xcodebuild test ...`.
/// Lines start with `DEVMODEL`. Simulator timings say nothing about a real iPad.
final class DevModelTests: XCTestCase {
    private struct Bundle {
        let name: String
        let url: URL
        let config: [String: Any]
        let files: [String: String]

        init(url: URL) throws {
            let json = try JSONSerialization.jsonObject(with: Data(contentsOf: url.appendingPathComponent("manifest.json")))
            let manifest = try XCTUnwrap(json as? [String: Any])
            XCTAssertEqual(manifest["format"] as? String, "inktex-onnx-v3")
            self.url = url
            config = try XCTUnwrap(manifest["model_config"] as? [String: Any])
            let precisions = try XCTUnwrap(manifest["files"] as? [String: [String: [String: Any]]])
            let (precision, graphs) = try XCTUnwrap(precisions.first { $0.key != "coreml" })
            name = precision
            files = graphs.compactMapValues { $0["file"] as? String }
        }

        func path(_ graph: String) throws -> String { url.appendingPathComponent(try XCTUnwrap(files[graph])).path }
        func int(_ key: String) throws -> Int { try XCTUnwrap(config[key] as? Int, key) }
    }

    private typealias Inputs = [String: InkOrtValue]
    private let widths = [256, 512, 1024, 1536]
    private var cacheRoot: URL!

    private func bundles() throws -> [Bundle] {
        guard let root = ProcessInfo.processInfo.environment["INKTEX_DEV_MODELS"], !root.isEmpty else {
            throw XCTSkip("INKTEX_DEV_MODELS is not set")
        }
        let folders = try FileManager.default.contentsOfDirectory(
            at: URL(fileURLWithPath: root), includingPropertiesForKeys: nil)
        let bundles = try folders
            .filter { FileManager.default.fileExists(atPath: $0.appendingPathComponent("manifest.json").path) }
            .sorted { $0.path < $1.path }.map(Bundle.init)
        return try XCTUnwrap(bundles.isEmpty ? nil : bundles, "no bundles in \(root)")
    }

    override func setUpWithError() throws {
        cacheRoot = FileManager.default.temporaryDirectory.appendingPathComponent("devmodel-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: cacheRoot, withIntermediateDirectories: true)
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: cacheRoot)
    }

    private func options(_ coreML: InkOrtCoreMLOptions? = nil, _ overrides: [String: Int] = [:]) -> InkOrtSessionOptions {
        var options = InkOrtSessionOptions()
        options.intraOpThreads = 4
        options.recordGraphAssignment = true
        options.coreML = coreML
        options.freeDimensionOverrides = overrides
        return options
    }

    private func ms(_ body: () throws -> Void) rethrows -> Double {
        let start = DispatchTime.now().uptimeNanoseconds
        try body()
        return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
    }

    private func report(_ text: String) { print("DEVMODEL \(text)") }

    /// Symbolic dimensions of a graph matched against concrete inputs. The names come from the exporter and are
    /// not stable, so they are looked up instead of hard-coded.
    private func overrides(_ session: InkOrtSession, _ inputs: Inputs) throws -> [String: Int] {
        var result: [String: Int] = [:]
        for info in session.inputs {
            for (dim, size) in zip(info.shape, try XCTUnwrap(inputs[info.name]).shape) {
                if case let .symbolic(name?) = dim { result[name] = size }
            }
        }
        return result
    }

    /// Largest absolute difference and relative L2 error, ignoring rows that `mask` marks as padding.
    private func difference(_ value: InkOrtValue, to reference: InkOrtValue, mask: InkOrtValue?) throws -> String {
        XCTAssertEqual(value.shape, reference.shape)
        let a = try value.floats(), b = try reference.floats()
        let padding = try mask?.bools() ?? [false]
        let rowLength = a.count / padding.count
        var worst: Float = 0, error = 0.0, norm = 0.0
        for i in a.indices where !padding[i / rowLength] {
            let d = abs(a[i] - b[i])
            worst = d.isNaN ? .infinity : max(worst, d)
            error += Double(d * d)
            norm += Double(b[i] * b[i])
        }
        XCTAssertGreaterThan(norm, 0, "nothing to compare")
        return String(format: " | vs CPU: max diff %.4g, relative L2 %.2g", worst, (error / norm).squareRoot())
    }

    /// Footprint after returning freed memory to the system, so that earlier sessions do not hide growth.
    private func settledFootprintMB() -> Double {
        malloc_zone_pressure_relief(nil, 0)
        return MemoryMonitor.physicalFootprintMB()
    }

    /// Loads twice (second time with a warm CoreML cache) and times 6 runs.
    /// Returns the outputs of the last run, or nil if this configuration failed.
    private func measure(
        _ label: String, path: String, options: InkOrtSessionOptions, outputs: [String],
        reference: [InkOrtValue]?, inputs: Inputs
    ) -> [InkOrtValue]? {
        do {
            let before = settledFootprintMB()
            var session: InkOrtSession!
            let load = try ms { session = try InkOrtSession(modelPath: path, options: options) }
            let loaded = MemoryMonitor.physicalFootprintMB()
            var results: [InkOrtValue] = []
            var times: [Double] = []
            for _ in 0..<6 {
                times.append(try ms { results = try session.run(inputs: inputs, outputs: outputs) })
            }
            let ran = MemoryMonitor.physicalFootprintMB()
            let partitions = try session.graphAssignment()
            let coreML = partitions.filter { $0.provider == "CoreMLExecutionProvider" }
            let cpuNodes = partitions.filter { $0.provider == "CPUExecutionProvider" }.flatMap(\.operatorTypes)
            var line = String(
                format: "%@ | load %.0f ms | first run %.1f ms | median %.1f ms | RAM load +%.0f run +%.0f MB | CoreML nodes %d in %d partitions, CPU nodes %d",
                label, load, times[0], times.dropFirst().sorted()[2], loaded - before, ran - before,
                coreML.reduce(0) { $0 + $1.operatorTypes.count }, coreML.count, cpuNodes.count)
            if options.coreML != nil {
                session = nil
                line += String(format: " | reload %.0f ms", try ms { session = try InkOrtSession(modelPath: path, options: options) })
                let counts = Dictionary(grouping: cpuNodes, by: { $0 }).mapValues(\.count)
                    .sorted { ($1.value, $0.key) < ($0.value, $1.key) }.prefix(8)
                line += " | CPU ops " + counts.map { "\($0.key):\($0.value)" }.joined(separator: " ")
            }
            if let reference {
                line += try difference(results[0], to: reference[0], mask: reference.count > 1 ? reference[1] : nil)
            }
            report(line)
            return results
        } catch {
            report("\(label) | FAILED: \(String(describing: error).prefix(400))")
            return nil
        }
    }

    private func coreML(
        _ tag: String, format: InkOrtCoreMLOptions.ModelFormat = .mlProgram, requireStatic: Bool = false
    ) throws -> InkOrtCoreMLOptions {
        let folder = cacheRoot.appendingPathComponent(tag)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return InkOrtCoreMLOptions(modelFormat: format, requireStaticInputShapes: requireStatic, cacheDirectory: folder.path)
    }

    private func noise(_ count: Int, _ range: ClosedRange<Float>, seed: UInt64) -> [Float] {
        var state = seed
        return (0..<count).map { _ in
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return range.lowerBound + Float(state >> 40) / Float(1 << 24) * (range.upperBound - range.lowerBound)
        }
    }

    private func encoderInputs(_ bundle: Bundle, width: Int, chunks: Int = 128) throws -> Inputs {
        let channels = try bundle.int("vision_in_chans"), height = try bundle.int("vision_height")
        let size = try bundle.int("chunk_size"), points = try bundle.int("point_dim"), meta = try bundle.int("chunk_meta_dim")
        // In every v3 mask, true means padding.
        let used = chunks * 3 / 4
        return [
            "images": try InkOrtValue(floats: noise(channels * height * width, 0...1, seed: 1), shape: [1, channels, height, width]),
            "image_widths": try InkOrtValue(int64s: [Int64(width)], shape: [1]),
            "chunk_points": try InkOrtValue(floats: noise(chunks * size * points, -1...1, seed: 2), shape: [1, chunks, size, points]),
            "chunk_point_mask": try InkOrtValue(bools: (0..<chunks * size).map { $0 >= used * size }, shape: [1, chunks, size]),
            "chunk_meta": try InkOrtValue(floats: noise(chunks * meta, -1...1, seed: 3), shape: [1, chunks, meta]),
            "chunk_mask": try InkOrtValue(bools: (0..<chunks).map { $0 >= used }, shape: [1, chunks]),
            "writer_style": try .zeros(.float, shape: [1, try bundle.int("style_dim")]),
        ]
    }

    func testEncoder() throws {
        for bundle in try bundles() {
            let path = try bundle.path("encoder")
            for width in widths {
                try autoreleasepool {
                    let inputs = try encoderInputs(bundle, width: width)
                    let label = "encoder \(bundle.name) w\(width)"
                    let cpu = try XCTUnwrap(measure("\(label) CPU", path: path, options: options(), outputs: ["memory", "memory_mask"],
                                                    reference: nil, inputs: inputs))
                    XCTAssertTrue(try cpu[0].floats().allSatisfy(\.isFinite))
                    let pinned = try overrides(InkOrtSession(modelPath: path), inputs)
                    _ = measure("\(label) CoreML MLProgram fixed shapes", path: path,
                                options: options(try coreML("e-\(bundle.name)-\(width)", requireStatic: true), pinned),
                                outputs: ["memory", "memory_mask"], reference: cpu, inputs: inputs)
                    if width == widths.last {
                        var frugal = options()
                        frugal.useCpuArena = false
                        frugal.useMemoryPattern = false
                        _ = measure("\(label) CPU without arena", path: path, options: frugal,
                                    outputs: ["memory", "memory_mask"], reference: cpu, inputs: inputs)
                    }
                    guard width == 512 else { return }
                    _ = measure("\(label) CoreML MLProgram dynamic shapes", path: path,
                                options: options(try coreML("ed-\(bundle.name)")),
                                outputs: ["memory", "memory_mask"], reference: cpu, inputs: inputs)
                    _ = measure("\(label) CoreML NeuralNetwork fixed shapes", path: path,
                                options: options(try coreML("en-\(bundle.name)", format: .neuralNetwork, requireStatic: true), pinned),
                                outputs: ["memory", "memory_mask"], reference: cpu, inputs: inputs)
                }
            }
        }
    }

    func testDecoder() throws {
        let steps = 48
        for bundle in try bundles() {
            let layers = try bundle.int("decoder_layers"), heads = try bundle.int("decoder_heads")
            let headDim = try bundle.int("d_model") / heads, vocabulary = try bundle.int("vocab_size")
            let crossNames = (0..<layers).flatMap { ["cross_k_\($0)", "cross_v_\($0)"] }
            var encoder: InkOrtSession? = try InkOrtSession(modelPath: bundle.path("encoder"), options: options())
            let encoded = try XCTUnwrap(encoder).run(
                inputs: encoderInputs(bundle, width: 512), outputs: ["memory_mask"] + crossNames)
            encoder = nil
            let cross = Dictionary(uniqueKeysWithValues: zip(["memory_mask"] + crossNames, encoded))

            for batch in [1, 5] {
                var reference: InkOrtValue?
                let configurations: [(String, InkOrtCoreMLOptions?)] = [
                    ("CPU", nil),
                    ("CoreML MLProgram dynamic shapes", try coreML("d-\(bundle.name)-\(batch)")),
                    ("CoreML MLProgram static nodes only", try coreML("ds-\(bundle.name)-\(batch)", requireStatic: true)),
                ]
                for (name, coreML) in configurations {
                    let label = "decoder \(bundle.name) b\(batch) \(name)"
                    do {
                        let before = settledFootprintMB()
                        var session: InkOrtSession!
                        let load = try ms { session = try InkOrtSession(modelPath: bundle.path("decoder_step"), options: options(coreML)) }
                        let cacheType = try XCTUnwrap(session.inputs.first { $0.name == "past_k_0" }).elementType
                        let pastNames = (0..<layers).flatMap { ["past_k_\($0)", "past_v_\($0)"] }
                        let newNames = (0..<layers).flatMap { ["new_k_\($0)", "new_v_\($0)"] }
                        var inputs = cross
                        for past in pastNames { inputs[past] = try .zeros(cacheType, shape: [batch, heads, 0, headDim]) }
                        var times: [Double] = []
                        var logits: InkOrtValue!
                        for step in 0..<steps {
                            inputs["token_ids"] = try InkOrtValue(int64s: (0..<batch).map { Int64(5 + step + $0) }, shape: [batch, 1])
                            inputs["position"] = try InkOrtValue(int64s: [Int64(step)], shape: [1])
                            var outputs: [InkOrtValue] = []
                            times.append(try ms { outputs = try session.run(inputs: inputs, outputs: ["logits"] + newNames) })
                            logits = outputs[0]
                            for (past, new) in zip(pastNames, outputs.dropFirst()) { inputs[past] = new }
                        }
                        XCTAssertEqual(logits.shape, [batch, 1, vocabulary])
                        XCTAssertEqual(inputs["past_k_0"]?.shape, [batch, heads, steps, headDim])
                        let partitions = try session.graphAssignment()
                        let accelerated = partitions.filter { $0.provider == "CoreMLExecutionProvider" }
                        var line = String(
                            format: "%@ | load %.0f ms | first step %.1f ms | median step %.2f ms | RAM +%.0f MB | CoreML nodes %d in %d partitions, CPU nodes %d",
                            label, load, times[0], times.dropFirst().sorted()[steps / 2],
                            MemoryMonitor.physicalFootprintMB() - before,
                            accelerated.reduce(0) { $0 + $1.operatorTypes.count }, accelerated.count,
                            partitions.filter { $0.provider == "CPUExecutionProvider" }.count)
                        if let reference { line += try difference(logits, to: reference, mask: nil) }
                        else { reference = logits; XCTAssertTrue(try logits.floats().allSatisfy(\.isFinite)) }
                        report(line)
                    } catch {
                        report("\(label) | FAILED: \(String(describing: error).prefix(400))")
                        XCTAssertNotNil(coreML, "CPU must work: \(error)")
                    }
                }
            }
        }
    }

    func testLanguageModel() throws {
        for bundle in try bundles() {
            let path = try bundle.path("lm")
            let tokens: [Int64] = (0..<160).map { index in index % 32 == 0 ? 1 : Int64(5 + index) }
            let inputs: Inputs = ["seq_ids": try InkOrtValue(int64s: tokens, shape: [5, 32])]
            let label = "lm \(bundle.name) 5x32"
            let cpu = try XCTUnwrap(measure("\(label) CPU", path: path, options: options(), outputs: ["sum_lp"], reference: nil, inputs: inputs))
            XCTAssertTrue(try cpu[0].floats().allSatisfy(\.isFinite))
            let pinned = try overrides(InkOrtSession(modelPath: path), inputs)
            _ = measure("\(label) CoreML MLProgram fixed shapes", path: path,
                        options: options(try coreML("l-\(bundle.name)", requireStatic: true), pinned),
                        outputs: ["sum_lp"], reference: cpu, inputs: inputs)
            _ = measure("\(label) CoreML MLProgram dynamic shapes", path: path, options: options(try coreML("ld-\(bundle.name)")),
                        outputs: ["sum_lp"], reference: cpu, inputs: inputs)
        }
    }
}
