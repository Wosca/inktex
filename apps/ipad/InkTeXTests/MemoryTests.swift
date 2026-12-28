import XCTest
@testable import InkTeX

final class ModelCacheTests: ShellTestCase {
    private var folder: URL { root.appendingPathComponent("cache") }
    private var model: URL { root.appendingPathComponent("weights.onnx") }
    private var cache: InkOrtModelCache { InkOrtModelCache(root: folder, minimumBytes: 0) }

    private func installModel() throws {
        let fixtures = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "Fixtures", withExtension: nil))
        try FileManager.default.copyItem(at: fixtures.appendingPathComponent("fp16_weights.onnx"), to: model)
    }

    private func entries() -> [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? [])
    }

    private func output(_ session: InkOrtSession) throws -> [Float] {
        let x = (0..<128).map { Float($0 % 9) - 4 }
        return try session.run(inputs: ["x": InkOrtValue(floats: x, shape: [2, 64])], outputs: ["y"])[0].floats()
    }

    func testAPreparedModelGivesTheSameOutputAndIsReused() throws {
        try installModel()
        let expected = try output(InkOrtSession(modelPath: model.path))
        XCTAssertGreaterThan(expected.map(abs).max() ?? 0, 1)
        XCTAssertEqual(try output(cache.session(modelPath: model.path, options: .init())), expected)

        XCTAssertEqual(entries().count, 1, "no temporary files may stay behind")
        let weights = try XCTUnwrap(entries().first).appendingPathComponent("weights.bin")
        XCTAssertGreaterThanOrEqual(try Data(contentsOf: weights).count, 64 * 64 * 2)
        let written = try FileManager.default.attributesOfItem(atPath: weights.path)[.systemFileNumber] as? Int
        XCTAssertEqual(try output(cache.session(modelPath: model.path, options: .init())), expected)
        XCTAssertEqual(try FileManager.default.attributesOfItem(atPath: weights.path)[.systemFileNumber] as? Int, written)
        XCTAssertGreaterThan(cache.byteCount, 0)
    }

    func testADamagedCopyIsMadeAgain() throws {
        try installModel()
        let expected = try output(cache.session(modelPath: model.path, options: .init()))
        try Data("broken".utf8).write(to: XCTUnwrap(entries().first).appendingPathComponent("model.onnx"))
        XCTAssertEqual(try output(cache.session(modelPath: model.path, options: .init())), expected)
        XCTAssertEqual(entries().count, 1)
    }

    func testOtherSettingsReplaceTheCopyAndRemovalDeletesIt() throws {
        try installModel()
        let session = try cache.session(modelPath: model.path, options: .init())
        let expected = try output(session), first = entries()
        var other = InkOrtSessionOptions()
        other.graphOptimization = .basic
        _ = try cache.session(modelPath: model.path, options: other)
        XCTAssertEqual(entries().count, 1)
        XCTAssertNotEqual(entries(), first)

        cache.remove(cache.keys(modelsIn: root))
        XCTAssertEqual(entries(), [])
        XCTAssertEqual(try output(session), expected, "open sessions keep their mapped weights")
    }

    func testCopiesOfAModelDoNotShareTheirFiles() throws {
        try installModel()
        let copies = root.appendingPathComponent("copies")
        try FileManager.default.createDirectory(at: copies, withIntermediateDirectories: true)
        let copy = copies.appendingPathComponent(model.lastPathComponent)
        // Keeps the date, like an import from Files.
        try FileManager.default.copyItem(at: model, to: copy)
        _ = try cache.session(modelPath: model.path, options: .init())
        XCTAssertTrue(cache.isPrepared(model))
        XCTAssertFalse(cache.isPrepared(copy))
        _ = try cache.session(modelPath: copy.path, options: .init())
        cache.remove(cache.keys(modelsIn: copies))
        XCTAssertTrue(cache.isPrepared(model))
        XCTAssertFalse(cache.isPrepared(copy))
    }

    func testWithoutAPlaceToWriteTheModelIsOpenedDirectly() throws {
        try installModel()
        try Data().write(to: folder)
        XCTAssertEqual(
            try output(cache.session(modelPath: model.path, options: .init())), try output(InkOrtSession(modelPath: model.path)))
        XCTAssertThrowsError(try cache.session(modelPath: root.appendingPathComponent("none.onnx").path, options: .init()))
    }

    func testSmallModelsAreNotPrepared() throws {
        try installModel()
        _ = try InkOrtModelCache(root: folder).session(modelPath: model.path, options: .init())
        XCTAssertEqual(entries(), [])
    }

    func testTheSharedArenaRunsAModel() throws {
        try installModel()
        var options = InkOrtSessionOptions()
        options.useSharedArena = true
        let expected = try output(InkOrtSession(modelPath: model.path))
        XCTAssertEqual(try output(InkOrtSession(modelPath: model.path, options: options)), expected)
        XCTAssertEqual(try output(InkOrtSession(modelPath: model.path, options: options)), expected)
    }
}

final class MemoryMonitorTests: XCTestCase {
    func testTheSamplerSeesASpikeThatIsOver() {
        let before = MemoryMonitor.physicalFootprintMB(), sampler = FootprintSampler()
        autoreleasepool {
            let spike = InkOrtBuffer(byteCount: 64 << 20)
            spike.withUnsafeMutableBytes { _ = memset($0.baseAddress!, 1, $0.count) }
            Thread.sleep(forTimeInterval: 0.1)
        }
        XCTAssertGreaterThan(sampler.stop(), before + 50)
        XCTAssertGreaterThanOrEqual(MemoryMonitor.peakFootprintMB(), before)
        XCTAssertLessThan(MemoryMonitor.trim(), before + 40)
    }

    func testASlotOnlyGivesUpUnusualSizes() throws {
        let slot = TensorSlot(.float)
        func address(_ count: Int) throws -> UnsafeMutableRawPointer? { try slot.tensor([count]).data }
        let small = try address(1000)
        slot.trim(toBytes: 4096)
        XCTAssertEqual(try address(1000), small, "small buffers are kept")
        _ = try address(100_000)
        XCTAssertGreaterThanOrEqual(slot.byteCount, 400_000)
        slot.trim(toBytes: 4096)
        XCTAssertEqual(slot.byteCount, 0)
    }

    func testStagesAndComponentsAreShown() {
        var snapshot = PerfSnapshot()
        snapshot.memory = MemoryStages(
            baselineMB: 80, loadedMB: 130, pagePeakMB: 290, trimmedMB: 140, components: [.init(name: "Encoder", megabytes: 0.4)])
        let rows = Dictionary(uniqueKeysWithValues: PerfText(snapshot: snapshot).rows.map { ($0.title, $0.value) })
        XCTAssertEqual(rows["RAM before models"], "80 MB")
        XCTAssertEqual(rows["RAM models loaded"], "130 MB")
        XCTAssertEqual(rows["RAM page peak"], "290 MB")
        XCTAssertEqual(rows["RAM after trim"], "140 MB")
        XCTAssertEqual(rows["RAM Encoder"], "0 MB")
    }
}

/// The RAM of a full page with the real models, in an iPad or its simulator. A Mac Catalyst build starts 75 MB higher,
/// and macOS keeps over 100 MB of freed memory. Skipped unless `INKTEX_DEV_MODELS` names a folder with them.
/// Lines start with `MEMORY`. The kernel's peak covers the whole process, so run this test on its own:
/// once to prepare the models, and again for the number that every later launch gets.
@MainActor
final class PageMemoryTests: XCTestCase {
    private static let limitMB = 500.0

    private func footprint() -> (now: Double, peak: Double) {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.stride / MemoryLayout<natural_t>.stride)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        XCTAssertEqual(result, KERN_SUCCESS)
        return (Double(info.phys_footprint) / 1_048_576, Double(info.ledger_phys_footprint_peak) / 1_048_576)
    }

    private func report(_ stage: String) {
        let (now, peak) = footprint()
        print(String(format: "MEMORY %@: now %.0f MB, peak so far %.0f MB", stage, now, peak))
    }

    func testFlowchart() async throws {
        // Whatever ran before in this process may already have a higher peak.
        let isAlone = footprint().peak < 200
        let folder = try PageFixtures.coordinatorFolder()
        let bundle = try XCTUnwrap(DevModels.bundles().first)
        report("before models")
        let queue = DispatchQueue(label: "memory-test")
        let reader = try await withCheckedThrowingContinuation { (done: CheckedContinuation<EquationReaderV3, Error>) in
            queue.async {
                done.resume(with: Result { try EquationReaderV3(bundle: bundle, v3: XCTUnwrap(bundle.v3), queue: queue) })
            }
        }
        report("recogniser loaded (\(bundle.v3?.precision.rawValue ?? "?"))")
        let session = PageSession(recognizer: { reader }, pace: .init(settle: .zero, idle: .zero)) {
            try PageCoordinatorEngine(folder: folder)
        }
        await session.load()
        XCTAssertEqual(session.status, .ready)
        report("page model loaded")

        let start = ContinuousClock.now
        session.strokesChanged(try PageFixtures.demo("integral-flowchart").rawStrokes)
        for _ in 0..<2400 {
            if !session.isWorking, session.content.equations.count == 5, session.content.equations.allSatisfy({ $0.refined != nil }) { break }
            try await Task.sleep(for: .milliseconds(25))
        }
        XCTAssertEqual(session.content.equations.count, 5)
        XCTAssertEqual(session.content.objects.count, 16)
        for equation in session.content.equations { XCTAssertNotNil(equation.refined); print("MEMORY read \(equation.latex ?? "-")") }
        print("MEMORY page done in \(ContinuousClock.now - start)")
        report("after the flowchart")
        if isAlone { XCTAssertLessThan(footprint().peak, Self.limitMB) } else { print("MEMORY not alone, so the limit is not checked") }
        NotificationCenter.default.post(name: UIApplication.didReceiveMemoryWarningNotification, object: nil)
        await withCheckedContinuation { done in queue.async { done.resume() } }
        malloc_zone_pressure_relief(nil, 0)
        report("after a memory warning")
    }
}
