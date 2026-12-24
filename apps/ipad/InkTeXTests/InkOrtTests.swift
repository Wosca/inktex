import XCTest
@testable import InkTeX

final class InkOrtTests: XCTestCase {
    private func fixture(_ name: String) throws -> String {
        let folder = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "Fixtures", withExtension: nil))
        return folder.appendingPathComponent("\(name).onnx").path
    }

    private func session(_ name: String, _ options: InkOrtSessionOptions = .init()) throws -> InkOrtSession {
        try InkOrtSession(modelPath: fixture(name), options: options)
    }

    private func assertThrows<T>(
        _ expected: InkOrtError, _ body: @autoclosure () throws -> T, file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertThrowsError(try body(), file: file, line: line) {
            XCTAssertEqual($0 as? InkOrtError, expected, file: file, line: line)
        }
    }

    // MARK: Values

    func testValueRoundTrips() throws {
        let floats = try InkOrtValue(floats: [1, -2, 3.5, 0, 5, 6], shape: [2, 3])
        XCTAssertEqual(floats.shape, [2, 3])
        XCTAssertEqual(floats.elementType, .float)
        XCTAssertEqual(try floats.floats(), [1, -2, 3.5, 0, 5, 6])
        XCTAssertEqual(try InkOrtValue(int64s: [Int64.min, 7], shape: [2]).int64s(), [.min, 7])
        XCTAssertEqual(try InkOrtValue(bools: [true, false, true], shape: [3, 1]).bools(), [true, false, true])
        let scalar = try InkOrtValue(int64s: [42], shape: [])
        XCTAssertEqual(scalar.shape, [])
        XCTAssertEqual(scalar.elementCount, 1)
    }

    func testFloat16RoundTrip() throws {
        // More values than any SIMD width, all exact in half precision, plus rounding, overflow and infinity.
        let exact = (0..<1003).map { Float($0) * 0.5 - 200 }
        let value = try InkOrtValue(floats: exact, shape: [17, 59], as: .float16)
        XCTAssertEqual(value.elementType, .float16)
        XCTAssertEqual(value.byteCount, 2006)
        XCTAssertEqual(try value.floats(), exact)

        let edge = try InkOrtValue(floats: [1.0 / 3, 65504, 1e6, -.infinity], shape: [4], as: .float16).floats()
        XCTAssertEqual(edge[0], 1.0 / 3, accuracy: 1e-3)
        XCTAssertNotEqual(edge[0], 1.0 / 3)
        XCTAssertEqual(Array(edge[1...]), [65504, .infinity, -.infinity])
        // 1.0 is 0x3C00
        let one = try InkOrtValue(floats: [1], shape: [1], as: .float16)
        XCTAssertEqual(one.withUnsafeBytes { $0.load(as: UInt16.self) }, 0x3C00)
    }

    func testZeros() throws {
        for type in [InkOrtElementType.float, .float16] {
            XCTAssertEqual(try InkOrtValue.zeros(type, shape: [3, 5]).floats(), [Float](repeating: 0, count: 15))
            let empty = try InkOrtValue.zeros(type, shape: [5, 8, 0, 64])
            XCTAssertEqual(empty.shape, [5, 8, 0, 64])
            XCTAssertEqual(empty.elementCount, 0)
            XCTAssertEqual(try empty.floats(), [])
            XCTAssertEqual(empty.withUnsafeBytes { $0.count }, 0)
        }
        XCTAssertEqual(try InkOrtValue(floats: [Float](), shape: [0, 4]).floats(), [])
        XCTAssertEqual(try InkOrtValue(bools: [Bool](), shape: [0]).bools(), [])
    }

    func testWrongTypesAndShapesThrow() throws {
        let ints = try InkOrtValue(int64s: [1, 2], shape: [2])
        assertThrows(.typeMismatch(name: nil, expected: .float, actual: .int64), try ints.floats())
        assertThrows(.typeMismatch(name: nil, expected: .bool, actual: .int64), try ints.bools())
        XCTAssertThrowsError(try InkOrtValue(floats: [1, 2], shape: [3]))
        XCTAssertThrowsError(try InkOrtValue.zeros(.float, shape: [-1]))
        XCTAssertThrowsError(try InkOrtValue.zeros(.float, shape: [.max, 2]))
        XCTAssertThrowsError(try InkOrtValue.zeros(.string, shape: [1]))
        XCTAssertThrowsError(try InkOrtValue(wrapping: InkOrtBuffer(byteCount: 8), elementType: .float, shape: [3]))
        XCTAssertThrowsError(
            try InkOrtValue(wrapping: InkOrtBuffer(byteCount: 8), byteOffset: 1, elementType: .float, shape: [1]))
    }

    func testWrappedBufferIsRetainedAndReleased() throws {
        weak var weakBuffer: InkOrtBuffer?
        var value: InkOrtValue?
        try autoreleasepool {
            let buffer = InkOrtBuffer(elementType: .float, count: 4)
            weakBuffer = buffer
            value = try InkOrtValue(wrapping: buffer, elementType: .float, shape: [4])
        }
        XCTAssertNotNil(weakBuffer)
        XCTAssertEqual(try value?.floats(), [0, 0, 0, 0])
        value = nil
        XCTAssertNil(weakBuffer)
    }

    // MARK: Sessions

    func testMetadata() throws {
        let session = try session("fp16_cache")
        XCTAssertEqual(session.inputs, [
            InkOrtTensorInfo(name: "past", elementType: .float16,
                             shape: [.symbolic("batch"), .fixed(2), .symbolic("past_len"), .fixed(4)]),
            InkOrtTensorInfo(name: "step", elementType: .float,
                             shape: [.symbolic("batch"), .fixed(2), .symbolic("new_len"), .fixed(4)]),
        ])
        XCTAssertEqual(session.outputs.map(\.name), ["present", "total"])
        XCTAssertEqual(session.outputs[1].shape, [])
    }

    func testBoolInput() throws {
        let outputs = try session("bool_mask").run(
            inputs: ["x": InkOrtValue(floats: [1, 2, 3, 4], shape: [2, 2]),
                     "mask": InkOrtValue(bools: [true, false, false, true], shape: [2, 2])],
            outputs: ["inverted", "y"])
        XCTAssertEqual(try outputs[0].bools(), [false, true, true, false])
        XCTAssertEqual(try outputs[1].floats(), [1, 0, 0, 4])
    }

    func testFloat16CacheGrowsFromEmptyByFeedingOutputsBack() throws {
        let session = try session("fp16_cache")
        var cache = try InkOrtValue.zeros(.float16, shape: [3, 2, 0, 4])
        for step in 1...20 {
            let new = try InkOrtValue(floats: [Float](repeating: Float(step), count: 24), shape: [3, 2, 1, 4])
            let outputs = try session.run(inputs: ["past": cache, "step": new], outputs: ["present", "total"])
            cache = outputs[0]
            XCTAssertEqual(cache.shape, [3, 2, step, 4])
            XCTAssertEqual(cache.elementType, .float16)
            XCTAssertEqual(try outputs[1].floats(), [Float(24 * step * (step + 1) / 2)])
        }
        XCTAssertEqual(Array(try cache.floats()[0..<80]), (1...20).flatMap { [Float](repeating: Float($0), count: 4) })
    }

    func testOutputsOutliveTheirSession() throws {
        var session: InkOrtSession? = try session("fp16_cache")
        let outputs = try XCTUnwrap(session).run(
            inputs: ["past": .zeros(.float16, shape: [1, 2, 0, 4]),
                     "step": InkOrtValue(floats: [Float](repeating: 2, count: 8), shape: [1, 2, 1, 4])],
            outputs: ["present"])
        session = nil
        XCTAssertEqual(try outputs[0].floats(), [Float](repeating: 2, count: 8))
    }

    func testCallerBufferIsReusedWithoutCopying() throws {
        let session = try session("bool_mask")
        let buffer = InkOrtBuffer(elementType: .float, count: 8)
        let x = try InkOrtValue(wrapping: buffer, elementType: .float, shape: [1, 4])
        let mask = try InkOrtValue(bools: [true, true, false, true], shape: [1, 4])
        XCTAssertEqual(x.withUnsafeBytes { $0.baseAddress }, buffer.withUnsafeMutableBytes { UnsafeRawPointer($0.baseAddress!) })
        for round in 1...3 {
            buffer.withUnsafeMutableBytes { raw in
                let floats = raw.bindMemory(to: Float.self)
                for i in 0..<4 { floats[i] = Float(round * 10 + i) }
            }
            let y = try session.run(inputs: ["x": x, "mask": mask], outputs: ["y"])[0]
            let base = Float(round * 10)
            XCTAssertEqual(try y.floats(), [base, base + 1, 0, base + 3])
        }
    }

    func testRunIntoPreallocatedOutputs() throws {
        let session = try session("bool_mask")
        let buffer = InkOrtBuffer(elementType: .float, count: 2)
        let y = try InkOrtValue(wrapping: buffer, elementType: .float, shape: [1, 2])
        let mask = try InkOrtValue(bools: [true, false], shape: [1, 2])
        for value in [Float(5), 6] {
            let x = try InkOrtValue(floats: [value, value], shape: [1, 2])
            try session.run(inputs: ["x": x, "mask": mask], into: ["y": y])
            XCTAssertEqual(buffer.withUnsafeMutableBytes { Array($0.bindMemory(to: Float.self)) }, [value, 0])
        }
        let inputs = try ["x": InkOrtValue(floats: [1, 2], shape: [1, 2]), "mask": mask]
        XCTAssertThrowsError(try session.run(inputs: inputs, into: ["y": .zeros(.float, shape: [1, 3])]))
        assertThrows(.typeMismatch(name: "y", expected: .float, actual: .float16),
                     try session.run(inputs: inputs, into: ["y": .zeros(.float16, shape: [1, 2])]))
        XCTAssertThrowsError(try session.run(inputs: ["x": y, "mask": mask], into: ["y": y]))
    }

    func testBadInputsThrow() throws {
        let session = try session("bool_mask")
        let x = try InkOrtValue(floats: [1], shape: [1, 1])
        let mask = try InkOrtValue(bools: [true], shape: [1, 1])
        assertThrows(.typeMismatch(name: "mask", expected: .bool, actual: .float),
                     try session.run(inputs: ["x": x, "mask": x], outputs: ["y"]))
        assertThrows(.missingInput("mask"), try session.run(inputs: ["x": x], outputs: ["y"]))
        assertThrows(.unknownInput("z"), try session.run(inputs: ["x": x, "mask": mask, "z": x], outputs: ["y"]))
        assertThrows(.unknownOutput("z"), try session.run(inputs: ["x": x, "mask": mask], outputs: ["z"]))
        // Wrong rank: rejected by ONNX Runtime itself.
        XCTAssertThrowsError(try session.run(inputs: ["x": .zeros(.float, shape: [1]), "mask": mask], outputs: ["y"])) {
            guard case InkOrtError.runtime(code: .invalidArgument, _) = $0 else { return XCTFail("\($0)") }
        }
    }

    func testMissingFileThrows() {
        XCTAssertThrowsError(try InkOrtSession(modelPath: "/nonexistent.onnx")) {
            guard case InkOrtError.runtime(code: .noSuchFile, _) = $0 else { return XCTFail("\($0)") }
        }
        XCTAssertThrowsError(try InkOrtSession(mappingModelPath: "/nonexistent.onnx"))
    }

    func testSessionOptions() throws {
        var options = InkOrtSessionOptions()
        options.graphOptimization = .none
        options.intraOpThreads = 1
        options.allowSpinning = false
        options.useMemoryPattern = false
        options.useCpuArena = false
        options.logLevel = .error
        options.configEntries = ["session.use_ort_model_bytes_directly": "1"]
        options.freeDimensionOverrides = ["batch": 1]
        options.recordGraphAssignment = true
        let session = try InkOrtSession(mappingModelPath: fixture("bool_mask"), options: options)
        XCTAssertEqual(session.inputs[0].shape, [.fixed(1), .symbolic("len")])
        let assignment = try session.graphAssignment()
        XCTAssertEqual(Set(assignment.map(\.provider)), ["CPUExecutionProvider"])
        XCTAssertEqual(assignment.flatMap(\.operatorTypes).sorted(), ["Not", "Where"])
        XCTAssertEqual(try session.run(inputs: ["x": InkOrtValue(floats: [3], shape: [1, 1]), "mask": InkOrtValue(bools: [true], shape: [1, 1])],
                                       outputs: ["y"])[0].floats(), [3])
        XCTAssertThrowsError(try self.session("bool_mask").graphAssignment(), "needs recordGraphAssignment")
    }

    func testCoreMLErrorsSurface() throws {
        var options = InkOrtSessionOptions()
        options.coreML = InkOrtCoreMLOptions(["ModelFormat": "NoSuchFormat"])
        XCTAssertThrowsError(try session("bool_mask", options)) {
            guard case InkOrtError.coreML = $0 else { return XCTFail("\($0)") }
        }
        options.coreML = InkOrtCoreMLOptions(["NoSuchOption": "1"])
        XCTAssertThrowsError(try session("bool_mask", options)) {
            guard case InkOrtError.coreML = $0 else { return XCTFail("\($0)") }
        }
    }

    // MARK: Cancellation

    func testTerminateStopsARunFromAnotherThread() throws {
        let session = try session("long_loop")
        let inputs = try ["iterations": InkOrtValue(int64s: [Int64.max], shape: []), "x": InkOrtValue.zeros(.float, shape: [256])]
        let options = try InkOrtRunOptions()
        DispatchQueue.global().asyncAfter(deadline: .now() + 0.2) { options.terminate() }
        let start = Date()
        assertThrows(.cancelled, try session.run(inputs: inputs, outputs: ["y"], runOptions: options))
        let elapsed = Date().timeIntervalSince(start)
        XCTAssertGreaterThan(elapsed, 0.15, "the run must have been in flight")
        XCTAssertLessThan(elapsed, 5)

        // Terminated options stay terminated until reset; the session itself is unaffected.
        var short = inputs
        short["iterations"] = try InkOrtValue(int64s: [2], shape: [])
        assertThrows(.cancelled, try session.run(inputs: short, outputs: ["y"], runOptions: options))
        try options.reset()
        let y = try session.run(inputs: short, outputs: ["y"], runOptions: options)[0].floats()
        XCTAssertEqual(y[0], cos(Float(1)), accuracy: 1e-5)
    }

    // MARK: Coexistence and ownership

    func testRepeatedUseDoesNotLeak() throws {
        let session = try session("fp16_cache")
        func cycle() throws {
            // 4 MB in and out per pass
            let past = try InkOrtValue.zeros(.float16, shape: [1, 2, 262_144, 4])
            let step = try InkOrtValue.zeros(.float, shape: [1, 2, 1, 4])
            _ = try session.run(inputs: ["past": past, "step": step], outputs: ["present"])
            _ = try? session.run(inputs: ["past": step, "step": step], outputs: ["present"])
        }
        for _ in 0..<10 { try cycle() }
        let before = MemoryMonitor.physicalFootprintMB()
        for _ in 0..<200 { try cycle() }
        XCTAssertLessThan(MemoryMonitor.physicalFootprintMB() - before, 40)
    }
}
