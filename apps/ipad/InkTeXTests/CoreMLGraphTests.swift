import CoreML
import XCTest
@testable import InkTeX

/// `coreml_functions.zip` computes y = x * count + hidden and mask = hidden, for x of 2 x 3 x 5. The check values of
/// its function `wrong` are not what it computes, like on a processor that fails without an error.
final class CoreMLGraphTests: ShellTestCase {
    private let shape = [2, 3, 5]
    private var x: [Float] { (0..<30).map { Float($0) / 4 } }
    private let hidden = [true, false, false, true, false, true]

    private func graph(
        _ units: MLComputeUnits = .cpuOnly, usesCPU: Bool = true, maximumLoaded: Int = 3
    ) throws -> CoreMLGraph {
        let fixtures = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "Fixtures", withExtension: nil))
        let graph = try CoreMLGraph(
            archive: fixtures.appendingPathComponent("coreml_functions.zip"), fastUnits: units, usesCPU: usesCPU,
            maximumLoaded: maximumLoaded, cache: InkOrtModelCache(root: root.appendingPathComponent("cache")))
        guard let graph else { throw XCTSkip("needs iOS 18") }
        return graph
    }

    private func inputs() throws -> [String: InkOrtValue] {
        try [
            "x": InkOrtValue(floats: x, shape: shape), "count": InkOrtValue(int64s: [2], shape: [1]),
            "hidden": InkOrtValue(bools: hidden, shape: [2, 3]), "unknown": InkOrtValue(floats: [1], shape: [1]),
        ]
    }

    private var expected: [Float] { x.enumerated().map { $1 * 2 + (hidden[$0 / 5] ? 1 : 0) } }

    func testARightFunctionRuns() throws {
        let graph = try graph()
        let outputs = try XCTUnwrap(graph.run("right", inputs(), outputs: ["y", "mask"]))
        XCTAssertEqual(outputs["y"]?.shape, shape)
        XCTAssertEqual(try outputs["y"]?.floats(), expected)
        XCTAssertEqual(try outputs["mask"]?.converted(to: .bool).bools(), hidden)
        XCTAssertEqual(graph.loaded, ["right"])
        graph.releaseMemory()
        XCTAssertEqual(graph.loaded, [])
        XCTAssertNotNil(try graph.run("right", inputs(), outputs: ["y"]))
    }

    func testWrongValuesAndUnknownSizesAreLeftToTheCaller() throws {
        let graph = try graph()
        XCTAssertNil(try graph.run("wrong", inputs(), outputs: ["y"]))
        XCTAssertEqual(graph.loaded, [])
        XCTAssertNil(try graph.run("none", inputs(), outputs: ["y"]))
        XCTAssertNil(try graph.run("right", inputs(), outputs: ["none"]))
        XCTAssertNil(try graph.run("right", ["x": InkOrtValue(floats: [1], shape: [1])], outputs: ["y"]))
    }

    /// Whatever the processors of this device or simulator do, the caller gets right values or none.
    func testAFasterProcessorTakesOverOnlyIfItIsRight() throws {
        for units in [MLComputeUnits.cpuAndGPU, .cpuAndNeuralEngine] {
            let graph = try graph(units)
            for (name, answer) in [("right", expected), ("wrong", nil)] {
                let deadline = Date.now + 60
                while graph.isFast(name) == nil, .now < deadline {
                    XCTAssertEqual(try graph.run(name, inputs(), outputs: ["y"])?["y"]?.floats(), answer)
                    Thread.sleep(forTimeInterval: 0.05)
                }
                print("COREML \(name) on units \(units.rawValue): \(String(describing: graph.isFast(name)))")
                XCTAssertNotNil(graph.isFast(name))
                XCTAssertEqual(try graph.run(name, inputs(), outputs: ["y"])?["y"]?.floats(), answer)
            }
            XCTAssertEqual(graph.isFast("wrong"), false)
            XCTAssertEqual(graph.loaded, ["right"], "one processor is enough")
        }
    }

    func testOldSizesMakeRoomForNewOnes() throws {
        let graph = try graph(maximumLoaded: 1)
        for name in ["right", "right2", "right"] {
            XCTAssertEqual(try graph.run(name, inputs(), outputs: ["y"])?["y"]?.floats(), expected)
            XCTAssertEqual(graph.loaded, [name])
        }
    }

    func testADamagedCopyIsMadeAgain() throws {
        XCTAssertNotNil(try graph().run("right", inputs(), outputs: ["y"]))
        let copy = try XCTUnwrap(FileManager.default.contentsOfDirectory(
            at: root.appendingPathComponent("cache"), includingPropertiesForKeys: nil).first)
        try FileManager.default.removeItem(at: copy.appendingPathComponent("model.mlmodelc"))
        try FileManager.default.createDirectory(at: copy.appendingPathComponent("model.mlmodelc"), withIntermediateDirectories: false)
        XCTAssertNotNil(try graph().run("right", inputs(), outputs: ["y"]))
    }

    func testZerosNaNAndInfinityAreNotPlausible() throws {
        func isPlausible(_ values: [Float], _ shape: [Int]) throws -> Bool {
            try CoreMLGraph.isPlausible(InkOrtValue(floats: values, shape: shape, as: .float16))
        }
        XCTAssertTrue(try isPlausible([0, -65504], [1, 1, 2]))
        XCTAssertFalse(try isPlausible([0, 0], [1, 1, 2]))
        XCTAssertTrue(try isPlausible([0, 0], [1, 2]), "a mask that hides nothing")
        XCTAssertFalse(try isPlausible([1, .nan], [1, 2]))
        XCTAssertFalse(try isPlausible([1, -.infinity], [1, 2]))
    }

    func testCheckInputsMatchTheExporter() throws {
        let json = #"[{"type":"float32","shape":[2],"low":-1,"high":1},{"type":"float32","shape":[2,2],"ones_from":3}]"#
        let specs = try JSONDecoder().decode([CoreMLGraph.Check.Input].self, from: Data(json.utf8))
        for (value, expected) in zip(specs[0].values(), [0.2360679, -0.5278641] as [Float]) {
            XCTAssertEqual(value, expected, accuracy: 1e-6)
        }
        XCTAssertEqual(specs[1].values(), [0, 0, 0, 1])
    }

    func testWithoutTheCPUTheCallerBridgesTheWait() throws {
        let graph = try graph(.cpuAndNeuralEngine, usesCPU: false)
        XCTAssertNil(try graph.run("right", inputs(), outputs: ["y"]))
        let deadline = Date.now + 60
        while graph.isFast("right") == nil, .now < deadline {
            _ = try graph.run("right", inputs(), outputs: ["y"])
            Thread.sleep(forTimeInterval: 0.05)
        }
        let answer = try graph.run("right", inputs(), outputs: ["y"])?["y"]?.floats()
        XCTAssertEqual(answer, graph.isFast("right") == true ? expected : nil)
    }

    func testZerosAndNaNFailTheCheck() throws {
        let check = try JSONDecoder().decode(CoreMLGraph.Check.Output.self, from: Data(#"{"at":[0,2],"values":[3,4]}"#.utf8))
        XCTAssertEqual(CoreMLGraph.error([3, 9, 4], check), 0)
        XCTAssertEqual(CoreMLGraph.error([0, 0, 0], check), 1)
        XCTAssertEqual(CoreMLGraph.error([3, 0, .nan], check), .infinity)
        XCTAssertEqual(CoreMLGraph.error([3], check), .infinity)
    }
}
