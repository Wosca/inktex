import OnnxRuntimeBindings
import XCTest
@testable import InkTeX

/// The v1/v2 engine uses OnnxRuntimeBindings; it has to work next to the C API layer in one process.
final class LegacyBindingsTests: XCTestCase {
    func testBothLayersShareOneRuntime() throws {
        let folder = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "Fixtures", withExtension: nil))
        let path = folder.appendingPathComponent("long_loop.onnx").path
        let new = try InkOrtSession(modelPath: path)
        let legacy = try ORTSession(env: ORTEnv(loggingLevel: .warning), modelPath: path, sessionOptions: nil)

        var iterations: Int64 = 3
        var x: Float = 0.5
        let legacyOutputs = try legacy.run(
            withInputs: [
                "iterations": ORTValue(tensorData: NSMutableData(bytes: &iterations, length: 8), elementType: .int64, shape: []),
                "x": ORTValue(tensorData: NSMutableData(bytes: &x, length: 4), elementType: .float, shape: [1]),
            ],
            outputNames: ["y"], runOptions: nil)
        let data = try XCTUnwrap(legacyOutputs["y"]).tensorData() as Data
        let newOutputs = try new.run(
            inputs: ["iterations": InkOrtValue(int64s: [3], shape: []), "x": InkOrtValue(floats: [0.5], shape: [1])], outputs: ["y"])
        XCTAssertEqual(data.withUnsafeBytes { $0.load(as: Float.self) }, try newOutputs[0].floats()[0])
        XCTAssertEqual(ORTVersion(), "1.24.2")
    }
}
