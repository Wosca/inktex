import XCTest
@testable import InkTeX

final class RecognizerBundleTests: XCTestCase {
    private var folder: URL!

    override func setUp() {
        folder = FileManager.default.temporaryDirectory.appendingPathComponent("bundle-\(UUID().uuidString)")
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: folder)
        try? FileManager.default.removeItem(at: ModelBundleLocator.importedModelsDirectory.appendingPathComponent(folder.lastPathComponent))
    }

    private func locate() -> LocatedModelBundle? { ModelBundleLocator.validateBundle(at: folder, sourceDescription: "test") }

    func testManifest() throws {
        try TestManifest.writeBundle(to: folder)
        let bundle = try XCTUnwrap(locate()), v3 = try XCTUnwrap(bundle.v3)
        XCTAssertFalse(bundle.isV2)
        XCTAssertEqual(bundle.displayTitle, "InkTeX v4-Mini")
        XCTAssertEqual(bundle.manifest.quantization, "fp16")
        XCTAssertEqual(bundle.manifest.resolvedBosR2LId, 2)
        XCTAssertEqual(v3.manifest.source.lmCheckpoint?.sha256, "bb")
        XCTAssertEqual(v3.url(.decoderStep)?.lastPathComponent, "decoder_step_fp16.onnx")
    }

    func testPrecisionChoiceAndMissingFiles() throws {
        try TestManifest.writeBundle(to: folder, precisions: ["fp32", "int8", "fp16"])
        XCTAssertEqual(locate()?.v3?.precision, .fp16)
        try FileManager.default.removeItem(at: folder.appendingPathComponent("encoder_fp16.onnx"))
        XCTAssertEqual(locate()?.v3?.precision, .int8)
        // A truncated file does not count.
        try Data([1]).write(to: folder.appendingPathComponent("decoder_step_int8.onnx"))
        XCTAssertEqual(locate()?.v3?.precision, .fp32)
        try FileManager.default.removeItem(at: folder.appendingPathComponent("lm_fp32.onnx"))
        XCTAssertNil(try XCTUnwrap(locate()?.v3).url(.lm), "the language model is optional")
        try FileManager.default.removeItem(at: folder.appendingPathComponent("decoder_step_fp32.onnx"))
        XCTAssertNil(locate())
    }

    func testAnOlderModelIsNeverUsedSilently() throws {
        try TestManifest.writeBundle(to: folder)
        let new = try XCTUnwrap(locate())
        // Without its description it counts as one of the older formats.
        let old = LocatedModelBundle(directory: folder.appendingPathComponent("old"), sourceDescription: "", manifest: new.manifest)
        func choose(_ installed: [LocatedModelBundle], _ preferred: String? = nil, name: String? = nil, acceptsOlder: Bool = false) -> LocatedModelBundle? {
            InkTeXEngine.choose(installed, preferred: preferred, name: name, acceptsOlder: acceptsOlder)
        }
        XCTAssertNil(choose([old]))
        XCTAssertNil(choose([old], name: "old"), "chosen in an older version of the app")
        XCTAssertEqual(choose([old, new], name: "old"), new)
        XCTAssertEqual(choose([old, new], name: "old", acceptsOlder: true), old)
        XCTAssertEqual(choose([new, old], old.id), old, "picked just now")
    }

    func testImportCopiesEveryNamedFile() throws {
        try TestManifest.writeBundle(to: folder, precisions: ["fp16", "int8"])
        try Data([1]).write(to: folder.appendingPathComponent("unrelated.txt"))
        let installed = try ModelBundleLocator.importBundle(from: folder)
        let names = try FileManager.default.contentsOfDirectory(atPath: installed.directory.path)
        XCTAssertEqual(Set(names), [
            "manifest.json", "encoder_fp16.onnx", "decoder_step_fp16.onnx", "lm_fp16.onnx",
            "encoder_int8.onnx", "decoder_step_int8.onnx", "lm_int8.onnx",
        ])
        XCTAssertTrue(ModelBundleLocator.locateAll().contains(installed))
    }

    func testV4MiniFP16SortsFirst() throws {
        let models = ModelBundleLocator.importedModelsDirectory
        let names = ["base", "mini-int8", "mini-fp16"].map { "\(folder.lastPathComponent)-\($0)" }
        defer { names.forEach { try? FileManager.default.removeItem(at: models.appendingPathComponent($0)) } }
        try TestManifest.writeBundle(to: models.appendingPathComponent(names[0]), preset: "inktex_v3_base_170m")
        try TestManifest.writeBundle(to: models.appendingPathComponent(names[1]), precisions: ["int8"])
        try TestManifest.writeBundle(to: models.appendingPathComponent(names[2]))
        let found = ModelBundleLocator.locateAll().map(\.directory.lastPathComponent).filter(names.contains)
        XCTAssertEqual(found, [names[2], names[1], names[0]])
    }

    /// Expected strings follow `LatexTokenizerV3.decode`.
    func testTokenizer() throws {
        try TestManifest.writeBundle(to: folder)
        let tokenizer = LatexTokenizer(manifest: try XCTUnwrap(locate()).manifest)
        XCTAssertEqual(tokenizer.decode([1, 5, 6, 9, 7, 3, 6]), "\\alpha x^2")
        XCTAssertEqual(tokenizer.decode([8, 6, 0, 5, 7]), "\\{x\\alpha2")
        XCTAssertEqual(tokenizer.decode([5, 4, 999, 6]), "\\alpha<UNK>x")
        XCTAssertEqual(tokenizer.decode([]), "")
    }
}
