import XCTest
@testable import InkTeX

final class PreprocessParityTests: XCTestCase {
    private var worst: Float = 0

    private func check(_ name: String, _ strokes: [RawStroke], _ expected: Fixture.Ink) throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: folder) }
        try TestManifest.writeBundle(to: folder)
        let bundle = try XCTUnwrap(ModelBundleLocator.validateBundle(at: folder, sourceDescription: ""))
        let ink = InkPreprocessorV2.chunkInk(strokes: strokes, config: bundle.manifest.preprocessing)
        XCTAssertEqual(ink.validChunks, expected.valid_chunks, name)
        XCTAssertEqual(ink.bucket, expected.bucket, name)
        XCTAssertEqual(ink.coarsened, expected.coarsened, name)
        XCTAssertEqual(ink.glyphScale, expected.glyph_scale, name)
        XCTAssertEqual(ink.chunkMask, expected.chunk_mask.elements(UInt8.self), name)
        XCTAssertEqual(ink.chunkPointMask, expected.chunk_point_mask.elements(UInt8.self), name)
        for (values, tensor) in [(ink.chunkPoints, expected.chunk_points), (ink.chunkMeta, expected.chunk_meta)] {
            let reference = tensor.elements(Float.self)
            guard values.count == reference.count else { return XCTFail(name) }
            let error = zip(values, reference).map { abs($0 - $1) }.max() ?? 0
            worst = max(worst, error)
            // sin, cos and log1p come from different maths libraries, so the last bit may differ.
            XCTAssertLessThanOrEqual(error, 1e-6, name)
        }
    }

    func testExpressions() throws {
        for item in try Fixture.load(Fixture.Recognizer.self, "recognizer_fixtures").expressions {
            try check(item.id, item.rawStrokes, item.ink)
        }
        print("V3 ink features: largest difference \(worst)")
    }

    func testSyntheticCases() throws {
        let cases = try Fixture.load(Fixture.RasterCases.self, "raster_cases").cases.filter { $0.ink != nil }
        if cases.isEmpty { throw XCTSkip("raster_cases.json has no ink features") }
        for item in cases { try check(item.id, item.rawStrokes, XCTUnwrap(item.ink)) }
        print("V3 ink cases: \(cases.count), largest difference \(worst)")
    }
}
