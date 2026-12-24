import XCTest
@testable import InkTeX

final class RasterParityTests: XCTestCase {
    private func check(_ name: String, _ strokes: [RawStroke], _ expected: Fixture.Raster, _ rasterizer: StripRasterizerV3) {
        let strip = rasterizer.render(strokes)
        XCTAssertEqual(strip.width, expected.bucket_width, name)
        XCTAssertEqual(strip.imageWidth, expected.image_width, name)
        XCTAssertEqual(strip.scale, expected.scale, name)
        XCTAssertEqual([2, strip.height, strip.width], expected.tensor.shape, name)
        let pixels = expected.tensor.elements(UInt8.self)
        guard strip.pixels.count == pixels.count else { return XCTFail(name) }
        let wrong = pixels.indices.filter { strip.pixels[$0] != pixels[$0] }
        XCTAssertTrue(wrong.isEmpty, "\(name): \(wrong.count) of \(pixels.count) pixels differ, first at \(wrong.first ?? 0)")
    }

    /// One rasteriser for all cases, so left-overs of the previous drawing would show.
    func testSyntheticCases() throws {
        let rasterizer = StripRasterizerV3(config: try TestManifest.manifest().vision)
        let cases = try Fixture.load(Fixture.RasterCases.self, "raster_cases").cases
        for item in cases { check(item.id, item.rawStrokes, try XCTUnwrap(item.raster), rasterizer) }
        print("V3 raster cases: \(cases.count)")
    }

    func testExpressions() throws {
        let rasterizer = StripRasterizerV3(config: try TestManifest.manifest().vision)
        for item in try Fixture.load(Fixture.Recognizer.self, "recognizer_fixtures").expressions {
            check(item.id, item.rawStrokes, item.raster, rasterizer)
        }
    }

    func testNoInkAndInvalidPoints() throws {
        let rasterizer = StripRasterizerV3(config: try TestManifest.manifest().vision)
        let empty = rasterizer.render([])
        XCTAssertEqual([empty.width, empty.imageWidth], [256, 24])
        XCTAssertFalse(empty.pixels.contains { $0 != 0 })

        let good = [RawStrokePoint(x: 0, y: 0, timeMs: nil), RawStrokePoint(x: 30, y: 30, timeMs: nil)]
        let bad = RawStrokePoint(x: .infinity, y: 3, timeMs: nil)
        let clean = rasterizer.render([RawStroke(points: good)])
        let dirty = rasterizer.render([RawStroke(points: [good[0], bad, good[1]]), RawStroke(points: [bad])])
        XCTAssertEqual(clean.pixels, dirty.pixels)
        XCTAssertTrue(clean.pixels.contains(255))
    }
}
