import XCTest
@testable import InkTeX

final class PageFeatureTests: XCTestCase {
    private let settings = PageFixtures.settings

    func testMatchesReference() throws {
        for name in ["page_fixture", "page_fixture_notes"] {
            guard let fixture = try? PageFixtures.json(name) as? [String: Any] else {
                if name == "page_fixture" { throw XCTSkip("page_fixture.json is missing") }
                continue
            }
            let expected = try XCTUnwrap(fixture["features"] as? [String: Any])
            let strokes = try XCTUnwrap(fixture["strokes"] as? [[[Double]]]).map { stroke($0.map { ($0[0], $0[1]) }) }
            let features = PageFeatures(strokes: strokes, settings: settings)
            let image = PageImage(features: features, settings: settings)

            XCTAssertEqual(features.links.map(Double.init), try FixtureTensor(expected["links"]).values)
            XCTAssertEqual([image.height, image.width], expected["canvas"] as? [Int])
            XCTAssertEqual(Double(image.pixelsPerUnit), try XCTUnwrap(expected["px_per_unit_used"] as? Double), accuracy: 1e-4)
            for (key, values, tolerance) in [
                ("ink", features.ink, 2e-5), ("shape", features.shape, 2e-5), ("geom", features.geom, 1e-5),
                ("box", features.box, 2e-5), ("image", image.pixels, 5e-4), ("points", image.samplePoints, 1e-5),
            ] {
                let difference = maxDifference(values, try FixtureTensor(expected[key]))
                print("PAGE \(name) \(key): max difference \(difference)")
                XCTAssertLessThan(difference, tolerance, "\(name) \(key)")
            }
        }
    }

    func testDotsAndRepeatedPointsStayFinite() {
        let strokes = [stroke([(5, 5)]), stroke([(9, 9), (9, 9)]), stroke([(1, 1), (1, 1), (40, 30), (40, 30)])]
        let features = PageFeatures(strokes: strokes, settings: settings)
        for values in [features.ink, features.shape, features.geom, features.box] {
            XCTAssertTrue(values.allSatisfy(\.isFinite))
        }
        XCTAssertEqual(features.links, [0, 1, 0, 2, 1, 2])
        XCTAssertTrue(PageImage(features: features, settings: settings).pixels.allSatisfy { (0...1).contains($0) })
    }

    func testOneDotAlone() {
        let features = PageFeatures(strokes: [stroke([(5, 5)])], settings: settings)
        XCTAssertEqual(features.links, [])
        XCTAssertTrue(features.box.allSatisfy { abs($0 - 5) < 1e-5 })
    }

    func testResamplesAtEqualDistances() {
        var output: [Float] = []
        PageFeatures.resample(stroke([(0, 0), (1, 0), (1, 0), (4, 0)]), count: 5, into: &output)
        XCTAssertEqual(output, [0, 0, 1, 0, 2, 0, 3, 0, 4, 0])
    }

    func testWidePageGetsAWideCanvas() {
        let wide = (0..<60).map { boxStroke(Double($0) * 60, 0) }
        let image = PageImage(features: PageFeatures(strokes: wide, settings: settings), settings: settings)
        XCTAssertEqual([image.height, image.width], [448, 928])
    }

    func testFingerprintDependsOnGeometryAndOrderOnly() {
        let a = boxStroke(0, 0), b = boxStroke(50, 0)
        let timed = RawStroke(points: a.points.map { RawStrokePoint(x: $0.x, y: $0.y, timeMs: 7) })
        XCTAssertEqual([a, b].fingerprint, [timed, b].fingerprint)
        XCTAssertNotEqual([a, b].fingerprint, [b, a].fingerprint)
        XCTAssertNotEqual([a, b].fingerprint, [a].fingerprint)
        XCTAssertNotEqual([a].fingerprint, [boxStroke(0, 0.001)].fingerprint)
        XCTAssertNotEqual([stroke([(0, 0), (1, 1)])].fingerprint, [stroke([(0, 0)]), stroke([(1, 1)])].fingerprint)
    }
}
