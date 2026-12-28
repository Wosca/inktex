import InkTeXCAS
import XCTest
@testable import InkTeX

/// A page model that answers with the given groups, as far as it is shown their strokes.
private final class GivenGroups: PageAnalyzing, @unchecked Sendable {
    let groups: [(kind: PageObjectKind, strokes: [RawStroke])]
    var relations: [PageAnalysis.Relation] = []
    init(_ groups: [(kind: PageObjectKind, strokes: [RawStroke])]) { self.groups = groups }

    func analyze(_ strokes: [RawStroke]) async throws -> PageAnalysis {
        let found = groups.map { group in PageAnalysis.Group(strokes: strokes.indices.filter { group.strokes.contains(strokes[$0]) }, kind: group.kind) }
        let kept = found.indices.filter { !found[$0].strokes.isEmpty }
        return PageAnalysis(groups: kept.map { found[$0] }, relations: relations.compactMap { relation in
            guard let from = kept.firstIndex(of: relation.from), let to = kept.firstIndex(of: relation.to) else { return nil }
            return .init(from: from, to: to, kind: relation.kind)
        })
    }
}

/// Dots that a resting Pencil leaves, and dots that are maths.
final class StrayDotTests: XCTestCase {
    /// Two characters, 60 high and 20 apart, with the upper left corner of the first at `(x, y)`.
    private func line(_ x: Double, _ y: Double) -> [RawStroke] {
        [stroke([(x, y), (x + 30, y + 60)]), stroke([(x + 50, y), (x + 80, y + 60)])]
    }

    private func dot(_ x: Double, _ y: Double) -> RawStroke { stroke([(x, y), (x + 1.5, y + 1)]) }

    /// The strokes of each object, after the page model grouped them as given.
    private func objects(_ strokes: [RawStroke], _ groups: [[Int]], kind: PageObjectKind = .equation) async throws -> [[RawStroke]] {
        try await page(strokes, groups.map { (kind, $0) }).objects.map(\.strokes)
    }

    private func page(_ strokes: [RawStroke], _ groups: [(PageObjectKind, [Int])], _ relations: [PageAnalysis.Relation] = []) async throws -> PageContent {
        let model = GivenGroups(groups.map { ($0.0, $0.1.map { strokes[$0] }) })
        model.relations = relations
        return PageContent(try await StrayDots(strokes).analyze(with: model), strokes: strokes)
    }

    func testAStrayDotIsNoLine() async throws {
        let first = line(100, 100), second = line(100, 200)
        for place in [(300.0, 130.0), (40, 130), (140, 330), (600, 500), (82, 130)] {
            let page = first + second + [dot(place.0, place.1)]
            var found = try await objects(page, [[0, 1], [2, 3], [4]])
            XCTAssertEqual(found, [first, second], "\(place)")
            // The page model may also add it to a line from afar.
            found = try await objects(page, [[0, 1], [2, 3, 4]])
            XCTAssertEqual(found, [first, second], "\(place)")
        }
        var found = try await objects(first + [dot(300, 130), dot(302, 131)], [[0, 1], [2, 3]])
        XCTAssertEqual(found, [first])
        found = try await objects([dot(300, 130)], [[0]])
        XCTAssertEqual(found, [])
    }

    func testADotNextToInkStaysInItsLine() async throws {
        let ink = line(100, 100)
        let places = ["decimal point": (140.0, 159.0), "times": (140, 130), "over a letter": (115, 88), "full stop": (190, 159),
                      "before a digit": (92, 159), "on the ink": (115, 130)]
        for (name, place) in places {
            let page = ink + [dot(place.0, place.1)]
            var found = try await objects(page, [[0, 1, 2]])
            XCTAssertEqual(found, [page], name)
            // Added later, it often comes alone from the page model.
            found = try await objects(page, [[0, 1], [2]])
            XCTAssertEqual(found, [page], name)
        }
        // Between factors that stand far apart.
        let wide = [line(100, 100)[0], line(200, 100)[0], dot(165, 130)]
        let found = try await objects(wide, [[0, 1], [2]])
        XCTAssertEqual(found, [wide])
    }

    func testADotGoesToTheLineItStandsNextTo() async throws {
        let first = line(100, 100), second = line(100, 200), stop = dot(190, 159)
        let found = try await objects(first + second + [stop], [[0, 1], [2, 3, 4]])
        XCTAssertEqual(found, [first + [stop], second])
    }

    func testWhatIsNoStrayDotStays() async throws {
        let ink = line(100, 100), minus = [stroke([(300, 130), (312, 130)])]
        var found = try await objects(ink + minus, [[0, 1], [2]])
        XCTAssertEqual(found, [ink, minus])
        let andSoOn = [dot(230, 158), dot(245, 158), dot(260, 158)]
        found = try await objects(ink + andSoOn, [[0, 1, 2, 3, 4]])
        XCTAssertEqual(found, [ink + andSoOn])
        found = try await objects(ink + andSoOn, [[0, 1], [2, 3, 4]])
        XCTAssertEqual(found, [ink, andSoOn])
        // A point in a graph.
        let graph = [stroke([(100, 200), (300, 200)]), stroke([(200, 100), (200, 300)]), dot(260, 140)]
        found = try await objects(graph, [[0, 1], [2]], kind: .drawing)
        XCTAssertEqual(found, [graph])
    }

    func testRelationsFollowTheirObjects() async throws {
        let content = try await page(
            line(100, 100) + [dot(82, 180)] + line(100, 200), [(.equation, [0, 1]), (.equation, [2]), (.equation, [3, 4])],
            [.init(from: 0, to: 1, kind: .nextStep), .init(from: 1, to: 2, kind: .nextStep), .init(from: 0, to: 2, kind: .nextStep)])
        XCTAssertEqual(content.objects.count, 2)
        XCTAssertEqual(content.relations, [.init(from: 0, to: 1, kind: .nextStep)])
    }

    /// The dot used to stand between two steps, and the slip below it lost its mark.
    func testAStrayDotDoesNotHideASlip() async throws {
        let strokes = line(100, 100) + [dot(260, 180)] + line(100, 200)
        var content = try await page(strokes, [(.equation, [0, 1]), (.equation, [2]), (.equation, [3, 4])])
        XCTAssertEqual(content.objects.count, 2)
        content.objects[0].edit = "2(x+3)=14"
        content.objects[1].edit = "2x+3=14"
        XCTAssertEqual(PageReview(content).marks[content.objects[1].id]?.level, .wrong)
    }

    // MARK: Real models

    /// Somebody writes 11 and then makes it 1.1.
    func testADecimalPointAddedLaterIsRead() async throws {
        let engine = try PageCoordinatorEngine(folder: PageFixtures.coordinatorFolder())
        let queue = DispatchQueue(label: "test.dots"), bundle = try XCTUnwrap(DevModels.bundles().first { $0.manifest.quantization?.contains("16") == true })
        let reader = try queue.sync { try EquationReaderV3(bundle: bundle, v3: XCTUnwrap(bundle.v3), queue: queue) }
        let ink = try PageFixtures.demo("notebook-exercises").rawStrokes
        let line = PageContent(try await engine.analyze(ink), strokes: ink).equations[2].strokes
        let ones = line.suffix(2).map { [$0].bounds }, end = try XCTUnwrap(ink.last?.points.last?.timeMs)
        let point = RawStroke(points: [0, 1].map { .init(x: (ones[0].maxX + ones[1].minX) / 2 + $0, y: ones[0].maxY - 2 + $0, timeMs: end + 900 + $0 * 30) })
        let page = ink + [point], found = PageContent(try await StrayDots(page).analyze(with: engine), strokes: page)
        let whole = try XCTUnwrap(found.equations.first { $0.strokes.contains(point) })
        XCTAssertEqual(whole.strokes, line + [point])
        let reading = try await reader.readRefined(whole.strokes)
        print("DOT added later: \(reading.latex), \(reading.confidence), also \(reading.alternatives)")
        XCTAssertEqual(reading.latex, "2x=1.1")
        reader.close()
    }

    /// Dots on a real page, with the page model and the reader. Skipped unless `INKTEX_DEV_MODELS` is set.
    func testDotsOnARealPage() async throws {
        let engine = try PageCoordinatorEngine(folder: PageFixtures.coordinatorFolder())
        let ink = try PageFixtures.demo("notebook-exercises").rawStrokes
        let lines = PageContent(try await StrayDots(ink).analyze(with: engine), strokes: ink).equations.map(\.strokes)
        XCTAssertEqual(lines.count, 11)
        let end = try XCTUnwrap(ink.last?.points.last?.timeMs)
        for line in lines {
            let box = line.bounds, letter = [line[line.count / 2]].bounds
            func late(_ x: Double, _ y: Double) -> RawStroke {
                RawStroke(points: [.init(x: x, y: y, timeMs: end + 900), .init(x: x + 1.2, y: y + 0.8, timeMs: end + 930)])
            }
            for stray in [late(box.minX - 40, box.midY), late(box.maxX + 60, box.midY), late(1150, 890)] {
                let page = ink + [stray]
                let found = PageContent(try await StrayDots(page).analyze(with: engine), strokes: page).equations
                XCTAssertEqual(found.map(\.strokes), lines, "\(stray.points[0]) \(box)")
            }
            for near in [late(letter.midX, letter.midY), late(box.maxX + 8, box.maxY - 2)] {
                let page = ink + [near], found = PageContent(try await StrayDots(page).analyze(with: engine), strokes: page).equations
                XCTAssertEqual(found.count, lines.count)
                XCTAssertTrue(found.contains { $0.strokes.contains(near) && $0.strokes.count > 1 }, "\(near.points[0]) \(box)")
            }
        }
    }
}
