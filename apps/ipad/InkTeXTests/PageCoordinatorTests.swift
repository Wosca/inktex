import XCTest
@testable import InkTeX

/// Runs the real page coordinator. Skipped unless `INKTEX_DEV_MODELS` names a folder with its bundle.
/// Lines start with `PAGE`. Simulator timings say nothing about a real iPad.
final class PageCoordinatorTests: XCTestCase {
    private func engine() throws -> PageCoordinatorEngine { try PageCoordinatorEngine(folder: PageFixtures.coordinatorFolder()) }

    func testDemos() async throws {
        let engine = try engine()
        let notes = try await engine.analyze(PageFixtures.demo("relativity-notes").rawStrokes)
        XCTAssertEqual(notes.groups.map(\.kind), Array(repeating: .equation, count: 5))
        XCTAssertEqual(notes.relations, (0..<4).map { .init(from: $0, to: $0 + 1, kind: .nextStep) })

        let strokes = try PageFixtures.demo("integral-flowchart").rawStrokes
        let chart = try await engine.analyze(strokes)
        XCTAssertEqual(chart.groups.count, 16)
        XCTAssertEqual(chart.relations.count, 20)
        let kinds = Dictionary(grouping: chart.groups, by: \.kind).mapValues(\.count)
        XCTAssertEqual(kinds, [.box: 5, .equation: 5, .arrow: 4, .text: 2])
        // Each boxed equation is both enclosed by its box and its label; the page shows one of the two.
        XCTAssertEqual(PageContent(chart, strokes: strokes).relations.count, 15)
    }

    func testMatchesReference() async throws {
        let engine = try engine()
        for name in ["page_fixture", "page_fixture_notes"] {
            guard let fixture = try? PageFixtures.json(name) as? [String: Any] else {
                if name == "page_fixture" { throw XCTSkip("page_fixture.json is missing") }
                continue
            }
            let strokes = try XCTUnwrap(fixture["strokes"] as? [[[Double]]]).map { stroke($0.map { ($0[0], $0[1]) }) }
            let expected = try XCTUnwrap(fixture["outputs"] as? [String: Any])
            let result = try await engine.evaluate(strokes)

            XCTAssertEqual(result.groups, Grouping.numbered(try FixtureTensor(expected["groups"]).values.map { Int($0) }))
            for (key, values) in [("class_logits", result.classLogits), ("link_logits", result.linkLogits),
                                  ("states", result.states), ("relation_logits", result.relationLogits)] {
                let difference = maxDifference(values, try FixtureTensor(expected[key]))
                print("PAGE \(name) \(key): max difference \(difference)")
                // The reference may come from the FP32 graphs, which differ from FP16 by up to 0.04.
                XCTAssertLessThan(difference, 0.1, "\(name) \(key)")
            }
            let relations = try XCTUnwrap(expected["relations"] as? [[Int]])
            let found = result.analysis.relations.map { [$0.from, $0.to, PageRelationKind.allCases.firstIndex(of: $0.kind)!] }
            XCTAssertEqual(Set(found), Set(relations))
        }
    }

    func testSmallPages() async throws {
        let engine = try engine()
        let nothing = try await engine.analyze([])
        XCTAssertEqual(nothing, PageAnalysis())
        let dot = try await engine.analyze([stroke([(5, 5)])])
        XCTAssertEqual(dot.groups.map(\.strokes), [[0]])
        XCTAssertEqual(dot.relations, [])
        let two = try await engine.analyze([boxStroke(0, 0), boxStroke(900, 900)])
        XCTAssertEqual(two.groups.flatMap(\.strokes), [0, 1])
    }

    func testRefusesHugePages() async throws {
        let engine = try engine()
        do {
            _ = try await engine.analyze(Array(repeating: boxStroke(0, 0), count: PageCoordinatorEngine.maxStrokes + 1))
            XCTFail("Expected an error")
        } catch let error as PageCoordinatorError {
            XCTAssertEqual(error, .tooManyStrokes(PageCoordinatorEngine.maxStrokes + 1, limit: PageCoordinatorEngine.maxStrokes))
        }
    }

    func testCancellationStopsTheRun() async throws {
        let engine = try engine(), strokes = try PageFixtures.demo("integral-flowchart").rawStrokes
        let task = Task { try await engine.analyze(strokes) }
        try await Task.sleep(for: .milliseconds(30))
        task.cancel()
        let start = ContinuousClock.now
        do {
            _ = try await task.value
            XCTFail("Expected a cancellation")
        } catch is CancellationError {}
        print("PAGE cancelled after \(ContinuousClock.now - start)")
        let again = try await engine.analyze(strokes)
        XCTAssertEqual(again.groups.count, 16)
    }

    /// One pass on the flowchart after a warm-up pass.
    func testTiming() async throws {
        let engine = try engine(), strokes = try PageFixtures.demo("integral-flowchart").rawStrokes
        _ = try await engine.analyze(strokes)
        print("PAGE \(strokes.count) strokes: \(try await engine.analyze(strokes).timings)")
    }
}
