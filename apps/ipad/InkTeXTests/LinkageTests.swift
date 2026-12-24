import XCTest
@testable import InkTeX

final class LinkageTests: XCTestCase {
    func testMatchesReferenceCases() throws {
        let json = try PageFixtures.json("linkage_cases")
        let cases = try XCTUnwrap((json as? [[String: Any]]) ?? (json as? [String: Any])?["cases"] as? [[String: Any]])
        XCTAssertFalse(cases.isEmpty)
        for (index, item) in cases.enumerated() {
            func numbers(_ key: String) throws -> [Double] {
                if let rows = item[key] as? [[Double]] { return rows.flatMap { $0 } }
                return try item[key] as? [Double] ?? FixtureTensor(item[key]).values
            }
            let groups = Grouping.averageLinkage(
                count: try XCTUnwrap(item["n"] as? Int), links: try numbers("links").map { Int64($0) },
                probabilities: try numbers("prob"), threshold: try XCTUnwrap(item["threshold"] as? Double))
            XCTAssertEqual(Grouping.numbered(groups), Grouping.numbered(try numbers("groups").map { Int($0) }), "case \(index)")
        }
    }

    func testOneWrongLinkDoesNotJoinGroups() {
        // 0-1 and 2-3 belong together. 1-2 looks right on its own, but the other cross links disagree.
        let groups = Grouping.averageLinkage(
            count: 4, links: [0, 1, 2, 3, 1, 2, 0, 2, 0, 3, 1, 3], probabilities: [0.95, 0.95, 0.9, 0.1, 0.1, 0.1], threshold: 0.5)
        XCTAssertEqual(Grouping.numbered(groups), [0, 0, 1, 1])
    }

    func testTiesGoToTheEarlierStrokes() {
        // Both links score the same. Joining 0-1 first lowers the mean link to 2 below the threshold.
        let groups = Grouping.averageLinkage(
            count: 3, links: [0, 1, 0, 2, 1, 2], probabilities: [0.8, 0.1, 0.8], threshold: 0.5)
        XCTAssertEqual(Grouping.numbered(groups), [0, 0, 1])
    }

    func testThresholdIsExclusive() {
        XCTAssertEqual(Grouping.averageLinkage(count: 2, links: [0, 1], probabilities: [0.5], threshold: 0.5), [0, 1])
    }

    func testWithoutLinksEveryStrokeStaysAlone() {
        XCTAssertEqual(Grouping.averageLinkage(count: 0, links: [], probabilities: [], threshold: 0.5), [])
        XCTAssertEqual(Grouping.averageLinkage(count: 3, links: [], probabilities: [], threshold: 0.5), [0, 1, 2])
    }

    func testNumbersGroupsByFirstStroke() {
        XCTAssertEqual(Grouping.numbered([7, 2, 7, 0, 2]), [0, 1, 0, 2, 1])
    }

    func testClassIsTheBestSumOverTheGroup() {
        // One stroke is sure of class 1, two lean slightly towards class 0.
        let logits: [Float] = [0.1, 0, 0.1, 0, 0, 5, 3, 0]
        XCTAssertEqual(Grouping.classes(groups: [0, 0, 0, 1], logits: logits, classCount: 2), [1, 0])
    }

    func testStaysFastAt600Strokes() {
        var links: [Int64] = [], probabilities: [Double] = [], state: UInt64 = 1
        for i in 0..<600 {
            for j in i + 1..<min(i + 16, 600) {
                state = state &* 6364136223846793005 &+ 1442695040888963407
                links += [Int64(i), Int64(j)]
                probabilities.append(i / 12 == j / 12 ? 0.9 : Double(state >> 40) / Double(1 << 24) * 0.6)
            }
        }
        let start = ContinuousClock.now
        let groups = Grouping.averageLinkage(count: 600, links: links, probabilities: probabilities, threshold: 0.5)
        let time = ContinuousClock.now - start
        print("PAGE linkage 600 strokes, \(probabilities.count) links: \(time)")
        XCTAssertLessThan(Set(groups).count, 600)
        XCTAssertLessThan(time, .milliseconds(500))
    }
}
