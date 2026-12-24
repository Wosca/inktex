import XCTest
@testable import InkTeX

final class PageLayoutTests: XCTestCase {
    private let page = CGSize(width: 800, height: 600), size = CGSize(width: 120, height: 36)

    private func place(_ objects: [PageObject], in page: CGSize? = nil) -> [UInt64: CGRect] {
        let items = objects.filter { $0.kind == .equation }.map { ChipLayout.Item(id: $0.id, equation: $0.bounds, size: size) }
        return ChipLayout.place(items, around: objects, in: page ?? self.page)
    }

    func testGoesBelowWhenThereIsRoom() throws {
        let equation = PageObject(kind: .equation, strokes: [boxStroke(100, 100, 200, 50)])
        let frame = try XCTUnwrap(place([equation])[equation.id])
        XCTAssertEqual(frame, CGRect(x: 100, y: 160, width: 120, height: 36))
    }

    func testAvoidsInkAndOtherChips() {
        // Lines so close together that nothing fits between them.
        let equations = (0..<6).map { PageObject(kind: .equation, strokes: [boxStroke(60, 40 + Double($0) * 60, 300, 48)]) }
        let frames = place(equations)
        XCTAssertEqual(frames.count, 6)
        for (id, frame) in frames {
            XCTAssertTrue(CGRect(origin: .zero, size: page).contains(frame))
            XCTAssertFalse(equations.contains { $0.bounds.intersects(frame) })
            XCTAssertFalse(frames.contains { $0.key != id && $0.value.intersects(frame) })
        }
    }

    func testUsesFreeSpaceInsideABox() throws {
        let box = PageObject(kind: .box, strokes: [boxStroke(50, 50, 400, 200)])
        let equation = PageObject(kind: .equation, strokes: [boxStroke(100, 80, 200, 50)])
        let frame = try XCTUnwrap(place([box, equation])[equation.id])
        XCTAssertTrue(box.bounds.contains(frame))
    }

    func testStaysOnACrowdedOrTinyPage() throws {
        let equation = PageObject(kind: .equation, strokes: [boxStroke(0, 0, 800, 600)])
        XCTAssertTrue(CGRect(origin: .zero, size: page).contains(try XCTUnwrap(place([equation])[equation.id])))
        XCTAssertNotNil(place([equation], in: CGSize(width: 40, height: 20))[equation.id])
        XCTAssertTrue(place([equation], in: .zero).isEmpty)
    }

    func testLinksFollowTheDirectionOfADrawnArrow() throws {
        let objects = [
            PageObject(kind: .box, strokes: [boxStroke(0, 0, 100, 60)]), PageObject(kind: .box, strokes: [boxStroke(0, 200, 100, 60)]),
            PageObject(kind: .arrow, strokes: [stroke([(50, 90), (50, 170)])]),
        ]
        let source = try XCTUnwrap(PageLink.line(.init(from: 2, to: 0, kind: .pointsFrom), objects))
        XCTAssertEqual(source.start.y, 68)
        XCTAssertEqual(source.end, CGPoint(x: 50, y: 90))
        let target = try XCTUnwrap(PageLink.line(.init(from: 2, to: 1, kind: .pointsTo), objects))
        XCTAssertEqual(target.start, CGPoint(x: 50, y: 170))
        XCTAssertEqual(target.end.y, 192)
    }

    func testLinkFromABoxPointsInwards() throws {
        let objects = [PageObject(kind: .box, strokes: [boxStroke(0, 0, 300, 300)]), PageObject(kind: .equation, strokes: [boxStroke(100, 40)])]
        let line = try XCTUnwrap(PageLink.line(.init(from: 0, to: 1, kind: .encloses), objects))
        XCTAssertEqual(line.start, CGPoint(x: 120, y: -8))
        XCTAssertEqual(line.end, CGPoint(x: 120, y: 32))
    }
}
