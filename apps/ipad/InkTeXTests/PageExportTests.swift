import XCTest
@testable import InkTeX

final class PageExportTests: XCTestCase {
    private func object(_ kind: PageObjectKind, _ x: Double, _ y: Double, _ width: Double = 40, _ height: Double = 30,
                        latex: String? = nil) -> PageObject {
        var object = PageObject(kind: kind, strokes: [boxStroke(x, y, width, height)])
        object.greedy = latex.map { reading($0) }
        return object
    }

    func testEmptyPage() {
        XCTAssertEqual(PageExport.text(PageContent(), as: .latex), "")
        XCTAssertEqual(PageExport.text(PageContent(), as: .markdown), "")
    }

    func testReadsRowsFromTopToBottomAndLeftToRight() {
        let objects = [
            object(.equation, 200, 104), object(.equation, 0, 200), object(.equation, 0, 100), object(.equation, 0, 0),
        ]
        XCTAssertEqual(PageExport.readingOrder(objects), [3, 2, 0, 1])
    }

    func testTallDrawingDoesNotSwallowTheLinesBesideIt() {
        let objects = [object(.drawing, 300, 0, 100, 300), object(.equation, 0, 10), object(.equation, 0, 60), object(.equation, 0, 250)]
        XCTAssertEqual(PageExport.readingOrder(objects), [0, 1, 2, 3])
    }

    func testMarkdown() {
        let content = PageContent(objects: [
            object(.equation, 0, 100, latex: "b"), object(.equation, 0, 0, latex: "a\n\n+1"), object(.text, 100, 0),
            object(.equation, 0, 200), object(.drawing, 0, 300),
        ])
        XCTAssertEqual(PageExport.text(content, as: .markdown), """
        $$
        a
        +1
        $$

        [handwritten text]

        $$
        b
        $$

        [equation not read]

        Drawing 1: [drawing]

        """)
    }

    func testBoxesAndArrows() {
        let content = PageContent(
            objects: [
                object(.box, 0, 0, 100, 60), object(.equation, 20, 10, latex: "x"), object(.arrow, 40, 60, 10, 60),
                object(.box, 0, 120, 100, 60), object(.text, 20, 130), object(.text, 60, 80),
            ],
            relations: [
                .init(from: 0, to: 1, kind: .encloses), .init(from: 3, to: 4, kind: .encloses),
                .init(from: 2, to: 0, kind: .pointsFrom), .init(from: 2, to: 3, kind: .pointsTo),
                .init(from: 5, to: 2, kind: .labels),
            ])
        XCTAssertEqual(PageExport.text(content, as: .markdown), """
        **Box 1**

        $$
        x
        $$

        [handwritten text]

        **Box 2**

        [handwritten text]

        **Connections**

        - Box 1 ($x$) -> Box 2 ([handwritten text]) (label: [handwritten text])

        """)
        let latex = PageExport.text(content, as: .latex)
        XCTAssertTrue(latex.contains("\\paragraph{Box 1}\n\n\\[\nx\n\\]"), latex)
        XCTAssertTrue(latex.contains("\\item Box 1 ($x$) $\\rightarrow$ Box 2 (\\textit{[handwritten text]})"), latex)
        XCTAssertTrue(PageExport.latexDocument(content).hasPrefix("\\documentclass{article}"))
    }

    func testOtherRelations() {
        let content = PageContent(
            objects: [object(.equation, 0, 0, latex: "a"), object(.equation, 0, 100, latex: "b"), object(.mark, 0, 135, 40, 2),
                      object(.arrow, 100, 0), object(.arrow, 200, 0)],
            relations: [
                .init(from: 0, to: 1, kind: .nextStep), .init(from: 2, to: 1, kind: .underlines), .init(from: 2, to: 0, kind: .strikes),
                .init(from: 3, to: 1, kind: .pointsTo),
            ])
        XCTAssertTrue(PageExport.text(content, as: .markdown).hasSuffix("""
        - ? -> $b$
        - Next step: $a$ -> $b$
        - Underlined: $b$
        - Struck out: $a$

        """))
    }

    func testBoxesThatEncloseEachOtherAreBothListed() {
        let content = PageContent(
            objects: [object(.box, 0, 0, 100, 100), object(.box, 10, 10, 50, 50)],
            relations: [.init(from: 0, to: 1, kind: .encloses), .init(from: 1, to: 0, kind: .encloses)])
        XCTAssertEqual(PageExport.text(content, as: .markdown), "**Box 1**\n\n**Box 2**\n")
    }

    func testOnlyABoxHidesWhatItEncloses() {
        let content = PageContent(
            objects: [object(.drawing, 0, 0, 100, 100), object(.equation, 10, 10, latex: "x")],
            relations: [.init(from: 0, to: 1, kind: .encloses)])
        XCTAssertTrue(PageExport.text(content, as: .markdown).contains("$$\nx\n$$"))
    }

    func testAnEquationStaysOnOneLineInTheConnections() {
        let content = PageContent(
            objects: [object(.equation, 0, 0, latex: "a\n+ b"), object(.equation, 0, 100, latex: "c")],
            relations: [.init(from: 0, to: 1, kind: .nextStep)])
        XCTAssertTrue(PageExport.text(content, as: .markdown).hasSuffix("- Next step: $a + b$ -> $c$\n"))
    }

    func testAnEditIsExported() {
        var equation = object(.equation, 0, 0, latex: "a")
        equation.edit = "b"
        XCTAssertEqual(PageExport.text(PageContent(objects: [equation]), as: .latex), "\\[\nb\n\\]\n")
    }

    func testShowsOneRelationForABoxedEquation() {
        let strokes = [boxStroke(0, 0, 100, 60), boxStroke(20, 10), boxStroke(200, 0)]
        let content = PageContent(
            PageAnalysis(
                groups: [.init(strokes: [0], kind: .box), .init(strokes: [1], kind: .equation), .init(strokes: [2], kind: .text)],
                relations: [.init(from: 0, to: 1, kind: .encloses), .init(from: 1, to: 0, kind: .labels), .init(from: 2, to: 0, kind: .labels)]),
            strokes: strokes)
        XCTAssertEqual(content.relations, [.init(from: 0, to: 1, kind: .encloses), .init(from: 2, to: 0, kind: .labels)])
    }
}
