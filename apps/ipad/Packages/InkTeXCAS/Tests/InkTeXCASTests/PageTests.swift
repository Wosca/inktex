import Foundation
import XCTest
@testable import InkTeXCAS

/// Twenty thousand pages of working with the marks that belong to them, one table for each area.
final class PageTests: XCTestCase {
    private static let names = ["core", "derivatives", "equationhints", "firsttries", "handwriting", "hints", "inequalities", "integrals", "linear", "notation", "pages", "rounding", "sets", "solving"]

    private func check(_ name: String) throws {
        let pages = try XCTUnwrap(Page.tables().first { $0.name == name }).pages
        XCTAssertGreaterThan(pages.count, 25)
        var faults = [String?](repeating: nil, count: pages.count)
        faults.withUnsafeMutableBufferPointer { buffer in
            let faults = UnsafeMutablePointer(buffer.baseAddress!)
            DispatchQueue.concurrentPerform(iterations: pages.count) { i in
                faults[i] = pages[i].fault()
            }
        }
        for fault in faults.compactMap({ $0 }) { XCTFail(fault) }
    }

    func testEveryTableIsChecked() throws { XCTAssertEqual(try Page.tables().map(\.name), Self.names) }

    func testCore() throws { try check("core") }
    func testDerivatives() throws { try check("derivatives") }
    func testEquationHints() throws { try check("equationhints") }
    func testFirstTries() throws { try check("firsttries") }
    func testHandwriting() throws { try check("handwriting") }
    func testHints() throws { try check("hints") }
    func testInequalities() throws { try check("inequalities") }
    func testIntegrals() throws { try check("integrals") }
    func testMatricesAndSystems() throws { try check("linear") }
    func testNotation() throws { try check("notation") }
    func testWholePages() throws { try check("pages") }
    func testRounding() throws { try check("rounding") }
    func testSets() throws { try check("sets") }
    func testSolving() throws { try check("solving") }
}
