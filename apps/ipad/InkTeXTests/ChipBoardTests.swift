import WebKit
import XCTest
@testable import InkTeX

@MainActor
final class ChipBoardTests: XCTestCase {
    /// The Readings switch and a restarted web process load a new page while the chips and their places stay the same.
    func testChipsAreVisibleAfterThePageIsLoadedAgain() async throws {
        var equation = PageObject(kind: .equation, strokes: [boxStroke(0, 0)])
        equation.edit = "x"
        let chip = try XCTUnwrap(EquationChip(equation, isReading: false))
        let board = ChipBoard.Coordinator()
        let webView = WKWebView(frame: CGRect(x: 0, y: 0, width: 400, height: 300))
        webView.navigationDelegate = board
        board.show([chip], [chip.id: CGRect(x: 40, y: 60, width: 50, height: 30)], false, in: webView)

        for _ in 0..<2 {
            let laidOut = expectation(description: "sizes")
            board.onSizes = { _ in laidOut.fulfill() }
            board.loadPage(in: webView)
            await fulfillment(of: [laidOut], timeout: 20)
            let style = try await webView.evaluateJavaScript(
                "(() => { const s = [...nodes.values()][0].style; return s.visibility + ' ' + s.transform })()")
            XCTAssertEqual(style as? String, "visible translate(40px, 60px)")
        }
    }
}
