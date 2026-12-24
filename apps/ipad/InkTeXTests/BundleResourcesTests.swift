import XCTest

final class BundleResourcesTests: XCTestCase {
    func testFoldersKeepTheirStructure() throws {
        let katex = try XCTUnwrap(Bundle.main.url(forResource: "katex", withExtension: nil))
        for path in ["katex.min.js", "katex.min.css", "fonts/KaTeX_Main-Regular.woff2"] {
            XCTAssertTrue(FileManager.default.fileExists(atPath: katex.appendingPathComponent(path).path), path)
        }
        let demos = try XCTUnwrap(Bundle.main.url(forResource: "Demos", withExtension: nil))
        let index = try Data(contentsOf: demos.appendingPathComponent("index.json"))
        XCTAssertNotNil(try JSONSerialization.jsonObject(with: index) as? [Any])
    }
}
