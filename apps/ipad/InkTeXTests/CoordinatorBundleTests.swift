import XCTest
@testable import InkTeX

final class CoordinatorBundleTests: ShellTestCase {
    func testTheLastInstalledCoordinatorWins() throws {
        for (name, age) in [("a-old", 100.0), ("b-new", 10), ("c-older", 200), ("d-no-manifest", 0)] {
            let folder = root.appendingPathComponent(name, isDirectory: true)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            if name != "d-no-manifest" { try Data().write(to: folder.appendingPathComponent(CoordinatorBundle.manifestName)) }
            try FileManager.default.setAttributes([.creationDate: Date(timeIntervalSinceNow: -age)], ofItemAtPath: folder.path)
        }
        XCTAssertEqual(CoordinatorBundle.newest(in: root)?.lastPathComponent, "b-new")
        XCTAssertNil(CoordinatorBundle.newest(in: root.appendingPathComponent("missing")))
    }
}
