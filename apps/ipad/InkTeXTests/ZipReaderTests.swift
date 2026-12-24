import XCTest
@testable import InkTeX

final class ZipReaderTests: ShellTestCase {
    private func extract(_ entries: [ZipFixture.Entry]) throws -> URL {
        let zip = try write(ZipFixture.data(entries))
        let target = root.appendingPathComponent("out", isDirectory: true)
        try FileManager.default.createDirectory(at: target, withIntermediateDirectories: true)
        try ZipReader(url: zip).extractAll(to: target)
        return target
    }

    private func assertFails(_ entry: ZipFixture.Entry, _ expected: ZipError, line: UInt = #line) {
        XCTAssertThrowsError(try extract([entry]), line: line) { XCTAssertEqual($0 as? ZipError, expected, line: line) }
    }

    func testStoredDeflatedEmptyAndNestedFiles() throws {
        // Larger than one read chunk, in both forms.
        let big = Data((0..<1_500_000).map { UInt8(truncatingIfNeeded: $0 &* 31 ^ ($0 >> 9)) })
        let out = try extract([
            .init(path: "a/", mode: 0o040755), .init(path: "a/big.bin", data: big),
            .init(path: "a/b/stored.bin", data: big, isDeflated: false), .init(path: "empty"),
        ])
        XCTAssertEqual(try Data(contentsOf: out.appendingPathComponent("a/big.bin")), big)
        XCTAssertEqual(try Data(contentsOf: out.appendingPathComponent("a/b/stored.bin")), big)
        XCTAssertEqual(try Data(contentsOf: out.appendingPathComponent("empty")), Data())
    }

    func testDamagedFiles() throws {
        let text = Data("some text, some text, some text".utf8)
        assertFails(.init(path: "crc", data: text, crcOffset: 1), .corrupt("crc"))
        assertFails(.init(path: "stored", data: text, isDeflated: false, crcOffset: 1), .corrupt("stored"))
        assertFails(.init(path: "bomb", data: Data(count: 1 << 20), declaredSize: 100), .corrupt("bomb"))
        assertFails(.init(path: "short", data: text, declaredSize: 1000), .corrupt("short"))
    }

    func testTruncatedFile() throws {
        let zip = try BundleFixture().zip()
        for length in [0, 10, zip.count / 2, zip.count - 1] {
            XCTAssertThrowsError(try ZipReader(url: write(zip.prefix(length))), "\(length)") {
                XCTAssertEqual($0 as? ZipError, .notAZip)
            }
        }
    }

    func testDamagedCompressedData() throws {
        var zip = try BundleFixture().zip()
        zip.replaceSubrange((zip.count / 2)..<(zip.count / 2 + 64), with: Data(repeating: 0xFF, count: 64))
        let reader = try ZipReader(url: write(zip))
        XCTAssertThrowsError(try reader.extractAll(to: root)) { XCTAssertEqual($0 as? ZipError, .corrupt("test-model/encoder.onnx")) }
    }

    func testUnsafePaths() throws {
        for path in ["../up", "a/../../up", "/etc/x", "a//b", "./a", "..", "a\\..\\b", "/"] {
            assertFails(.init(path: path, data: Data([1])), .unsafePath(path))
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent("up").path))
        assertFails(.init(path: "link", data: Data("/etc".utf8), mode: 0o120777), .unsafePath("link"))
    }

    func testUnsupportedAndRepeatedEntries() throws {
        assertFails(.init(path: "secret", data: Data([1]), flags: 1), .unsupported("encryption"))
        XCTAssertThrowsError(try extract([.init(path: "a", data: Data([1])), .init(path: "A", data: Data([2]))]))
    }
}
