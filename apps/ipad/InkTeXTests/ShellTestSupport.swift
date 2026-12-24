import CryptoKit
import XCTest
import zlib
@testable import InkTeX

/// Writes small zip files, including broken ones the app has to refuse.
struct ZipFixture {
    struct Entry {
        var path: String
        var data = Data()
        var isDeflated = true
        var mode: UInt32 = 0o100644
        var flags: UInt16 = 0
        var crcOffset: UInt32 = 0
        var declaredSize: Int?
    }

    static func data(_ entries: [Entry]) throws -> Data {
        var body = Data(), directory = Data()
        for entry in entries {
            let stored = entry.isDeflated && !entry.data.isEmpty
                ? try (entry.data as NSData).compressed(using: .zlib) as Data : entry.data
            let crc = entry.data.withUnsafeBytes {
                crc32(0, $0.bindMemory(to: Bytef.self).baseAddress, uInt($0.count))
            }
            let isDeflated = entry.isDeflated && !entry.data.isEmpty
            let name = Data(entry.path.utf8)
            var common = Data()
            common.add(entry.flags)
            common.add(UInt16(isDeflated ? 8 : 0))
            common.add(UInt32(0))
            common.add((entry.data.isEmpty ? 0 : UInt32(crc)) &+ entry.crcOffset)
            common.add(UInt32(stored.count))
            common.add(UInt32(entry.declaredSize ?? entry.data.count))
            common.add(UInt16(name.count))
            common.add(UInt16(0))

            directory.add(UInt32(0x0201_4b50))
            directory.add(UInt16(0x0314))
            directory.add(UInt16(20))
            directory.append(common)
            directory.add(UInt16(0))
            directory.add(UInt16(0))
            directory.add(UInt16(0))
            directory.add(entry.mode << 16)
            directory.add(UInt32(body.count))
            directory.append(name)

            body.add(UInt32(0x0403_4b50))
            body.add(UInt16(20))
            body.append(common)
            body.append(name)
            body.append(stored)
        }
        var zip = body + directory
        zip.add(UInt32(0x0605_4b50))
        zip.add(UInt32(0))
        zip.add(UInt16(entries.count))
        zip.add(UInt16(entries.count))
        zip.add(UInt32(directory.count))
        zip.add(UInt32(body.count))
        zip.add(UInt16(0))
        return zip
    }
}

private extension Data {
    mutating func add<T: FixedWidthInteger>(_ value: T) {
        Swift.withUnsafeBytes(of: value.littleEndian) { append(contentsOf: $0) }
    }
}

/// A tiny folder that looks like a v3 model bundle.
struct BundleFixture {
    var folder = "test-model"
    var format = "inktex-onnx-v3"
    var manifestName = "manifest.json"
    var graph = Data((0..<600_000).map { UInt8(truncatingIfNeeded: $0 &* $0 >> 7) })
    var sha256: String?

    var files: [(path: String, data: Data)] {
        get throws {
            let hash = SHA256.hash(data: graph).map { String(format: "%02x", $0) }.joined()
            let manifest: [String: Any] = [
                "format": format,
                "files": ["fp16": ["encoder": ["file": "encoder.onnx", "bytes": graph.count, "sha256": sha256 ?? hash]]],
            ]
            return [(manifestName, try JSONSerialization.data(withJSONObject: manifest)), ("encoder.onnx", graph)]
        }
    }

    func zip() throws -> Data {
        try ZipFixture.data(try files.map { ZipFixture.Entry(path: "\(folder)/\($0.path)", data: $0.data) })
    }

    func write(to parent: URL) throws -> URL {
        let url = parent.appendingPathComponent(folder, isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        for file in try files { try file.data.write(to: url.appendingPathComponent(file.path)) }
        return url
    }
}

/// A test case with its own temporary folder and an installer that works inside it.
class ShellTestCase: XCTestCase {
    private(set) var root: URL!
    var installer: ModelInstaller!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("shell-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        installer = ModelInstaller(
            modelsDirectory: root.appendingPathComponent("models", isDirectory: true),
            stagingRoot: root.appendingPathComponent("staging", isDirectory: true), freeSpace: { nil })
    }

    override func tearDownWithError() throws { try FileManager.default.removeItem(at: root) }

    func write(_ data: Data, as name: String = "test.zip") throws -> URL {
        let url = root.appendingPathComponent(name)
        try data.write(to: url)
        return url
    }

    /// Names in a folder; empty when it does not exist.
    func names(in folder: URL) -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []).sorted()
    }

    @MainActor
    func wait(_ what: String, timeout: Double = 5, until condition: @escaping @MainActor () -> Bool) async throws {
        let end = Date().addingTimeInterval(timeout)
        while !condition() {
            guard Date() < end else { return XCTFail("timed out: \(what)") }
            try await Task.sleep(for: .milliseconds(5))
        }
    }
}
