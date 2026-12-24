import XCTest
@testable import InkTeX

final class ShellInstallerTests: ShellTestCase {
    private func assertNothingLeft(line: UInt = #line) {
        XCTAssertEqual(names(in: installer.modelsDirectory), [], line: line)
        XCTAssertEqual(names(in: installer.stagingRoot), [], line: line)
    }

    func testInstallsAZip() throws {
        let zip = try write(BundleFixture().zip())
        let installed = try installer.install(from: zip, expectedSHA256: ModelInstaller.sha256(of: zip))
        XCTAssertEqual(installed.kind, .recognizer)
        XCTAssertEqual(installed.directory.lastPathComponent, "test-model")
        XCTAssertEqual(names(in: installed.directory), ["encoder.onnx", "manifest.json"])
        XCTAssertEqual(try installed.directory.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup, true)
        XCTAssertEqual(names(in: installer.stagingRoot), [])
    }

    func testInstallsACoordinatorFolderWithoutExtraFiles() throws {
        let fixture = BundleFixture(
            folder: "pages", format: "inktex-coordinator-onnx-v1", manifestName: CoordinatorBundle.manifestName)
        let folder = try fixture.write(to: root)
        try Data([1]).write(to: folder.appendingPathComponent("notes.txt"))
        let installed = try installer.install(from: folder)
        XCTAssertEqual(installed.kind, .coordinator)
        XCTAssertEqual(names(in: installed.directory), [CoordinatorBundle.manifestName, "encoder.onnx"])
        XCTAssertEqual(names(in: folder).count, 3, "the source stays as it was")
    }

    func testRefusesBadContent() throws {
        let good = try write(BundleFixture().zip())
        XCTAssertThrowsError(try installer.install(from: good, expectedSHA256: String(repeating: "0", count: 64))) {
            XCTAssertEqual($0 as? InstallError, .wrongChecksum)
        }
        let wrongHash = try write(BundleFixture(sha256: String(repeating: "0", count: 64)).zip())
        XCTAssertThrowsError(try installer.install(from: wrongHash)) {
            XCTAssertEqual($0 as? InstallError, .damagedFile("encoder.onnx"))
        }
        let noFile = try write(ZipFixture.data([.init(path: "m/manifest.json", data: BundleFixture().files[0].data)]))
        XCTAssertThrowsError(try installer.install(from: noFile)) {
            XCTAssertEqual($0 as? InstallError, .damagedFile("encoder.onnx"))
        }
        let noManifest = try write(ZipFixture.data([.init(path: "m/readme", data: Data([1]))]))
        XCTAssertThrowsError(try installer.install(from: noManifest)) { XCTAssertEqual($0 as? InstallError, .noManifest) }
        XCTAssertThrowsError(try installer.install(from: write(BundleFixture(format: "something-else").zip())))
        assertNothingLeft()
    }

    func testRefusesPathsInTheManifest() throws {
        let manifest = #"{"format":"inktex-onnx-v3","files":{"a":{"file":"../x","bytes":1,"sha256":"00"}}}"#
        let zip = try write(ZipFixture.data([.init(path: "m/manifest.json", data: Data(manifest.utf8))]))
        XCTAssertThrowsError(try installer.install(from: zip))
        assertNothingLeft()
    }

    func testAFailedUpdateKeepsTheOldCopyAndAGoodOneReplacesIt() throws {
        let first = try installer.install(from: write(BundleFixture(graph: Data([1, 2, 3])).zip())).directory
        let graph = first.appendingPathComponent("encoder.onnx")

        let bad = BundleFixture(graph: Data([4, 5, 6]), sha256: String(repeating: "0", count: 64))
        XCTAssertThrowsError(try installer.install(from: write(bad.zip())))
        XCTAssertEqual(try Data(contentsOf: graph), Data([1, 2, 3]))

        _ = try installer.install(from: write(BundleFixture(graph: Data([7, 8, 9])).zip()))
        XCTAssertEqual(try Data(contentsOf: graph), Data([7, 8, 9]))
        XCTAssertEqual(names(in: installer.modelsDirectory), ["test-model"])
        XCTAssertEqual(names(in: installer.stagingRoot), [])
    }

    func testChecksFreeSpaceFirst() throws {
        installer.freeSpace = { 1000 }
        XCTAssertThrowsError(try installer.install(from: write(BundleFixture().zip()))) {
            guard case .notEnoughSpace = $0 as? InstallError else { return XCTFail("\($0)") }
        }
        assertNothingLeft()
    }

    func testCancelling() async throws {
        let zip = try write(BundleFixture().zip()), installer = installer!
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try installer.install(from: zip)
        }
        do {
            _ = try await task.value
            XCTFail("was not cancelled")
        } catch { XCTAssertTrue(error is CancellationError) }
        assertNothingLeft()
    }

    /// The published zips, and what their graphs cost in RAM. Set `INKTEX_DEV_MODELS` as for `DevModelTests`.
    func testRealZips() throws {
        guard let path = ProcessInfo.processInfo.environment["INKTEX_DEV_MODELS"], !path.isEmpty else {
            throw XCTSkip("INKTEX_DEV_MODELS is not set")
        }
        let folder = URL(fileURLWithPath: path)
        let catalogue = Dictionary(uniqueKeysWithValues: ModelCatalog.all.map { ($0.folderName, $0) })
        let zips = [
            "inktex-v4-mini-onnx-int8.zip", "inktex-v4-mini-onnx-fp16.zip", "transfer/coordinator-fp16-draft.zip",
        ].map(folder.appendingPathComponent).filter { FileManager.default.fileExists(atPath: $0.path) }
        for zip in zips {
            let model = catalogue[zip.deletingPathExtension().lastPathComponent]
            let start = Date()
            let installed = try installer.install(from: zip, expectedSHA256: model?.download?.sha256)
            print(String(format: "SHELL install %@ %.2f s", zip.lastPathComponent, Date().timeIntervalSince(start)))

            let before = MemoryMonitor.physicalFootprintMB()
            var options = InkOrtSessionOptions()
            options.useCpuArena = false
            options.useMemoryPattern = false
            let manifest = try BundleManifest(url: XCTUnwrap(BundleManifest.url(in: installed.directory)))
            let sessions = try manifest.files.map {
                try InkOrtSession(modelPath: installed.directory.appendingPathComponent($0.name).path, options: options)
            }
            withExtendedLifetime(sessions) {
                print(String(format: "SHELL %d graphs loaded, RAM +%.0f MB", sessions.count, MemoryMonitor.physicalFootprintMB() - before))
            }
        }
    }
}
