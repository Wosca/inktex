import XCTest
@testable import InkTeX

/// Answers every request in the process that uses it.
private final class StubServer: URLProtocol {
    enum Answer {
        case data(Data, status: Int = 200)
        /// Sends the first part and then nothing more.
        case stall(Data, total: Int)
        case failure(URLError.Code)
    }

    nonisolated(unsafe) static var answer = Answer.failure(.badURL)

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}

    override func startLoading() {
        func respond(_ status: Int, _ length: Int) {
            let headers = ["Content-Length": "\(length)"]
            let response = HTTPURLResponse(url: request.url!, statusCode: status, httpVersion: "HTTP/1.1", headerFields: headers)!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        }
        switch Self.answer {
        case .data(let data, let status):
            respond(status, data.count)
            client?.urlProtocol(self, didLoad: data)
            client?.urlProtocolDidFinishLoading(self)
        case .stall(let data, let total):
            respond(200, total)
            client?.urlProtocol(self, didLoad: data)
        case .failure(let code):
            client?.urlProtocol(self, didFailWithError: URLError(code))
        }
    }
}

@MainActor
final class DownloadTests: ShellTestCase {
    private var installs: [InstalledModel] = []

    private func model(for zip: Data, sha256: String? = nil) throws -> CatalogModel {
        let hash = try sha256 ?? ModelInstaller.sha256(of: write(zip, as: "hash.zip"))
        let download = CatalogModel.Download(url: URL(string: "https://example.com/test.zip")!, bytes: Int64(zip.count), sha256: hash)
        return CatalogModel(
            id: "test", title: "Test", detail: "", kind: .recognizer, precision: .fp16, estimatedRAM: 1,
            folderName: "test-model", download: download)
    }

    private func store(_ model: CatalogModel) -> ModelStore {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [StubServer.self]
        let store = ModelStore(
            models: [model], installer: installer, downloader: ModelDownloader(configuration: configuration),
            locateCoordinator: { nil })
        store.onInstalled = { installed, _ in self.installs.append(installed) }
        return store
    }

    private func isBusy(_ state: ModelStore.State) -> Bool {
        switch state {
        case .downloading, .installing: return true
        default: return false
        }
    }

    private func assertNothingLeft(line: UInt = #line) {
        XCTAssertEqual(names(in: installer.modelsDirectory), [], line: line)
        XCTAssertEqual(names(in: installer.stagingRoot), [], line: line)
        XCTAssertEqual(installs, [], line: line)
    }

    func testDownloadsChecksInstallsAndRemoves() async throws {
        let zip = try BundleFixture().zip(), model = try model(for: zip), store = store(model)
        XCTAssertEqual(store.state(of: model), .notInstalled)
        StubServer.answer = .data(zip)
        store.download(model)
        XCTAssertTrue(isBusy(store.state(of: model)))
        try await wait("install") { !self.isBusy(store.state(of: model)) }

        let folder = installer.modelsDirectory.appendingPathComponent("test-model", isDirectory: true)
        XCTAssertNil(store.errors[model.id])
        XCTAssertEqual(store.state(of: model), .installed(folder))
        XCTAssertEqual(installs.map(\.kind), [.recognizer])
        XCTAssertEqual(names(in: installer.stagingRoot), [])

        store.remove(folder)
        XCTAssertEqual(store.state(of: model), .notInstalled)
        XCTAssertEqual(names(in: installer.modelsDirectory), [])
    }

    func testFailuresLeaveNothingBehind() async throws {
        let zip = try BundleFixture().zip()
        let cases: [(StubServer.Answer, String?)] = [
            (.data(Data("not found".utf8), status: 404), nil),
            (.failure(.networkConnectionLost), nil),
            (.data(zip), String(repeating: "0", count: 64)),
            (.data(zip.prefix(zip.count / 2)), nil),
        ]
        for (answer, sha256) in cases {
            let model = try model(for: zip, sha256: sha256), store = store(model)
            StubServer.answer = answer
            store.download(model)
            try await wait("failure") { !self.isBusy(store.state(of: model)) }
            XCTAssertEqual(store.state(of: model), .notInstalled)
            XCTAssertNotNil(store.errors[model.id])
            assertNothingLeft()
        }
    }

    func testCancelShowsNoErrorAndASecondTryWorks() async throws {
        let zip = try BundleFixture().zip(), model = try model(for: zip), store = store(model)
        StubServer.answer = .stall(zip.prefix(zip.count / 2), total: zip.count)
        store.download(model)
        try await wait("progress") { if case .downloading(let done) = store.state(of: model) { done > 0.3 } else { false } }
        store.cancelDownload(model)
        try await wait("cancel") { !self.isBusy(store.state(of: model)) }
        XCTAssertNil(store.errors[model.id])
        assertNothingLeft()

        StubServer.answer = .data(zip)
        store.download(model)
        try await wait("install") { self.installs.count == 1 }
    }

    func testNeedsFreeSpaceBeforeTheDownload() async throws {
        let zip = try BundleFixture().zip(), model = try model(for: zip)
        installer.freeSpace = { Int64(zip.count) }
        let store = store(model)
        StubServer.answer = .data(zip)
        store.download(model)
        try await wait("refusal") { store.errors[model.id] != nil }
        assertNothingLeft()
    }

    func testImport() async throws {
        let zip = try BundleFixture().zip(), model = try model(for: zip), store = store(model)
        await store.importModel(from: try write(Data([1, 2, 3])))
        XCTAssertNotNil(store.message)
        assertNothingLeft()
        await store.importModel(from: try write(zip))
        XCTAssertNil(store.message)
        XCTAssertEqual(installs.count, 1)
    }

    func testModelsWithoutAnAddressCannotBeDownloaded() {
        let model = CatalogModel(
            id: "import-only", title: "Test", detail: "", kind: .coordinator, precision: .fp16, estimatedRAM: 1,
            folderName: "test-model", download: nil)
        let store = store(model)
        store.download(model)
        XCTAssertEqual(store.state(of: model), .notInstalled)
    }
}
