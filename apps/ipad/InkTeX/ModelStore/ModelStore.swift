import Foundation

/// The state behind the model cards: what is installed, what is downloading, what went wrong.
@MainActor
final class ModelStore: ObservableObject {
    enum State: Equatable {
        case notInstalled
        /// Stopped part-way; the next download continues from here.
        case paused(Double)
        case downloading(Double)
        case installing
        case installed(URL)
    }

    @Published private(set) var states: [CatalogModel.ID: State] = [:]
    @Published private(set) var errors: [CatalogModel.ID: String] = [:]
    @Published private(set) var isImporting = false
    /// About an import or a removal. Trouble with a download is in `errors`.
    @Published var message: String?

    /// Called after a model was put in place, also when it replaced an older copy.
    var onInstalled: (InstalledModel, _ wasImported: Bool) -> Void = { _, _ in }

    let models: [CatalogModel]
    private let installer: ModelInstaller
    private let downloader: ModelDownloader
    private let locateCoordinator: () -> URL?
    private var tasks: [CatalogModel.ID: Task<Void, Never>] = [:]
    private var resumeData: [CatalogModel.ID: Data] = [:]

    init(
        models: [CatalogModel] = ModelCatalog.all, installer: ModelInstaller = ModelInstaller(),
        downloader: ModelDownloader = ModelDownloader(),
        locateCoordinator: @escaping () -> URL? = CoordinatorBundle.locate
    ) {
        self.models = models
        self.installer = installer
        self.downloader = downloader
        self.locateCoordinator = locateCoordinator
        if FileManager.default.fileExists(atPath: installer.modelsDirectory.path) {
            try? ModelInstaller.excludeFromBackup(installer.modelsDirectory)
        }
        refresh()
    }

    deinit { downloader.invalidate() }

    func state(of model: CatalogModel) -> State { states[model.id] ?? .notInstalled }

    /// Looks at the disk again. Leaves running downloads alone.
    func refresh() {
        for model in models where tasks[model.id] == nil {
            if let folder = installedFolder(of: model) {
                states[model.id] = .installed(folder)
            } else if case .paused = states[model.id] {
                continue
            } else {
                states[model.id] = .notInstalled
            }
        }
    }

    private func installedFolder(of model: CatalogModel) -> URL? {
        // Any coordinator will do, whatever its precision or folder is called.
        if model.kind == .coordinator { return locateCoordinator() }
        let folder = installer.modelsDirectory.appendingPathComponent(model.folderName, isDirectory: true)
        return BundleManifest.url(in: folder) == nil ? nil : folder
    }

    // MARK: - Download

    func download(_ model: CatalogModel) {
        guard let source = model.download, tasks[model.id] == nil else { return }
        errors[model.id] = nil
        if case .paused(let fraction) = state(of: model) {
            states[model.id] = .downloading(fraction)
        } else {
            states[model.id] = .downloading(0)
        }
        tasks[model.id] = Task {
            do {
                let installed = try await fetchAndInstall(model, from: source)
                finish(model)
                onInstalled(installed, false)
            } catch {
                // A stop the user asked for needs no message.
                if !Task.isCancelled { errors[model.id] = error.localizedDescription }
                finish(model)
            }
        }
    }

    func cancelDownload(_ model: CatalogModel) { tasks[model.id]?.cancel() }

    private func finish(_ model: CatalogModel) {
        if resumeData[model.id] != nil, case .downloading(let fraction) = state(of: model) {
            states[model.id] = .paused(fraction)
        } else {
            states[model.id] = .notInstalled
        }
        tasks[model.id] = nil
        refresh()
    }

    private func fetchAndInstall(_ model: CatalogModel, from source: CatalogModel.Download) async throws -> InstalledModel {
        // Room for the zip and for the unpacked files, which are about a tenth larger.
        try installer.checkSpace(source.bytes * 11 / 5)
        try FileManager.default.createDirectory(at: installer.stagingRoot, withIntermediateDirectories: true)
        let zip = installer.stagingRoot.appendingPathComponent("\(UUID().uuidString)-\(source.url.lastPathComponent)")
        defer { try? FileManager.default.removeItem(at: zip) }

        let partial = resumeData.removeValue(forKey: model.id)
        do {
            try await downloader.download(source.url, resumeData: partial, to: zip) { [weak self] received in
                let fraction = min(1, Double(received) / Double(source.bytes))
                Task { @MainActor in self?.report(fraction, for: model.id) }
            }
        } catch let stopped as DownloadStopped {
            resumeData[model.id] = stopped.resumeData
            throw stopped
        }
        states[model.id] = .installing
        return try await install(zip, expectedSHA256: source.sha256)
    }

    private func report(_ fraction: Double, for id: CatalogModel.ID) {
        // Progress hops threads, so a late report may arrive after the download ended.
        // Whole percents only: each change makes the model sheet look at the disk again.
        if case .downloading(let shown) = states[id], Int(shown * 100) != Int(fraction * 100) {
            states[id] = .downloading(fraction)
        }
    }

    // MARK: - Import and remove

    /// Installs a `.zip` or a folder picked in Files.
    func importModel(from url: URL) async {
        guard !isImporting else { return }
        isImporting = true
        message = nil
        let hasAccess = url.startAccessingSecurityScopedResource()
        defer {
            if hasAccess { url.stopAccessingSecurityScopedResource() }
            isImporting = false
        }
        do {
            let installed = try await install(url)
            refresh()
            onInstalled(installed, true)
        } catch {
            message = error.localizedDescription
        }
    }

    /// Hashing and unpacking block their thread, so they run off the main one.
    private nonisolated func install(_ source: URL, expectedSHA256: String? = nil) async throws -> InstalledModel {
        try installer.install(from: source, expectedSHA256: expectedSHA256)
    }

    func remove(_ folder: URL) {
        InkOrtModelCache.shared.remove(modelsIn: folder)
        do {
            try FileManager.default.removeItem(at: folder)
        } catch {
            message = error.localizedDescription
        }
        refresh()
    }
}
