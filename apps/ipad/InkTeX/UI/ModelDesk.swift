import Combine
import SwiftUI

/// The two ways to write on the InkTeX page.
enum WritingMode: String, CaseIterable, Identifiable {
    case page, equation

    static let key = "inktex.mode"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .page: "Full page"
        case .equation: "Single equation"
        }
    }
}

/// The first start of version 0.2 opens in Full page on the InkTeX page, whatever an older version remembered.
enum FirstStart {
    static let key = "inktex.startedInFullPage"

    static func prepare(_ defaults: UserDefaults = .standard) {
        guard !defaults.bool(forKey: key) else { return }
        defaults.set(true, forKey: key)
        defaults.set(AppPage.inktex.rawValue, forKey: AppPage.key)
        defaults.set(WritingMode.page.rawValue, forKey: WritingMode.key)
    }
}

/// Which build this is.
enum AppVersion {
    private static func value(_ key: String) -> String? { Bundle.main.object(forInfoDictionaryKey: key) as? String }

    static var text: String { "\(value("CFBundleShortVersionString") ?? "?") (\(value("CFBundleVersion") ?? "?"))" }
    /// The commit it was built from. A plus sign means that something was changed since.
    static var commit: String { value("InkTeXCommit") ?? "unknown" }
}

/// The models behind every page: what is installed and loaded, and the pages that use them. Each model is in memory
/// once, however many pages there are.
@MainActor
final class ModelDesk: ObservableObject {
    enum Screen { case equation, fullPage, notebook }

    let engine: InkTeXEngine
    let store: ModelStore
    /// Each page has its own drawing and its own checker, and both share the models.
    let fullPage: PageSession
    let notebook: PageSession
    /// Not observed by the pages: each new value would rebuild their toolbars and close an open submenu.
    let meter = RAMMeter()

    @Published var showsManager = false
    @Published var dismissedWelcome = false
    /// RAM growth while the page model loaded. `nil` if it is not loaded, or other work came in between.
    @Published private(set) var coordinatorRAM: Double?
    @Published private(set) var hasCoordinator = CoordinatorBundle.locate() != nil

    private let coordinator: SharedCoordinator
    private var screen = Screen.equation
    private var opened: [Screen: PageSession] = [:]
    private var subscriptions: Set<AnyCancellable> = []

    init() {
        let engine = InkTeXEngine(), coordinator = SharedCoordinator()
        (self.engine, self.coordinator, store) = (engine, coordinator, ModelStore())
        fullPage = PageSession(recognizer: { engine.equationRecognizer }, pace: .init()) { try coordinator.load() }
        // Without the page model the Notebook still reads line by line. It answers sooner, because nobody taps Check there.
        let pace = PageSession.Pace(settle: .milliseconds(300), idle: .milliseconds(800), unfinished: .milliseconds(1800))
        notebook = PageSession(recognizer: { engine.equationRecognizer }, pace: pace) { try coordinator.load() ?? LineAnalyzer() }

        store.onInstalled = { [weak self] in self?.installed($0, wasImported: $1) }
        // Another model reads differently, so everything on the pages is read again.
        engine.$status.removeDuplicates().filter { $0 == .ready }.receive(on: DispatchQueue.main).sink { [weak self] _ in
            self?.fullPage.invalidateReadings()
            self?.notebook.invalidateReadings()
        }.store(in: &subscriptions)
        NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification).receive(on: DispatchQueue.main)
            .sink { [weak self] _ in self?.closeHiddenPages() }.store(in: &subscriptions)
    }

    var isCoordinatorLoaded: Bool { coordinator.isLoaded }

    var showsWelcome: Bool { engine.status == .missingModel && !dismissedWelcome }

    // MARK: Pages

    /// Loads what the page on screen needs.
    func show(_ screen: Screen) {
        self.screen = screen
        let session: PageSession
        switch screen {
        case .equation: return
        case .fullPage: session = fullPage
        case .notebook: session = notebook
        }
        guard opened.updateValue(session, forKey: screen) == nil else { return }
        Task {
            var before: Double?
            await session.load { [engine, coordinator] in
                // One model after the other keeps the peak low, and makes the measurement mean something.
                for await status in engine.$status.values where status != .loading { break }
                if !coordinator.isLoaded { before = MemoryMonitor.trim() }
            }
            hasCoordinator = CoordinatorBundle.locate() != nil
            if let before, coordinator.isLoaded, engine.status != .loading { coordinatorRAM = max(0, MemoryMonitor.trim() - before) }
        }
    }

    private func closeHiddenPages() {
        for (page, session) in opened where page != screen { close(page, session) }
        if !coordinator.isLoaded { coordinatorRAM = nil }
    }

    private func close(_ page: Screen, _ session: PageSession) {
        session.unload()
        opened[page] = nil
    }

    private func closeAllPages() {
        for (page, session) in opened { close(page, session) }
        coordinator.forget()
        coordinatorRAM = nil
        hasCoordinator = CoordinatorBundle.locate() != nil
    }

    // MARK: Models

    private func installed(_ model: InstalledModel, wasImported: Bool) {
        switch model.kind {
        case .recognizer:
            // A finished download must not swap the model someone is working with.
            let loaded = engine.loadedBundle?.directory.standardizedFileURL
            if wasImported || loaded == nil || loaded == model.directory.standardizedFileURL { use(model.directory) }
        case .coordinator:
            closeAllPages()
            show(screen)
        }
    }

    func use(_ folder: URL) {
        if let bundle = ModelBundleLocator.validateBundle(at: folder, sourceDescription: "Imported (\(folder.lastPathComponent))") {
            engine.selectBundle(bundle)
        } else {
            store.message = "This model could not be opened. Remove it and install it again."
        }
    }

    func remove(_ folder: URL) {
        let isLoaded = engine.loadedBundle?.directory.standardizedFileURL == folder.standardizedFileURL
        let isCoordinator = CoordinatorBundle.locate()?.standardizedFileURL == folder.standardizedFileURL
        if isLoaded { engine.unloadModel() }
        if isCoordinator { closeAllPages() }
        store.remove(folder)
        if isLoaded { engine.reloadModel() }
        if isCoordinator {
            hasCoordinator = CoordinatorBundle.locate() != nil
            show(screen)
        }
    }

    // MARK: Numbers

    func perf(_ session: PageSession) -> PerfSnapshot {
        var perf = session.perf
        perf.recognizer = engine.recognizerInfo
        perf.pageAccelerator = session.accelerator
        return complete(perf, session)
    }

    /// Adds what does not come from a reading.
    func complete(_ perf: PerfSnapshot, _ session: PageSession? = nil) -> PerfSnapshot {
        var perf = perf
        perf.accelerator = engine.accelerator
        if engine.status == .ready { perf.memory.baselineMB = engine.memorySnapshot.baselineMB }
        perf.memory.components = engine.memoryComponents.map { .init(name: $0.name, megabytes: $0.ramMB) }
        if let coordinatorRAM, isCoordinatorLoaded {
            let coreML = (session ?? fullPage).coreMLMegabytes
            perf.memory.components.append(.init(name: "Page coordinator", megabytes: coordinatorRAM + coreML))
        }
        return perf
    }
}
