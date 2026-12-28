import InkTeXCAS
import SwiftUI

@main
struct InkTeXApp: App {
    init() {
        FirstStart.prepare()
        // Left over if the app was closed during an install. Not in `ModelStore`: a second window would delete the
        // files of a running download.
        try? FileManager.default.removeItem(at: ModelInstaller().stagingRoot)
        // The first check of a page would otherwise spend its time on building the checker's tables.
        Task.detached(priority: .utility) { StepChecker.prepare() }
    }

    var body: some Scene {
        WindowGroup {
            AppRootView()
        }
    }
}
