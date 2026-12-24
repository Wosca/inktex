import SwiftUI

@main
struct InkTeXApp: App {
    init() {
        // Left over if the app was closed during an install. Not in `ModelStore`: a second window would delete the
        // files of a running download.
        try? FileManager.default.removeItem(at: ModelInstaller().stagingRoot)
    }

    var body: some Scene {
        WindowGroup {
            ContentView()
        }
    }
}
