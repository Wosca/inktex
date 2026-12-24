import Foundation

// Stub: the page work replaces the body and keeps these signatures.
@MainActor
final class PageSession: ObservableObject {
    enum Status: Equatable { case missingModel, loading, ready, failed(String) }

    @Published private(set) var status = Status.missingModel
    @Published private(set) var perf = PerfSnapshot()

    /// `recognizer` is asked again for each equation, so swapping the model needs no new session.
    init(recognizer: @escaping @MainActor () -> (any EquationRecognizing)?) {}

    /// Loads the installed coordinator, or reloads it after an install or removal.
    func load() async {}
    func unload() {}

    /// The page now holds exactly these strokes. Call on every change; the session debounces.
    func strokesChanged(_ strokes: [RawStroke]) {}

    /// Reads every equation again, for example after the recogniser changed.
    func invalidateReadings() {}
}
