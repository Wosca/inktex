import Foundation

/// Hands the same page model to every page, so that it is in memory once however many pages use it.
final class SharedCoordinator: @unchecked Sendable {
    private let lock = NSLock()
    private weak var engine: PageCoordinatorEngine?
    private var folder: URL?

    var isLoaded: Bool { lock.withLock { engine != nil } }

    /// Loads the installed model unless a page has it already. `nil` if none is installed. Blocks for a while.
    func load() throws -> (any PageAnalyzing)? {
        guard let installed = CoordinatorBundle.locate() else { return nil }
        return try lock.withLock {
            if let engine, folder == installed { return engine }
            let new = try PageCoordinatorEngine(folder: installed)
            (engine, folder) = (new, installed)
            return new
        }
    }

    /// The next page loads the model anew, because another one was installed.
    func forget() { lock.withLock { (engine, folder) = (nil, nil) } }
}

/// Finds lines without the page model: whatever stands on one level is one equation. No boxes, no arrows.
final class LineAnalyzer: PageAnalyzing {
    func analyze(_ strokes: [RawStroke]) async throws -> PageAnalysis {
        let lines = LineSegmenter.segment(strokes.map { $0.points.map { TPoint($0.x, $0.y) } })
        try Task.checkCancellation()
        return PageAnalysis(groups: lines.map { .init(strokes: $0, kind: .equation) })
    }
}
