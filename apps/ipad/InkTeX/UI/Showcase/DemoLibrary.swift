import Foundation

/// The recorded examples in `Resources/Demos`.
enum DemoLibrary {
    static var bundledFolder: URL? { Bundle.main.url(forResource: "Demos", withExtension: nil) }

    static func load(from folder: URL) throws -> [InkDemo] {
        let decoder = JSONDecoder()
        let names = try decoder.decode([String].self, from: Data(contentsOf: folder.appendingPathComponent("index.json")))
        return try names.map { name in
            let demo = try decoder.decode(InkDemo.self, from: Data(contentsOf: folder.appendingPathComponent(name)))
            // Playback needs a time for every point.
            let isPlayable = !demo.strokes.isEmpty && demo.strokes.allSatisfy { stroke in
                !stroke.isEmpty && stroke.allSatisfy { $0.count == 3 }
            }
            guard isPlayable else { throw CocoaError(.fileReadCorruptFile, userInfo: [NSFilePathErrorKey: name]) }
            return demo
        }
    }
}
