import Foundation

// Types shared by the recogniser, the page coordinator and the UI.

public enum ModelPrecision: String, Codable, Sendable, CaseIterable {
    case fp32, fp16, int8

    public var title: String { rawValue.uppercased() }
}

public enum ComputeProvider: String, Codable, Sendable {
    case cpu = "CPU"
    case coreML = "CoreML"
    case mixed = "CoreML+CPU"
}

/// Recognition runs twice per pen-up: a fast greedy reading, then a refined one (beam, R2L rescoring, LM).
public enum RecognitionPhase: String, Sendable {
    case greedy, refined
}

/// Milliseconds spent in each stage of one reading. A stage that did not run is 0.
public struct RecognitionTimings: Sendable, Equatable {
    public var preprocessMs = 0.0
    public var encodeMs = 0.0
    public var decodeMs = 0.0
    public var r2lMs = 0.0
    public var lmMs = 0.0
    public var totalMs = 0.0
    /// Runs of the decoder graph, so `decodeMs / decodeSteps` is the time per token.
    public var decodeSteps = 0

    public init() {}

    public var msPerToken: Double? { decodeSteps > 0 ? decodeMs / Double(decodeSteps) : nil }
}

/// One equation as read by the recogniser.
public struct EquationReading: Sendable, Equatable {
    public var latex: String
    public var confidence: Float
    public var phase: RecognitionPhase
    public var timings: RecognitionTimings
    /// The refined text differs from the greedy text.
    public var changedFromGreedy: Bool
    /// Other readings that are nearly as likely, best first. The checker tries them before it calls a step wrong.
    public var alternatives: [String]

    public init(
        latex: String, confidence: Float, phase: RecognitionPhase, timings: RecognitionTimings, changedFromGreedy: Bool,
        alternatives: [String] = []
    ) {
        self.latex = latex
        self.confidence = confidence
        self.phase = phase
        self.timings = timings
        self.changedFromGreedy = changedFromGreedy
        self.alternatives = alternatives
    }
}

/// Reads one equation at a time. Implementations run off the main thread and queue concurrent calls.
/// Cancelling the calling task stops the model run and throws `CancellationError`.
public protocol EquationRecognizing: AnyObject, Sendable {
    func readGreedy(_ strokes: [RawStroke]) async throws -> EquationReading
    /// Reuses the encoder output of an earlier `readGreedy` on the same strokes while that is still cached.
    func readRefined(_ strokes: [RawStroke]) async throws -> EquationReading
    /// Frees what only `live` readings use. Called before a page is analysed.
    func releaseGPU()
}

public extension EquationRecognizing {
    func releaseGPU() {}
}

/// The loaded recogniser, for display.
public struct RecognizerInfo: Sendable, Equatable {
    public var name: String
    public var precision: ModelPrecision?
    public var provider: ComputeProvider

    public init(name: String, precision: ModelPrecision?, provider: ComputeProvider) {
        self.name = name
        self.precision = precision
        self.provider = provider
    }
}

/// What Core ML does for one model, as its graph itself knows it.
public struct AcceleratorInfo: Sendable, Equatable {
    public enum Unit: String, Sendable { case gpu = "GPU", neuralEngine = "Neural Engine" }

    public enum State: Sendable {
        /// Not asked for since the model was loaded or its memory was freed.
        case idle
        case preparing
        /// It did the last run.
        case active
        /// It failed, or its values were wrong. The CPU does the work.
        case refused
    }

    public var unit: Unit
    public var state: State

    /// Which processors did the last run, for the performance display.
    public var runsOn: String { state == .active ? "\(unit.rawValue) + CPU" : "CPU" }

    public var summary: String {
        switch state {
        case .idle: return "\(unit.rawValue), not used yet"
        case .preparing: return "CPU, until the \(unit.rawValue) is ready"
        case .active: return unit.rawValue
        case .refused: return "CPU, the \(unit.rawValue) does not run it"
        }
    }

    public init(unit: Unit, state: State) { (self.unit, self.state) = (unit, state) }
}

/// The app's RAM at the points that matter for a full page. `nil` if not measured.
public struct MemoryStages: Sendable, Equatable {
    public struct Component: Sendable, Equatable {
        public let name: String
        public let megabytes: Double
    }

    /// Before any model was loaded.
    public var baselineMB: Double?
    /// With the page model loaded, before the first page.
    public var loadedMB: Double?
    /// Highest footprint while the last page was analysed and read.
    public var pagePeakMB: Double?
    /// After that, with freed memory given back.
    public var trimmedMB: Double?
    /// What each loaded model holds between runs.
    public var components: [Component] = []
}

/// Everything the performance HUD shows. `nil` means not measured.
public struct PerfSnapshot: Sendable, Equatable {
    public var coordinatorMs: Double?
    public var timings: RecognitionTimings?
    public var cacheHits: Int?
    public var cacheMisses: Int?
    public var footprintMB = 0.0
    /// Highest footprint since launch.
    public var peakMB = 0.0
    public var memory = MemoryStages()
    public var recognizer: RecognizerInfo?
    /// Core ML for the equation model and for the page model. `nil` if that model has no Core ML version.
    public var accelerator: AcceleratorInfo?
    public var pageAccelerator: AcceleratorInfo?
    public var phase = RecognitionPhase.greedy
    public var greedyConfidence: Float?
    public var refinedConfidence: Float?
    public var changedFromGreedy = false
    /// The last check of the whole page, and how many lines it looked at.
    public var checkMs: Double?
    public var checkedLines: Int?

    public init() {}
}

/// What a group of strokes on a page is, as shown to the user.
public enum PageObjectKind: String, CaseIterable, Codable, Sendable {
    case equation, text, box, arrow, drawing, mark
}

/// A recorded example that plays back on the canvas. Files live in `Resources/Demos`, listed by `index.json`.
public struct InkDemo: Decodable, Identifiable, Sendable, Equatable {
    public enum Mode: String, Decodable, Sendable { case equation, page }

    public let id: String
    public let title: String
    public let subtitle: String
    public let mode: Mode
    /// Size of the drawing in points.
    public let width: Double
    public let height: Double
    public let attribution: String
    /// The LaTeX a correct reading gives, one entry per equation.
    public let expected: [String]
    /// Strokes of `[x, y, t]`, with `t` in milliseconds from the start of the demo.
    public let strokes: [[[Double]]]

    public var rawStrokes: [RawStroke] {
        strokes.map { stroke in
            RawStroke(points: stroke.map { RawStrokePoint(x: $0[0], y: $0[1], timeMs: $0.count > 2 ? $0[2] : nil) })
        }
    }
}

public enum CoordinatorBundle {
    public static let manifestName = "coordinator_manifest.json"

    /// The installed coordinator folder: from `Documents/models/*`, else `Documents/*`, else the app bundle.
    public static func locate() -> URL? {
        let roots = [
            ModelBundleLocator.importedModelsDirectory, ModelBundleLocator.documentsDirectory, Bundle.main.resourceURL,
        ]
        return roots.lazy.compactMap { $0 }.compactMap(newest).first
    }

    /// The coordinator folder in `root` that was installed last. Installing creates the folder anew.
    static func newest(in root: URL) -> URL? {
        let folders = (try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: [.creationDateKey])) ?? []
        func installed(_ folder: URL) -> Date {
            (try? folder.resourceValues(forKeys: [.creationDateKey]))?.creationDate ?? .distantPast
        }
        return folders
            .filter { FileManager.default.fileExists(atPath: $0.appendingPathComponent(manifestName).path) }
            .max { (installed($0), $1.path) < (installed($1), $0.path) }
    }
}
