import Dispatch
import Foundation
import os

/// How two objects on a page relate. Raw values are the names in the coordinator manifest.
enum PageRelationKind: String, CaseIterable, Sendable {
    case nextStep = "next_step", labels, pointsFrom = "points_from", pointsTo = "points_to", encloses, underlines, strikes
    case sideScratchOf = "side_scratch_of"
}

/// What the coordinator found on a page, in terms of stroke and group numbers.
struct PageAnalysis: Sendable, Equatable {
    struct Group: Sendable, Equatable {
        /// Indices into the analysed strokes, in writing order.
        var strokes: [Int]
        var kind: PageObjectKind
    }

    struct Relation: Sendable, Hashable {
        var from: Int
        var to: Int
        var kind: PageRelationKind
    }

    struct Timings: Sendable, Equatable {
        var prepareMs = 0.0
        var visionMs = 0.0
        var strokesMs = 0.0
        var relationsMs = 0.0
        var totalMs: Double { prepareMs + visionMs + strokesMs + relationsMs }
    }

    var groups: [Group] = []
    var relations: [Relation] = []
    var timings = Timings()
}

/// Groups strokes into objects. `PageSession` talks to this, so tests can replace the model.
protocol PageAnalyzing: AnyObject, Sendable {
    /// Every stroke must have a point. Cancelling the calling task throws `CancellationError`.
    func analyze(_ strokes: [RawStroke]) async throws -> PageAnalysis
}

/// Runs the three graphs of the page coordinator. The Python reference is `predict` in
/// `ml/v4/coordinator/eval_diagrams.py`.
actor PageCoordinatorEngine: PageAnalyzing {
    /// Attention memory grows with the square of the stroke count. For 800 strokes the graph needs about 90 MB, or
    /// 390 MB if it was exported before the exporter split the work into blocks.
    static let maxStrokes = 800
    /// Relation memory grows with the square of the group count: about 90 MB for 400 groups, or 750 MB for an older
    /// export.
    static let maxRelatedGroups = 400

    /// Every ordered pair of groups, or none if there are too many to relate.
    static func pairs(groupCount: Int) -> [(Int, Int)] {
        guard groupCount > 1, groupCount <= maxRelatedGroups else { return [] }
        return (0..<groupCount).flatMap { a in (0..<groupCount).filter { $0 != a }.map { (a, $0) } }
    }

    /// Session settings in one place, to tune on a real iPad.
    private enum Tuning {
        static let visionThreads = 4
        static let strokesThreads = 2
        /// Keep this at 1: the graph sums duplicate indices with ScatterND, which is a data race with more.
        static let relationsThreads = 1

        static func options(threads: Int) -> InkOrtSessionOptions {
            var options = InkOrtSessionOptions()
            options.intraOpThreads = threads
            options.allowSpinning = false
            options.useCpuArena = false
            options.useMemoryPattern = false
            return options
        }
    }

    private let manifest: CoordinatorManifest
    private let kinds: [PageObjectKind]
    private let relationKinds: [PageRelationKind]
    /// If there is a Core ML version, this one is loaded only when that does not work.
    private var vision: InkOrtSession?
    private let coreMLVision: CoreMLGraph?
    private let loadVision: () throws -> InkOrtSession
    private let strokes: InkOrtSession
    private let relations: InkOrtSession

    // Model runs block for a long time, so they get a thread of their own instead of one from the shared pool.
    private let queue = DispatchSerialQueue(label: "inktex.page-coordinator", qos: .userInitiated)
    nonisolated var unownedExecutor: UnownedSerialExecutor { queue.asUnownedSerialExecutor() }

    /// Loads the graphs, which blocks for a while. Call it off the main thread.
    init(folder: URL) throws {
        let manifest = try CoordinatorManifest(contentsOf: folder.appendingPathComponent(CoordinatorBundle.manifestName))
        self.manifest = manifest
        kinds = try manifest.classes.map { name in
            guard let kind = Self.kind(ofClass: name) else { throw PageCoordinatorError.unsupportedFormat("class \(name)") }
            return kind
        }
        relationKinds = try manifest.relations.map { name in
            guard let kind = PageRelationKind(rawValue: name) else {
                throw PageCoordinatorError.unsupportedFormat("relation \(name)")
            }
            return kind
        }
        // Published bundles hold one precision; a full export may list several.
        let files = ["fp16", "int8", "fp32"].compactMap { manifest.files[$0] }.first ?? [:]
        func session(_ graph: String, threads: Int) throws -> InkOrtSession {
            guard let file = files[graph]?.file else { throw PageCoordinatorError.incompleteBundle(graph) }
            let url = folder.appendingPathComponent(file)
            guard FileManager.default.fileExists(atPath: url.path) else { throw PageCoordinatorError.incompleteBundle(file) }
            return try InkOrtModelCache.shared.session(modelPath: url.path, options: Tuning.options(threads: threads))
        }
        coreMLVision = Self.coreMLVision(in: folder, manifest)
        loadVision = { try session("vision", threads: Tuning.visionThreads) }
        vision = try coreMLVision == nil ? session("vision", threads: Tuning.visionThreads) : nil
        strokes = try session("strokes", threads: Tuning.strokesThreads)
        relations = try session("relations", threads: Tuning.relationsThreads)
    }

    /// Loads that still run in the background would hold on to the memory.
    deinit { coreMLVision?.releaseMemory() }

    /// RAM of the Core ML vision graph, which is loaded by the first page.
    nonisolated var coreMLMegabytes: Double { coreMLVision?.megabytes ?? 0 }

    /// What Core ML does for the vision graph. `nil` if this model has no Core ML version.
    nonisolated var accelerator: AcceleratorInfo? { coreMLVision?.accelerator }

    private static func coreMLVision(in folder: URL, _ manifest: CoordinatorManifest) -> CoreMLGraph? {
        guard let url = manifest.files["coreml"]?["vision"].map({ folder.appendingPathComponent($0.file) }),
              FileManager.default.fileExists(atPath: url.path) else { return nil }
        do {
            // As fast as the GPU on an M5 Mac, with less memory, and apps may use it in the background.
            return try CoreMLGraph(archive: url, fastUnits: .cpuAndNeuralEngine, usesCPU: true)
        } catch {
            Logger(subsystem: "com.wosca.inktex", category: "coordinator")
                .error("No Core ML vision graph: \(error.localizedDescription, privacy: .public)")
            return nil
        }
    }

    private func featureMaps(of image: PageImage, _ options: InkOrtRunOptions) throws -> [InkOrtValue] {
        let names = ["map_0", "map_1", "map_2"]
        let inputs = try ["image": InkOrtValue(floats: image.pixels, shape: [1, 1, image.height, image.width])]
        // Core ML does not look at the options, neither before a run nor during it.
        if options.isTerminated { throw InkOrtError.cancelled }
        if let maps = coreMLVision?.run("h\(image.height)_w\(image.width)", inputs, outputs: names) {
            if options.isTerminated { throw InkOrtError.cancelled }
            return try names.compactMap { try maps[$0]?.converted(to: .float) }
        }
        // Preparing the file for the first time takes memory, so free some.
        if vision == nil { coreMLVision?.releaseMemory() }
        let session = try vision ?? loadVision()
        vision = session
        return try session.run(inputs: inputs, outputs: names, runOptions: options)
    }

    static func kind(ofClass name: String) -> PageObjectKind? {
        switch name {
        case "math", "math_label": return .equation
        case "prose": return .text
        case "container": return .box
        case "connector": return .arrow
        case "drawing": return .drawing
        case "mark", "scratch": return .mark
        default: return nil
        }
    }

    nonisolated func analyze(_ strokes: [RawStroke]) async throws -> PageAnalysis {
        try await evaluate(strokes).analysis
    }

    /// `analyze` with the raw model outputs, for parity tests.
    nonisolated func evaluate(_ strokes: [RawStroke]) async throws -> PageEvaluation {
        let options = try InkOrtRunOptions()
        return try await withTaskCancellationHandler {
            do {
                return try await run(strokes, options)
            } catch InkOrtError.cancelled {
                throw CancellationError()
            }
        } onCancel: {
            options.terminate()
        }
    }

    private func run(_ page: [RawStroke], _ options: InkOrtRunOptions) throws -> PageEvaluation {
        try autoreleasepool { try runGraphs(page, options) }
    }

    private func runGraphs(_ page: [RawStroke], _ options: InkOrtRunOptions) throws -> PageEvaluation {
        guard !page.isEmpty else { return PageEvaluation() }
        guard page.count <= Self.maxStrokes else {
            throw PageCoordinatorError.tooManyStrokes(page.count, limit: Self.maxStrokes)
        }
        let settings = manifest.preprocessing, count = page.count
        var result = PageEvaluation()

        var clock = Stopwatch()
        let features = PageFeatures(strokes: page, settings: settings)
        let image = PageImage(features: features, settings: settings)
        result.analysis.timings.prepareMs = clock.lap()

        let maps = try featureMaps(of: image, options)
        result.analysis.timings.visionMs = clock.lap()

        let box = features.box, points = settings.visionPointIndices.count
        let outputs = try strokes.run(
            inputs: [
                "map_0": maps[0], "map_1": maps[1], "map_2": maps[2],
                "points": InkOrtValue(floats: image.samplePoints, shape: [1, count, points, 2]),
                "use_vision": InkOrtValue(bools: [true], shape: [1]),
                "shape": InkOrtValue(floats: features.shape, shape: [1, count, settings.nPoints, 4]),
                "geom": InkOrtValue(floats: features.geom, shape: [1, count, 8]),
                "box": InkOrtValue(floats: box, shape: [1, count, 4]),
                "links": InkOrtValue(int64s: features.links, shape: [features.links.count / 2, 2]),
            ],
            outputs: ["class_logits", "link_logits", "states"], runOptions: options)
        result.classLogits = try outputs[0].floats()
        result.linkLogits = try outputs[1].floats()
        result.states = try outputs[2].floats()
        result.groups = Grouping.numbered(Grouping.averageLinkage(
            count: count, links: features.links, probabilities: result.linkLogits.map { Double(sigmoid($0)) },
            threshold: manifest.thresholds.link))
        let classes = Grouping.classes(groups: result.groups, logits: result.classLogits, classCount: kinds.count)
        result.analysis.groups = classes.map { .init(strokes: [], kind: kinds[$0]) }
        for (stroke, group) in result.groups.enumerated() { result.analysis.groups[group].strokes.append(stroke) }
        result.analysis.timings.strokesMs = clock.lap()

        // The graph compares each pair with all others, so it needs all of them.
        let pairs = Self.pairs(groupCount: classes.count)
        guard !pairs.isEmpty else { return result }
        result.relationLogits = try relations.run(
            inputs: [
                "states": InkOrtValue(floats: result.states, shape: [count, result.states.count / count]),
                "box": InkOrtValue(floats: box, shape: [count, 4]),
                "ink": InkOrtValue(floats: features.ink, shape: [count, settings.nInk, 2]),
                "groups": InkOrtValue(int64s: result.groups.map(Int64.init), shape: [count]),
                "pairs": InkOrtValue(int64s: pairs.flatMap { [Int64($0.0), Int64($0.1)] }, shape: [pairs.count, 2]),
            ],
            outputs: ["relation_logits"], runOptions: options)[0].floats()
        for (p, pair) in pairs.enumerated() {
            for (r, kind) in relationKinds.enumerated()
            where Double(sigmoid(result.relationLogits[p * relationKinds.count + r])) > manifest.thresholds.relation {
                result.analysis.relations.append(.init(from: pair.0, to: pair.1, kind: kind))
            }
        }
        result.analysis.timings.relationsMs = clock.lap()
        return result
    }
}

struct PageEvaluation: Sendable {
    var analysis = PageAnalysis()
    var classLogits: [Float] = []
    var linkLogits: [Float] = []
    var states: [Float] = []
    /// Group number per stroke.
    var groups: [Int] = []
    var relationLogits: [Float] = []
}

private func sigmoid(_ x: Float) -> Float { 1 / (1 + expf(-x)) }

private struct Stopwatch {
    private var start = DispatchTime.now().uptimeNanoseconds

    /// Milliseconds since the last lap.
    mutating func lap() -> Double {
        let now = DispatchTime.now().uptimeNanoseconds
        defer { start = now }
        return Double(now - start) / 1e6
    }
}
