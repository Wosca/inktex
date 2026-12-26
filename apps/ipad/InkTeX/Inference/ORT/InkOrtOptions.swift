import Foundation
import os

/// CoreML execution provider settings, passed to ONNX Runtime as strings.
/// Unknown keys or values make session creation throw `InkOrtError.coreML`.
public struct InkOrtCoreMLOptions: Sendable, Equatable {
    public enum ComputeUnits: String, Sendable {
        case all = "ALL", cpuOnly = "CPUOnly", cpuAndGPU = "CPUAndGPU", cpuAndNeuralEngine = "CPUAndNeuralEngine"
    }

    public enum ModelFormat: String, Sendable {
        case mlProgram = "MLProgram", neuralNetwork = "NeuralNetwork"
    }

    /// Raw options by ONNX Runtime name, e.g. `AllowLowPrecisionAccumulationOnGPU`: `"1"`.
    public var values: [String: String]

    public init(_ values: [String: String] = [:]) { self.values = values }

    /// - Parameter cacheDirectory: Keeps compiled models between launches. ONNX Runtime does not notice a changed
    ///   model file, so use one directory per model hash, and create it first.
    public init(
        modelFormat: ModelFormat = .mlProgram, computeUnits: ComputeUnits = .all,
        requireStaticInputShapes: Bool = false, enableOnSubgraphs: Bool = false, cacheDirectory: String? = nil
    ) {
        values = [
            "ModelFormat": modelFormat.rawValue,
            "MLComputeUnits": computeUnits.rawValue,
            "RequireStaticInputShapes": requireStaticInputShapes ? "1" : "0",
            "EnableOnSubgraphs": enableOnSubgraphs ? "1" : "0",
        ]
        values["ModelCacheDirectory"] = cacheDirectory
    }
}

public struct InkOrtSessionOptions: Sendable {
    public enum GraphOptimization: Sendable { case none, basic, extended, layout, all }

    public var graphOptimization = GraphOptimization.all
    /// 0 lets ONNX Runtime choose.
    public var intraOpThreads = 0
    /// Spinning worker threads cut latency but burn battery between runs.
    public var allowSpinning = true
    public var useMemoryPattern = true
    public var useCpuArena = true
    /// Takes memory from the arena in `InkOrtEnv`, shared by all sessions that set this, instead of a private one.
    public var useSharedArena = false
    /// Overrides the environment's log level for this session.
    public var logLevel: InkOrtLogLevel?
    /// Pins symbolic dimensions by name (see `InkOrtSession.inputs`), e.g. `["s54": 512]`.
    public var freeDimensionOverrides: [String: Int] = [:]
    /// Writes the optimised graph to this file while the session is created. See `InkOrtModelCache`.
    public var optimizedModelPath: String?
    /// Raw session config entries, applied last, e.g. `session.use_ort_model_bytes_directly`: `"1"`.
    public var configEntries: [String: String] = [:]
    /// Runs supported nodes on CoreML and the rest on CPU. `nil` means CPU only.
    public var coreML: InkOrtCoreMLOptions?
    /// Needed for `InkOrtSession.graphAssignment()`.
    public var recordGraphAssignment = false

    public init() {}

    /// The caller releases the result.
    func makeHandle() throws -> OpaquePointer {
        let api = OrtRuntime.api
        let handle = try OrtRuntime.make { api.pointee.CreateSessionOptions($0) }
        do {
            let level: GraphOptimizationLevel
            switch graphOptimization {
            case .none: level = ORT_DISABLE_ALL
            case .basic: level = ORT_ENABLE_BASIC
            case .extended: level = ORT_ENABLE_EXTENDED
            case .layout: level = ORT_ENABLE_LAYOUT
            case .all: level = ORT_ENABLE_ALL
            }
            try OrtRuntime.check(api.pointee.SetSessionGraphOptimizationLevel(handle, level))
            guard let threads = Int32(exactly: intraOpThreads), threads >= 0 else {
                throw InkOrtError.invalidArgument("Invalid thread count \(intraOpThreads)")
            }
            try OrtRuntime.check(api.pointee.SetIntraOpNumThreads(handle, threads))
            if !useMemoryPattern { try OrtRuntime.check(api.pointee.DisableMemPattern(handle)) }
            if !useCpuArena { try OrtRuntime.check(api.pointee.DisableCpuMemArena(handle)) }
            if let optimizedModelPath {
                try OrtRuntime.check(api.pointee.SetOptimizedModelFilePath(handle, optimizedModelPath))
            }
            if let logLevel {
                try OrtRuntime.check(api.pointee.SetSessionLogSeverityLevel(handle, Int32(logLevel.rawValue)))
            }
            for (name, size) in freeDimensionOverrides {
                try OrtRuntime.check(api.pointee.AddFreeDimensionOverrideByName(handle, name, Int64(size)))
            }
            var entries = ["session.intra_op.allow_spinning": allowSpinning ? "1" : "0"]
            if useSharedArena { entries["session.use_env_allocators"] = "1" }
            if recordGraphAssignment { entries["session.record_ep_graph_assignment_info"] = "1" }
            for (key, value) in entries.merging(configEntries, uniquingKeysWith: { $1 }) {
                try OrtRuntime.check(api.pointee.AddSessionConfigEntry(handle, key, value))
            }
            if let coreML { try Self.append(coreML, to: handle) }
            return handle
        } catch {
            api.pointee.ReleaseSessionOptions(handle)
            throw error
        }
    }

    private static func append(_ coreML: InkOrtCoreMLOptions, to handle: OpaquePointer) throws {
        let pairs = Array(coreML.values)
        let keys = pairs.map { strdup($0.key) }
        let values = pairs.map { strdup($0.value) }
        defer { (keys + values).forEach { free($0) } }
        do {
            try OrtRuntime.check(OrtRuntime.api.pointee.SessionOptionsAppendExecutionProvider(
                handle, "CoreML", keys.map { UnsafePointer($0) }, values.map { UnsafePointer($0) }, pairs.count))
        } catch let InkOrtError.runtime(code, message) {
            throw InkOrtError.coreML(code: code, message: message)
        }
    }
}

/// Settings and cancellation for one run, or for several runs that should be cancelled together.
public final class InkOrtRunOptions: @unchecked Sendable {
    let handle: OpaquePointer
    private let terminated = OSAllocatedUnfairLock(initialState: false)

    /// - Parameter configEntries: e.g. `memory.enable_memory_arena_shrinkage`: `"cpu:0"` to give arena memory
    ///   back after the run.
    public init(logLevel: InkOrtLogLevel? = nil, configEntries: [String: String] = [:]) throws {
        let api = OrtRuntime.api
        handle = try OrtRuntime.make { api.pointee.CreateRunOptions($0) }
        // `handle` was the last stored property, so a throw from here on runs deinit, which releases it.
        if let logLevel {
            try OrtRuntime.check(api.pointee.RunOptionsSetRunLogSeverityLevel(handle, Int32(logLevel.rawValue)))
        }
        for (key, value) in configEntries {
            try OrtRuntime.check(api.pointee.AddRunConfigEntry(handle, key, value))
        }
    }

    deinit { OrtRuntime.api.pointee.ReleaseRunOptions(handle) }

    /// Stops runs that use these options, from any thread. They throw `InkOrtError.cancelled` once the graph node
    /// that is executing finishes, and later runs throw it immediately. A run past its last node still succeeds.
    public func terminate() {
        terminated.withLock { flag in
            flag = true
            // Setting a flag on a live object cannot fail.
            if let status = OrtRuntime.api.pointee.RunOptionsSetTerminate(handle) {
                OrtRuntime.api.pointee.ReleaseStatus(status)
            }
        }
    }

    public var isTerminated: Bool { terminated.withLock { $0 } }

    /// Makes the options usable again. Call only when no run is using them.
    public func reset() throws {
        try terminated.withLock { flag in
            try OrtRuntime.check(OrtRuntime.api.pointee.RunOptionsUnsetTerminate(handle))
            flag = false
        }
    }
}
