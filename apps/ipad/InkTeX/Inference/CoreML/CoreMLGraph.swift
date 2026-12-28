import CoreML
import Foundation
import os
import UIKit

/// Runs one graph of a model bundle natively in Core ML, from the zip that `ml/v3/export_coreml_v3.py` writes.
///
/// The package has one function per input size. Each is compared with values from PyTorch before it is used, because
/// some processors fail without an error: in a simulator, ONNX Runtime's Core ML provider returned only zeros. The GPU
/// or Neural Engine gets ready in the background, which takes seconds the first time, and takes over when it passes the
/// check. Later runs only get a quick look for zeros and NaN.
///
/// `run` returns `nil` whenever this device or size is not covered, and also until then unless `usesCPU` is set. The
/// caller then uses ONNX Runtime.
final class CoreMLGraph: @unchecked Sendable {
    struct Check: Decodable {
        struct Input: Decodable {
            let type: String
            let shape: [Int]
            let low, high: Double?
            let onesFrom: Int?

            enum CodingKeys: String, CodingKey { case type, shape, low, high, onesFrom = "ones_from" }

            /// Same as `filled` in the exporter.
            func values() -> [Float] {
                (0..<shape.reduce(1, *)).map { index in
                    if let onesFrom { return index >= onesFrom ? 1 : 0 }
                    let unit = Double(UInt32(truncatingIfNeeded: (index + 1) &* 2_654_435_761)) / 4_294_967_296
                    let low = low ?? 0
                    return Float(low + ((high ?? 0) - low) * unit)
                }
            }
        }

        struct Output: Decodable {
            let at: [Int]
            let values: [Float]
        }

        let inputs: [String: Input]
        let outputs: [String: Output]
    }

    enum Failure: LocalizedError {
        case wrongValues(String, Double)
        case badTensor(String)
        case failedRun(String)
        case inBackground

        var errorDescription: String? {
            switch self {
            case let .wrongValues(name, error): return "Output \(name) differs from PyTorch by \(String(format: "%.0f%%", 100 * error))"
            case let .badTensor(name): return "Tensor \(name) has an unexpected type or shape"
            case let .failedRun(name): return "Output \(name) is all zeros or not finite"
            case .inBackground: return "The app may not use the GPU in the background"
            }
        }
    }

    /// A function on one kind of processor.
    private struct Slot {
        var model: MLModel?
        var megabytes = 0.0
        var isLoading = false
        /// The values were right once, so the check need not run again after an eviction.
        var passed = false
        /// The values were wrong, or it failed too often. Stays until the bundle is loaded again.
        var isRefused = false
        /// Failures since the last good run that may pass, such as errors while loading.
        var errors = 0

        mutating func unload() { (model, megabytes) = (nil, 0) }
    }

    private struct Function {
        var cpu = Slot(), fast = Slot()
        var lastUse = 0
        var isLoaded: Bool { cpu.model != nil || fast.model != nil }
    }

    /// Largest relative error of the check values. FP16 costs about 0.01; a failing processor is far beyond this.
    static let tolerance = 0.1
    private static let maximumErrors = 3
    private static let modelName = "model.mlmodelc", checkName = "check.json"
    private static let logger = Logger(subsystem: "com.wosca.inktex", category: "coreml")

    /// Bridges the wait with Core ML on the CPU. The encoder takes 2 s per size to load there the first time, longer
    /// than ONNX Runtime needs for the whole equation, but the page's vision graph gets by with 0.2 s.
    private let usesCPU: Bool
    /// How many sizes stay loaded.
    private let maximumLoaded: Int
    private let folder: URL
    private let checks: [String: Check]
    private let fastUnits: MLComputeUnits
    private let background = DispatchQueue(label: "inktex.coreml", qos: .utility)
    private let lock = NSLock()
    private var functions: [String: Function] = [:]
    private var uses = 0
    /// Failures before any size worked. Such a device or simulator probably runs none, and each attempt takes a second.
    private var fastFailures = 0
    /// Raised by `releaseMemory`, so that a model that was still loading then is dropped.
    private var generation = 0
    private var isInBackground = false
    /// The last run was on the fast processor.
    private var lastRunWasFast = false
    /// Raised whenever the app goes to the background, where a GPU run may fail, perhaps without an error.
    private var departures = 0
    private var observers: [NSObjectProtocol] = []

    /// Unpacks and compiles the package the first time, which takes a few seconds. `nil` below iOS 18, which cannot
    /// choose between functions.
    init?(
        archive: URL, fastUnits: MLComputeUnits, usesCPU: Bool, maximumLoaded: Int = 3, cache: InkOrtModelCache = .shared
    ) throws {
        guard #available(iOS 18, macOS 15, *) else { return nil }
        folder = try cache.folder(for: archive) { target in
            let unpacked = target.appendingPathComponent("unpacked", isDirectory: true)
            try FileManager.default.createDirectory(at: unpacked, withIntermediateDirectories: true)
            try ZipReader(url: archive).extractAll(to: unpacked)
            let items = try FileManager.default.contentsOfDirectory(at: unpacked, includingPropertiesForKeys: nil)
            guard let package = items.first(where: { $0.pathExtension == "mlpackage" }) else {
                throw CocoaError(.fileReadCorruptFile)
            }
            let compiled = try MLModel.compileModel(at: package)
            try FileManager.default.moveItem(at: compiled, to: target.appendingPathComponent(Self.modelName))
            try FileManager.default.moveItem(
                at: unpacked.appendingPathComponent(Self.checkName), to: target.appendingPathComponent(Self.checkName))
            try FileManager.default.removeItem(at: unpacked)
        }
        checks = try JSONDecoder().decode(
            [String: Check].self, from: Data(contentsOf: folder.appendingPathComponent(Self.checkName)))
        self.fastUnits = fastUnits
        self.usesCPU = usesCPU
        self.maximumLoaded = maximumLoaded
        observe(UIApplication.didEnterBackgroundNotification) {
            $0.isInBackground = true
            $0.departures += 1
        }
        observe(UIApplication.willEnterForegroundNotification) {
            $0.isInBackground = false
            $0.fastFailures = 0
            for name in Array($0.functions.keys) { $0.functions[name]?.fast.errors = 0 }
        }
    }

    deinit { observers.forEach(NotificationCenter.default.removeObserver) }

    private func observe(_ name: Notification.Name, _ change: @escaping (CoreMLGraph) -> Void) {
        observers.append(NotificationCenter.default.addObserver(forName: name, object: nil, queue: nil) { [weak self] _ in
            guard let self else { return }
            lock.withLock { change(self) }
        })
    }

    // MARK: Running

    /// Floating-point outputs are FP16. Inputs the package does not have are ignored. Not for concurrent use.
    func run(_ function: String, _ inputs: [String: InkOrtValue], outputs: [String]) -> [String: InkOrtValue]? {
        var isFast = false
        defer { lock.withLock { lastRunWasFast = isFast } }
        guard let check = checks[function] else { return nil }
        do {
            let features = try MLDictionaryFeatureProvider(dictionary: Dictionary(uniqueKeysWithValues: check.inputs.map { name, spec in
                guard let value = inputs[name], value.shape == spec.shape else { throw Failure.badTensor(name) }
                return (name, try Self.array(value, type: spec.type))
            }))
            if let fast = fastModel(function) {
                do {
                    let result = try predict(fast, features, outputs, on: fastUnits)
                    lock.withLock {
                        functions[function]?.fast.errors = 0
                        // Left from a run that failed.
                        functions[function]?.cpu.unload()
                    }
                    isFast = true
                    return result
                } catch {
                    if case Failure.inBackground? = error as? Failure {} else { lock.withLock { countFailedRun(function) } }
                    Self.logger.error("\(function, privacy: .public) not on units \(self.fastUnits.rawValue): \(error.localizedDescription, privacy: .public)")
                }
            }
            guard usesCPU, let cpu = cpuModel(function) else { return nil }
            return try predict(cpu, features, outputs, on: .cpuOnly)
        } catch {
            Self.logger.error("\(function, privacy: .public): \(error.localizedDescription, privacy: .public)")
            return nil
        }
    }

    /// Drops the model, so that the next use loads a new one, until it failed too often. Call with the lock held.
    private func countFailedRun(_ name: String) {
        functions[name]?.fast.unload()
        functions[name]?.fast.errors += 1
        if functions[name]?.fast.errors ?? 0 >= Self.maximumErrors { functions[name]?.fast.isRefused = true }
    }

    /// Throws instead of returning outputs that cannot be right.
    private func predict(
        _ model: MLModel, _ inputs: MLFeatureProvider, _ names: [String], on units: MLComputeUnits
    ) throws -> [String: InkOrtValue] {
        let before = lock.withLock { departures }
        let outputs = try autoreleasepool {
            let result = try model.prediction(from: inputs)
            return try Dictionary(uniqueKeysWithValues: names.map { name in
                guard let array = result.featureValue(for: name)?.multiArrayValue else { throw Failure.badTensor(name) }
                return (name, try Self.value(array, name: name))
            })
        }
        guard units != .cpuAndGPU || lock.withLock({ departures == before && !isInBackground }) else { throw Failure.inBackground }
        for (name, value) in outputs where !Self.isPlausible(value) { throw Failure.failedRun(name) }
        return outputs
    }

    /// False if an FP16 tensor has infinities or NaN, or is all zeros. A mask, which has two dimensions, may be zero.
    static func isPlausible(_ value: InkOrtValue) -> Bool {
        let largest = value.withUnsafeBytes { $0.bindMemory(to: UInt16.self).reduce(0) { max($0, $1 & 0x7FFF) } }
        return largest < 0x7C00 && (largest > 0 || value.shape.count < 3)
    }

    /// The model for the fast processor, or `nil` while it gets ready or if it failed the check.
    private func fastModel(_ name: String) -> MLModel? {
        let (model, start) = lock.withLock { () -> (MLModel?, Int?) in
            uses += 1
            var function = functions[name] ?? Function()
            defer { functions[name] = function }
            function.lastUse = uses
            guard fastUnits != .cpuOnly, !(fastUnits == .cpuAndGPU && isInBackground) else { return (nil, nil) }
            if let model = function.fast.model { return (model, nil) }
            if function.fast.isRefused || function.fast.isLoading || fastFailures >= Self.maximumErrors { return (nil, nil) }
            function.fast.isLoading = true
            return (nil, generation)
        }
        // Even a size that was loaded before takes most of a second.
        if let start { background.async { [weak self] in self?.prepareFast(name, generation: start) } }
        return model
    }

    private func prepareFast(_ name: String, generation start: Int) {
        let isWanted = lock.withLock { () -> Bool in
            guard generation == start else { return false }
            let newer = functions.values.filter { $0.lastUse > functions[name]?.lastUse ?? 0 }
            if newer.count < maximumLoaded { return true }
            // It would be dropped at once. Its next use asks again.
            functions[name]?.fast.isLoading = false
            return false
        }
        if isWanted { _ = load(name, \.fast, generation: start) }
    }

    private func cpuModel(_ name: String) -> MLModel? {
        let (slot, start) = lock.withLock { (functions[name]?.cpu ?? Slot(), generation) }
        if slot.isRefused { return nil }
        return slot.model ?? load(name, \.cpu, generation: start)
    }

    /// Loads a function, compares it with PyTorch the first time, and keeps it unless `generation` changed meanwhile.
    private func load(_ name: String, _ path: WritableKeyPath<Function, Slot>, generation start: Int) -> MLModel? {
        guard #available(iOS 18, macOS 15, *), let check = checks[name] else { return nil }
        let units = path == \.fast ? fastUnits : .cpuOnly
        let passed = lock.withLock { () -> Bool in
            // Before loading, so that the old ones do not add to the peak.
            let others = functions.filter { $0.key != name && $0.value.isLoaded }.sorted { $0.value.lastUse > $1.value.lastUse }
            for (other, _) in others.dropFirst(maximumLoaded - 1) {
                functions[other]?.cpu.unload()
                functions[other]?.fast.unload()
            }
            return functions[name]?[keyPath: path].passed ?? false
        }
        var result = Slot(passed: passed)
        do {
            let before = MemoryMonitor.physicalFootprintMB()
            let configuration = MLModelConfiguration()
            configuration.computeUnits = units
            configuration.functionName = name
            let model = try MLModel(contentsOf: folder.appendingPathComponent(Self.modelName), configuration: configuration)
            if !passed { try verify(model, check, on: units) }
            result = Slot(model: model, megabytes: max(0, MemoryMonitor.physicalFootprintMB() - before), passed: true)
            Self.logger.info("\(name, privacy: .public) is ready on units \(units.rawValue)")
        } catch {
            let isWrong = if case Failure.wrongValues? = error as? Failure { true } else { false }
            Self.logger.error("""
                \(name, privacy: .public) \(isWrong ? "refused" : "failed", privacy: .public) on units \(units.rawValue): \
                \(error.localizedDescription, privacy: .public)
                """)
            result.isRefused = isWrong
        }
        return lock.withLock {
            result.errors = functions[name]?[keyPath: path].errors ?? 0
            if result.model == nil {
                result.errors += 1
                if result.errors >= Self.maximumErrors { result.isRefused = true }
                if path == \.fast, !isInBackground, !functions.values.contains(where: { $0.fast.passed }) { fastFailures += 1 }
            }
            guard generation == start else { return result.model }
            if path == \.fast {
                functions[name]?.fast = result
                if result.model != nil { functions[name]?.cpu.unload() }
            } else if functions[name]?.fast.model == nil {
                functions[name]?.cpu = result
            } else {
                // The fast one got ready first.
                functions[name]?.cpu.passed = result.passed
            }
            return result.model
        }
    }

    private func verify(_ model: MLModel, _ check: Check, on units: MLComputeUnits) throws {
        let inputs = try MLDictionaryFeatureProvider(dictionary: check.inputs.mapValues { spec in
            try Self.array(InkOrtValue(floats: spec.values(), shape: spec.shape), type: spec.type)
        })
        let outputs: [String: InkOrtValue]
        do {
            outputs = try predict(model, inputs, Array(check.outputs.keys), on: units)
        } catch Failure.failedRun(let name) {
            throw Failure.wrongValues(name, .infinity)
        }
        for (name, output) in outputs {
            guard let expected = check.outputs[name] else { continue }
            let error = try Self.error(output.floats(), expected)
            guard error <= Self.tolerance else { throw Failure.wrongValues(name, error) }
        }
    }

    /// Relative L2 error of the check values. Infinite for anything that is not finite.
    static func error(_ output: [Float], _ expected: Check.Output) -> Double {
        var difference = 0.0, size = 0.0
        for (index, value) in zip(expected.at, expected.values) {
            guard output.indices.contains(index), output[index].isFinite else { return .infinity }
            difference += pow(Double(output[index] - value), 2)
            size += pow(Double(value), 2)
        }
        return size > 0 ? (difference / size).squareRoot() : difference.squareRoot()
    }

    /// Frees all loaded functions and stops waiting ones. They come back when they are needed.
    func releaseMemory() {
        lock.withLock {
            generation += 1
            lastRunWasFast = false
            for name in Array(functions.keys) {
                functions[name]?.cpu.unload()
                functions[name]?.fast.unload()
                functions[name]?.fast.isLoading = false
            }
        }
    }

    /// Whether the fast processor runs this size, for tests. `nil` while that is open.
    func isFast(_ function: String) -> Bool? {
        lock.withLock {
            guard let slot = functions[function]?.fast else { return nil }
            if slot.isRefused { return false }
            return slot.passed ? true : fastFailures >= Self.maximumErrors ? false : nil
        }
    }

    /// What the fast processor does at the moment, for display.
    var accelerator: AcceleratorInfo {
        lock.withLock {
            let slots = functions.values.map(\.fast)
            let state: AcceleratorInfo.State = if !Self.isHere(fastUnits) { .refused }
                else if lastRunWasFast { .active }
                else if slots.contains(where: \.isLoading) { .preparing }
                else if fastFailures >= Self.maximumErrors || !slots.isEmpty && slots.allSatisfy(\.isRefused) { .refused }
                else { .idle }
            return AcceleratorInfo(unit: fastUnits == .cpuAndGPU ? .gpu : .neuralEngine, state: state)
        }
    }

    /// Core ML takes the CPU without a word where the processor asked for is missing, as in the simulator.
    private static func isHere(_ units: MLComputeUnits) -> Bool {
        devices.contains {
            switch $0 {
            case .gpu: units == .cpuAndGPU
            case .neuralEngine: units != .cpuAndGPU
            default: false
            }
        }
    }

    private static let devices = MLComputeDevice.allComputeDevices

    /// The loaded sizes, with one entry for each processor that has them.
    var loaded: [String] {
        lock.withLock { functions.flatMap { name, f in [f.cpu, f.fast].filter { $0.model != nil }.map { _ in name } } }.sorted()
    }

    /// RAM of the loaded functions, roughly: other work at the same time counts too.
    var megabytes: Double { lock.withLock { functions.values.reduce(0) { $0 + $1.cpu.megabytes + $1.fast.megabytes } } }

    // MARK: Tensors

    private static func array(_ value: InkOrtValue, type: String) throws -> MLMultiArray {
        let isInteger = type == "int32"
        let array = try MLMultiArray(shape: value.shape.map { $0 as NSNumber }, dataType: isInteger ? .int32 : .float32)
        let numbers: [Float]
        switch value.elementType {
        case .float, .float16: numbers = try value.floats()
        case .bool: numbers = try value.bools().map { $0 ? 1 : 0 }
        case .int64: numbers = try value.int64s().map { Float($0) }
        default: throw Failure.badTensor(type)
        }
        // A new array has no gaps between its rows.
        array.withUnsafeMutableBytes { bytes, _ in
            if isInteger {
                _ = bytes.bindMemory(to: Int32.self).update(fromContentsOf: numbers.map { Int32($0) })
            } else {
                numbers.withUnsafeBytes { bytes.copyMemory(from: $0) }
            }
        }
        return array
    }

    private static func value(_ array: MLMultiArray, name: String) throws -> InkOrtValue {
        guard array.dataType == .float16 else { throw Failure.badTensor(name) }
        let shape = array.shape.map(\.intValue), size = 2
        let value = try InkOrtValue.zeros(.float16, shape: shape)
        guard let columns = shape.last, value.byteCount > 0 else { return value }
        try array.withUnsafeBytes { source in
            let strides = array.strides.map(\.intValue)
            // The GPU and the Neural Engine may pad rows.
            guard strides.last == 1 || columns == 1 else { throw Failure.badTensor(name) }
            value.withUnsafeMutableBytes { target in
                var index = [Int](repeating: 0, count: shape.count - 1)
                for row in 0..<value.elementCount / columns {
                    let offset = zip(index, strides).reduce(0) { $0 + $1.0 * $1.1 }
                    memcpy(target.baseAddress! + row * columns * size, source.baseAddress! + offset * size, columns * size)
                    for axis in index.indices.reversed() {
                        index[axis] += 1
                        if index[axis] < shape[axis] { break }
                        index[axis] = 0
                    }
                }
            }
        }
        return value
    }
}
