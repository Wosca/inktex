import CryptoKit
import Foundation
import os

/// Opens models with their weights memory-mapped from disk instead of copied into RAM.
///
/// ONNX Runtime unpacks FP16 weights to 32 bits and rearranges them for its kernels, all in memory that counts
/// against the app: 290 MB for the v4-Mini encoder. This class lets it do that work once, writes the result to
/// `Caches`, and maps that file from then on. iPadOS can drop such pages at any time, so they do not count.
/// The outputs are the same to the last bit; the price is disk space, about 3.5 times the size of an FP16 model.
///
/// The files fit one device, system and ONNX Runtime version, so the key covers all of them. If anything goes
/// wrong here, the model is opened the ordinary way.
final class InkOrtModelCache: @unchecked Sendable {
    static let shared = InkOrtModelCache(
        root: FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("PreparedModels", isDirectory: true))

    private static let logger = Logger(subsystem: "com.wosca.inktex", category: "modelcache")
    private static let modelName = "model.onnx", weightsName = "weights.bin", temporaryPrefix = "tmp-", sizeName = "size.txt"
    private static let unusedAfter: TimeInterval = 30 * 24 * 3600

    private let root: URL
    private let minimumBytes: Int
    /// Also keeps two models from being prepared at the same time, which would add up their peaks.
    private let lock = NSLock()
    private var didExpire = false
    private var files: FileManager { .default }

    /// - Parameter minimumBytes: Smaller models are opened directly, because there is nothing to gain.
    init(root: URL, minimumBytes: Int = 4 << 20) {
        self.root = root
        self.minimumBytes = minimumBytes
    }

    /// Slow the first time a model is opened, because it is prepared then.
    func session(modelPath: String, options: InkOrtSessionOptions) throws -> InkOrtSession {
        // CoreML keeps its own compiled copy.
        guard options.coreML == nil, let model = ModelFile(path: modelPath), model.bytes >= minimumBytes else {
            return try InkOrtSession(modelPath: modelPath, options: options)
        }
        return try lock.withLock {
            removeExpired()
            let folder = root.appendingPathComponent(model.key + "-" + Self.environmentKey(options), isDirectory: true)
            do {
                if let session = try? open(folder, options) { return session }
                try? files.removeItem(at: folder)
                try prepare(model, in: folder, options)
                return try open(folder, options)
            } catch {
                Self.logger.error("Not file-backed: \(error.localizedDescription, privacy: .public)")
                try? files.removeItem(at: folder)
            }
            return try InkOrtSession(modelPath: modelPath, options: options)
        }
    }

    /// The folder that `prepare` filled for this file, now or in an earlier launch.
    func folder(for file: URL, prepare: (URL) throws -> Void) throws -> URL {
        guard let model = ModelFile(path: file.path) else { throw CocoaError(.fileNoSuchFile) }
        return try lock.withLock {
            removeExpired()
            let folder = root.appendingPathComponent(model.key + "-" + Self.environmentKey(.init()), isDirectory: true)
            // iPadOS may have deleted some of the files.
            let size = try? String(contentsOf: folder.appendingPathComponent(Self.sizeName), encoding: .utf8)
            if size == nil || size != Self.contentSize(of: folder) {
                try makeRoom(for: model, times: 4)
                let temporary = root.appendingPathComponent(Self.temporaryPrefix + UUID().uuidString, isDirectory: true)
                defer { try? files.removeItem(at: temporary) }
                try files.createDirectory(at: temporary, withIntermediateDirectories: true)
                try prepare(temporary)
                try Data(Self.contentSize(of: temporary).utf8).write(to: temporary.appendingPathComponent(Self.sizeName))
                try files.moveItem(at: temporary, to: folder)
            }
            try? files.setAttributes([.modificationDate: Date()], ofItemAtPath: folder.path)
            return folder
        }
    }

    /// Deletes what was prepared for the models in `folder`, which may be deleted as soon as this returns. The work
    /// waits for a model that is being prepared, so it happens in the background. Open sessions keep working.
    func remove(modelsIn folder: URL) {
        let keys = keys(modelsIn: folder)
        guard !keys.isEmpty else { return }
        DispatchQueue.global(qos: .utility).async { self.remove(keys) }
    }

    func keys(modelsIn folder: URL) -> [String] {
        let models = (try? files.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        return models.filter { ["onnx", "zip"].contains($0.pathExtension) }.compactMap { ModelFile(path: $0.path)?.key }
    }

    func remove(_ keys: [String]) {
        lock.withLock {
            for entry in entries() where keys.contains(where: { entry.lastPathComponent.hasPrefix($0 + "-") }) {
                try? files.removeItem(at: entry)
            }
        }
    }

    /// Whether opening this model is quick and takes little memory.
    func isPrepared(_ file: URL) -> Bool {
        guard let key = ModelFile(path: file.path)?.key else { return false }
        return entries().contains { $0.lastPathComponent.hasPrefix(key + "-") }
    }

    /// Number of files and bytes, without the file that records them.
    private static func contentSize(of folder: URL) -> String {
        let sizes = fileSizes(in: folder).filter { $0.key != sizeName }
        return "\(sizes.count) files, \(sizes.reduce(0) { $0 + $1.bytes }) bytes"
    }

    private static func fileSizes(in folder: URL) -> [(key: String, bytes: Int)] {
        let keys: [URLResourceKey] = [.fileSizeKey, .isRegularFileKey]
        let items = FileManager.default.enumerator(at: folder, includingPropertiesForKeys: keys)?.allObjects as? [URL] ?? []
        return items.compactMap { item in
            guard let values = try? item.resourceValues(forKeys: Set(keys)), values.isRegularFile == true else { return nil }
            return (item.lastPathComponent, values.fileSize ?? 0)
        }
    }

    /// Bytes on disk.
    var byteCount: Int {
        Self.fileSizes(in: root).reduce(0) { $0 + $1.bytes }
    }

    // MARK: Preparing

    private func open(_ folder: URL, _ options: InkOrtSessionOptions) throws -> InkOrtSession {
        var options = options
        // The file already holds the optimised graph.
        options.graphOptimization = .none
        options.freeDimensionOverrides = [:]
        let session = try InkOrtSession(modelPath: folder.appendingPathComponent(Self.modelName).path, options: options)
        try? files.setAttributes([.modificationDate: Date()], ofItemAtPath: folder.path)
        return session
    }

    private func prepare(_ model: ModelFile, in folder: URL, _ options: InkOrtSessionOptions) throws {
        try makeRoom(for: model, times: 8)
        let temporary = root.appendingPathComponent(Self.temporaryPrefix + UUID().uuidString, isDirectory: true)
        defer { try? files.removeItem(at: temporary) }
        // Two steps, because one would need the unpacked and the rearranged weights in memory together
        // (500 MB for the encoder instead of 300).
        let optimised = temporary.appendingPathComponent("1", isDirectory: true)
        let packed = temporary.appendingPathComponent("2", isDirectory: true)
        try write(
            modelPath: model.path, to: optimised, options, adding: ["session.disable_prepacking": "1"])
        var final = options
        final.graphOptimization = .none
        final.freeDimensionOverrides = [:]
        try write(
            modelPath: optimised.appendingPathComponent(Self.modelName).path, to: packed, final,
            adding: ["session.save_external_prepacked_constant_initializers": "1"])
        try files.moveItem(at: packed, to: folder)
    }

    private func makeRoom(for model: ModelFile, times factor: Int64) throws {
        // Left from an older system or app version.
        for entry in entries() where entry.lastPathComponent.hasPrefix(model.key + "-") { try? files.removeItem(at: entry) }
        try files.createDirectory(at: root, withIntermediateDirectories: true)
        let free = try root.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
            .volumeAvailableCapacityForImportantUsage ?? 0
        // 0 means unknown, as in some simulators.
        guard free == 0 || free > factor * Int64(model.bytes) else { throw CocoaError(.fileWriteOutOfSpace) }
    }

    /// Once per launch: what a launch that was cut short left behind, and models that nobody opened for a month.
    private func removeExpired() {
        if didExpire { return }
        didExpire = true
        for entry in entries() {
            let used = (try? entry.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate ?? .now
            if entry.lastPathComponent.hasPrefix(Self.temporaryPrefix) || used < .now - Self.unusedAfter {
                try? files.removeItem(at: entry)
            }
        }
    }

    private func write(
        modelPath: String, to folder: URL, _ options: InkOrtSessionOptions, adding entries: [String: String]
    ) throws {
        try files.createDirectory(at: folder, withIntermediateDirectories: true)
        var options = options
        options.optimizedModelPath = folder.appendingPathComponent(Self.modelName).path
        options.useCpuArena = false
        options.useSharedArena = false
        // ONNX Runtime warns that such a file fits only this kind of device, which is the point.
        options.logLevel = .error
        options.configEntries.merge(entries) { $1 }
        options.configEntries["session.optimized_model_external_initializers_file_name"] = Self.weightsName
        options.configEntries["session.optimized_model_external_initializers_min_size_in_bytes"] = "1024"
        _ = try InkOrtSession(modelPath: modelPath, options: options)
    }

    private func entries() -> [URL] {
        (try? files.contentsOfDirectory(at: root, includingPropertiesForKeys: [.contentModificationDateKey])) ?? []
    }

    // MARK: Keys

    private struct ModelFile {
        let path: String
        let bytes: Int
        /// Changes when the file is replaced, but not when an app update moves the app's folders. The file number tells
        /// copies of a file apart, so that removing one does not affect the other.
        let key: String

        init?(path: String) {
            // A bundle can be a symbolic link, which has a size and date of its own.
            let url = URL(fileURLWithPath: path).resolvingSymlinksInPath()
            guard let values = try? FileManager.default.attributesOfItem(atPath: url.path),
                  let bytes = values[.size] as? Int, let date = values[.modificationDate] as? Date else { return nil }
            self.path = path
            self.bytes = bytes
            let number = values[.systemFileNumber] as? Int ?? 0
            key = InkOrtModelCache.hash([url.lastPathComponent, "\(bytes)", "\(date.timeIntervalSince1970)", "\(number)"])
        }
    }

    private static func environmentKey(_ options: InkOrtSessionOptions) -> String {
        var system = utsname()
        uname(&system)
        let machine = withUnsafeBytes(of: &system.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        let dimensions = options.freeDimensionOverrides.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }
        let entries = options.configEntries.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }
        return hash([
            OrtRuntime.version, ProcessInfo.processInfo.operatingSystemVersionString, machine,
            "\(options.graphOptimization)",
        ] + dimensions + entries)
    }

    private static func hash(_ parts: [String]) -> String {
        SHA256.hash(data: Data(parts.joined(separator: "\n").utf8)).prefix(8).map { String(format: "%02x", $0) }.joined()
    }
}
