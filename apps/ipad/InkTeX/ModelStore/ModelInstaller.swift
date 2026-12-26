import CryptoKit
import Foundation

struct InstalledModel: Equatable, Sendable {
    enum Kind: Sendable { case recognizer, coordinator }
    let kind: Kind
    let directory: URL
}

enum InstallError: LocalizedError, Equatable {
    case wrongChecksum
    case noManifest
    case unusable(String)
    case damagedFile(String)
    case notEnoughSpace(needed: Int64)

    var errorDescription: String? {
        switch self {
        case .wrongChecksum: return "The download is damaged: its checksum does not match."
        case .noManifest: return "No model found. Choose a zip or folder that holds a manifest."
        case .unusable(let why): return "This model cannot be used: \(why)."
        case .damagedFile(let name): return "\(name) is missing or damaged."
        case .notEnoughSpace(let needed):
            return "Not enough free storage. This needs about \(needed.formatted(.byteCount(style: .file)))."
        }
    }
}

/// Puts a model from a zip or a folder into place. Everything is unpacked and checked in a temporary
/// folder first, so a failed or cancelled install leaves nothing behind and keeps the old copy.
struct ModelInstaller: Sendable {
    var modelsDirectory = ModelBundleLocator.importedModelsDirectory
    var stagingRoot = FileManager.default.temporaryDirectory.appendingPathComponent("ModelInstall", isDirectory: true)
    var freeSpace: @Sendable () -> Int64? = Self.systemFreeSpace

    /// Blocks while it works: call it off the main thread.
    func install(from source: URL, expectedSHA256: String? = nil) throws -> InstalledModel {
        let manager = FileManager.default
        let staging = stagingRoot.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try manager.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? manager.removeItem(at: staging) }

        let isFolder = try source.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true
        let staged: URL
        if isFolder {
            staged = try copyFolder(source, into: staging)
        } else {
            if let expectedSHA256, try Self.sha256(of: source) != expectedSHA256 { throw InstallError.wrongChecksum }
            staged = try unpack(source, into: staging)
        }

        let kind = try verify(staged)
        try Self.excludeFromBackup(staged)
        try Task.checkCancellation()
        return InstalledModel(kind: kind, directory: try moveIntoPlace(staged))
    }

    func checkSpace(_ needed: Int64) throws {
        if let free = freeSpace(), free < needed { throw InstallError.notEnoughSpace(needed: needed) }
    }

    // MARK: - Steps

    private func unpack(_ zip: URL, into staging: URL) throws -> URL {
        let reader = try ZipReader(url: zip)
        try checkSpace(reader.entries.reduce(0) { $0 + Int64($1.size) })
        let name = zip.deletingPathExtension().lastPathComponent
        let folder = staging.appendingPathComponent(name.isEmpty ? "model" : name, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try reader.extractAll(to: folder)
        // Release zips hold one folder; a zip of loose files works too.
        let inner = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
        guard let root = ([folder] + inner).first(where: { BundleManifest.url(in: $0) != nil }) else {
            throw InstallError.noManifest
        }
        return root
    }

    /// Copies the manifest and the model files only, not whatever else is in the folder.
    private func copyFolder(_ source: URL, into staging: URL) throws -> URL {
        let manager = FileManager.default
        guard let manifestURL = BundleManifest.url(in: source) else { throw InstallError.noManifest }
        let manifest = try BundleManifest(url: manifestURL)
        let listed = manifest.files.map(\.name)
        // v1 and v2 manifests do not have to list their files.
        let legacy = manifest.isV3 ? [] : ModelBundleLocator.requiredFilesV1 + ModelBundleLocator.requiredFilesV2
            + ModelBundleLocator.optionalFilesV2
        let names = Set([manifestURL.lastPathComponent] + listed + legacy)
            .filter { manager.fileExists(atPath: source.appendingPathComponent($0).path) }

        let sizes = try names.map { name in
            let values = try source.appendingPathComponent(name).resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            guard values.isRegularFile == true else { throw InstallError.damagedFile(name) }
            return Int64(values.fileSize ?? 0)
        }
        try checkSpace(sizes.reduce(0, +))
        let folder = staging.appendingPathComponent(source.lastPathComponent, isDirectory: true)
        try manager.createDirectory(at: folder, withIntermediateDirectories: true)
        for name in names {
            try Task.checkCancellation()
            try manager.copyItem(at: source.appendingPathComponent(name), to: folder.appendingPathComponent(name))
        }
        return folder
    }

    private func verify(_ folder: URL) throws -> InstalledModel.Kind {
        guard let url = BundleManifest.url(in: folder) else { throw InstallError.noManifest }
        let manifest = try BundleManifest(url: url)
        for file in manifest.files {
            let target = folder.appendingPathComponent(file.name)
            guard let size = try? target.resourceValues(forKeys: [.fileSizeKey]).fileSize else {
                // The locator below decides which files a v1 or v2 bundle can do without.
                if manifest.isV3 { throw InstallError.damagedFile(file.name) }
                continue
            }
            guard size == file.bytes, try Self.sha256(of: target) == file.sha256.lowercased() else {
                throw InstallError.damagedFile(file.name)
            }
        }
        switch manifest.format {
        case "inktex-coordinator-onnx-v1", "inktex-onnx-v3":
            guard !manifest.files.isEmpty else { throw InstallError.unusable("its manifest lists no files") }
        default:
            guard ModelBundleLocator.validateBundle(at: folder, sourceDescription: "") != nil else {
                throw InstallError.unusable("its format is unknown or files are missing")
            }
        }
        return manifest.format == "inktex-coordinator-onnx-v1" ? .coordinator : .recognizer
    }

    private func moveIntoPlace(_ staged: URL) throws -> URL {
        let manager = FileManager.default
        try manager.createDirectory(at: modelsDirectory, withIntermediateDirectories: true)
        let target = modelsDirectory.appendingPathComponent(staged.lastPathComponent, isDirectory: true)
        if manager.fileExists(atPath: target.path) {
            // Swaps the two folders in one step; the old one is deleted with the staging folder.
            guard renamex_np(staged.path, target.path, UInt32(RENAME_SWAP)) == 0 else {
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            InkOrtModelCache.shared.remove(modelsIn: staged)
        } else {
            try manager.moveItem(at: staged, to: target)
        }
        return target
    }

    // MARK: - Helpers

    static func sha256(of url: URL) throws -> String {
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        var hash = SHA256()
        while try autoreleasepool(invoking: {
            try Task.checkCancellation()
            guard let chunk = try file.read(upToCount: 1 << 20), !chunk.isEmpty else { return false }
            hash.update(data: chunk)
            return true
        }) {}
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    static func excludeFromBackup(_ url: URL) throws {
        var url = url
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try url.setResourceValues(values)
    }

    @Sendable static func systemFreeSpace() -> Int64? {
        let home = URL(fileURLWithPath: NSHomeDirectory())
        let keys: Set<URLResourceKey> = [.volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey]
        guard let values = try? home.resourceValues(forKeys: keys) else { return nil }
        // The first value is 0 where the system does not support it, for example in the simulator.
        if let bytes = values.volumeAvailableCapacityForImportantUsage, bytes > 0 { return bytes }
        return values.volumeAvailableCapacity.map(Int64.init)
    }
}

/// The parts every bundle manifest has in common: a format and a list of files with sizes and hashes.
struct BundleManifest {
    struct File: Equatable {
        let name: String
        let bytes: Int
        let sha256: String
    }

    let format: String
    let files: [File]

    /// v3 recognisers and coordinators list every file they need.
    var isV3: Bool { ["inktex-onnx-v3", "inktex-coordinator-onnx-v1"].contains(format) }

    static func url(in folder: URL) -> URL? {
        [CoordinatorBundle.manifestName, "manifest.json"].map(folder.appendingPathComponent)
            .first { FileManager.default.fileExists(atPath: $0.path) }
    }

    init(url: URL) throws {
        let json = try? JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any]
        guard let json, let format = json["format"] as? String else {
            throw InstallError.unusable("its manifest cannot be read")
        }
        self.format = format
        files = try Self.collect(json["files"])
    }

    /// v2 lists files by graph, v3 by precision and then by graph.
    private static func collect(_ value: Any?) throws -> [File] {
        guard let value = value as? [String: Any] else { return [] }
        guard let name = value["file"] as? String else { return try value.values.flatMap(collect) }
        guard !name.contains("/"), let bytes = value["bytes"] as? Int, let sha256 = value["sha256"] as? String else {
            throw InstallError.unusable("its manifest has a bad file entry")
        }
        try ZipReader.checkPath(name)
        return [File(name: name, bytes: bytes, sha256: sha256)]
    }
}
