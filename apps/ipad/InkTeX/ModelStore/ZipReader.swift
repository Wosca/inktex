import Compression
import Foundation
import zlib

enum ZipError: LocalizedError, Equatable {
    case notAZip
    case unsupported(String)
    case unsafePath(String)
    case corrupt(String)

    var errorDescription: String? {
        switch self {
        case .notAZip: return "This file is not a complete zip archive."
        case .unsupported(let what): return "The zip uses a feature the app cannot read: \(what)."
        case .unsafePath(let path): return "The zip holds an unsafe path: \(path)"
        case .corrupt(let path): return "The zip is damaged at \(path)."
        }
    }
}

/// Reads stored and deflated zip entries in small chunks. No zip64, encryption or split archives.
final class ZipReader {
    struct Entry {
        let path: String
        let isDirectory: Bool
        let size: Int
        fileprivate let compressedSize: Int
        fileprivate let crc: UInt32
        fileprivate let isDeflated: Bool
        fileprivate let headerOffset: Int
    }

    private static let chunkSize = 1 << 18

    let entries: [Entry]
    private let file: FileHandle
    /// Entry data has to end before the directory starts.
    private let directoryOffset: Int

    init(url: URL) throws {
        file = try FileHandle(forReadingFrom: url)
        let fileSize = Int(try file.seekToEnd())

        // The end record is last, followed only by a comment of up to 65535 bytes.
        let tailSize = min(fileSize, 22 + 65535)
        try file.seek(toOffset: UInt64(fileSize - tailSize))
        let tail = [UInt8](try file.read(upToCount: tailSize) ?? Data())
        guard tail.count >= 22,
              let end = (0...(tail.count - 22)).last(where: { tail.uint32($0) == 0x0605_4b50 }) else {
            throw ZipError.notAZip
        }
        let count = tail.uint16(end + 10)
        let directorySize = Int(tail.uint32(end + 12))
        directoryOffset = Int(tail.uint32(end + 16))
        guard count != 0xFFFF, directoryOffset != 0xFFFF_FFFF else { throw ZipError.unsupported("zip64") }
        guard directoryOffset + directorySize <= fileSize - tailSize + end else { throw ZipError.notAZip }

        try file.seek(toOffset: UInt64(directoryOffset))
        let directory = [UInt8](try file.read(upToCount: directorySize) ?? Data())
        entries = try Self.parse(directory, count: count)
    }

    deinit { try? file.close() }

    private static func parse(_ bytes: [UInt8], count: Int) throws -> [Entry] {
        var entries: [Entry] = []
        var seen: Set<String> = []
        var at = 0
        for _ in 0..<count {
            guard at + 46 <= bytes.count, bytes.uint32(at) == 0x0201_4b50 else { throw ZipError.notAZip }
            let nameEnd = at + 46 + bytes.uint16(at + 28)
            guard nameEnd <= bytes.count, let path = String(bytes: bytes[(at + 46)..<nameEnd], encoding: .utf8) else {
                throw ZipError.notAZip
            }
            try checkPath(path)
            // The upper half of the external attributes holds the Unix file mode.
            let fileType = (bytes.uint32(at + 38) >> 16) & 0xF000
            guard [0, 0x8000, 0x4000].contains(fileType) else { throw ZipError.unsafePath(path) }
            // Two names that differ only in case are one file on some disks.
            guard seen.insert(path.lowercased()).inserted else { throw ZipError.corrupt(path) }
            guard bytes.uint16(at + 8) & 1 == 0 else { throw ZipError.unsupported("encryption") }
            let method = bytes.uint16(at + 10)
            guard method == 0 || method == 8 else { throw ZipError.unsupported("compression method \(method)") }
            let compressedSize = bytes.uint32(at + 20), size = bytes.uint32(at + 24)
            guard compressedSize != .max, size != .max else { throw ZipError.unsupported("zip64") }

            entries.append(Entry(
                path: path, isDirectory: path.hasSuffix("/"), size: Int(size), compressedSize: Int(compressedSize),
                crc: bytes.uint32(at + 16), isDeflated: method == 8, headerOffset: Int(bytes.uint32(at + 42))))
            at = nameEnd + bytes.uint16(at + 30) + bytes.uint16(at + 32)
        }
        return entries
    }

    /// Accepts only relative paths that stay inside the target folder.
    static func checkPath(_ path: String) throws {
        let parts = path.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
        // A folder's path ends in "/", so its last part is empty.
        let names = parts.last == "" ? parts.dropLast() : parts[...]
        let isSafe = !names.isEmpty && !names.contains { ["", ".", ".."].contains($0) }
        guard isSafe, !path.contains("\\"), !path.contains("\0") else { throw ZipError.unsafePath(path) }
    }

    /// Unpacks everything into `folder`, which must be new and empty.
    func extractAll(to folder: URL) throws {
        let manager = FileManager.default
        for entry in entries {
            let target = folder.appendingPathComponent(entry.path, isDirectory: entry.isDirectory)
            if entry.isDirectory {
                try manager.createDirectory(at: target, withIntermediateDirectories: true)
            } else {
                try manager.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
                try extract(entry, to: target)
            }
        }
    }

    /// Writes one file and checks its size and CRC-32.
    func extract(_ entry: Entry, to target: URL) throws {
        try file.seek(toOffset: UInt64(entry.headerOffset))
        let header = [UInt8](try file.read(upToCount: 30) ?? Data())
        guard header.count == 30, header.uint32(0) == 0x0403_4b50 else { throw ZipError.corrupt(entry.path) }
        let start = entry.headerOffset + 30 + header.uint16(26) + header.uint16(28)
        guard start + entry.compressedSize <= directoryOffset else { throw ZipError.corrupt(entry.path) }
        try file.seek(toOffset: UInt64(start))

        guard FileManager.default.createFile(atPath: target.path, contents: nil) else {
            throw CocoaError(.fileWriteUnknown, userInfo: [NSFilePathErrorKey: target.path])
        }
        let output = try FileHandle(forWritingTo: target)
        defer { try? output.close() }
        var written = 0
        var crc: uLong = 0
        func write(_ data: Data) throws {
            written += data.count
            guard written <= entry.size else { throw ZipError.corrupt(entry.path) }
            crc = data.withUnsafeBytes { crc32(crc, $0.bindMemory(to: Bytef.self).baseAddress, uInt($0.count)) }
            try output.write(contentsOf: data)
        }

        // Compression's "zlib" is raw deflate, which is what zip files hold.
        let inflate = entry.isDeflated ? try OutputFilter(.decompress, using: .zlib) { data in
            if let data, !data.isEmpty { try write(data) }
        } : nil
        var remaining = entry.compressedSize
        do {
            while remaining > 0 {
                try Task.checkCancellation()
                try autoreleasepool {
                    guard let chunk = try file.read(upToCount: min(remaining, Self.chunkSize)), !chunk.isEmpty else {
                        throw ZipError.corrupt(entry.path)
                    }
                    remaining -= chunk.count
                    if let inflate { try inflate.write(chunk) } else { try write(chunk) }
                }
            }
            try inflate?.finalize()
        } catch is FilterError {
            throw ZipError.corrupt(entry.path)
        }
        guard written == entry.size, crc == uLong(entry.crc) else { throw ZipError.corrupt(entry.path) }
    }
}

private extension Array where Element == UInt8 {
    /// Little-endian values, as everywhere in a zip.
    func uint16(_ at: Int) -> Int { Int(self[at]) | Int(self[at + 1]) << 8 }
    func uint32(_ at: Int) -> UInt32 { UInt32(uint16(at)) | UInt32(uint16(at + 2)) << 16 }
}
