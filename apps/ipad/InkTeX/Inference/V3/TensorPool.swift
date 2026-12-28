import Foundation

/// Memory for one model input or output that is used again on every run. Grows when a larger shape comes along.
final class TensorSlot {
    let elementType: InkOrtElementType
    private var buffer: InkOrtBuffer?
    var byteCount: Int { buffer?.byteCount ?? 0 }

    init(_ elementType: InkOrtElementType) { self.elementType = elementType }

    /// A tensor over the slot's memory, with undefined contents. It replaces the slot's previous tensor.
    func tensor(_ shape: [Int]) throws -> InkOrtValue {
        let bytes = shape.reduce(elementType.byteSize, *)
        if let buffer, buffer.byteCount >= bytes {
            return try InkOrtValue(wrapping: buffer, elementType: elementType, shape: shape)
        }
        // Doubling keeps a cache that grows by one token per run from allocating every time.
        let larger = InkOrtBuffer(byteCount: max(bytes, 2 * (buffer?.byteCount ?? 0), 64))
        buffer = larger
        return try InkOrtValue(wrapping: larger, elementType: elementType, shape: shape)
    }

    func tensor<Element>(_ shape: [Int], copying elements: [Element]) throws -> InkOrtValue {
        assert(MemoryLayout<Element>.stride == elementType.byteSize)
        let value = try tensor(shape)
        precondition(value.elementCount == elements.count)
        value.withUnsafeMutableBytes { target in elements.withUnsafeBytes { target.copyMemory(from: $0) } }
        return value
    }

    func release() { buffer = nil }

    /// Frees the memory if it has grown beyond `limit`.
    func trim(toBytes limit: Int) {
        if let buffer, buffer.byteCount > limit { release() }
    }
}

/// The decoder's self-attention cache. Two sets of buffers take turns as input and output, so a decoding step
/// allocates no cache memory.
final class DecoderCache {
    private struct Layer {
        let past, new: String
        let heads, dimension: Int
        let slots: [TensorSlot]
    }

    private let layers: [Layer]
    private var front = 0
    private(set) var rows = 1
    private(set) var length = 0
    /// Keyed by graph input name.
    private(set) var past: [String: InkOrtValue] = [:]
    private var new: [InkOrtValue] = []

    init(decoder: InkOrtSession) throws {
        layers = try decoder.inputs.filter { $0.name.hasPrefix("past_") }.map { info in
            guard info.shape.count == 4, case let .fixed(heads) = info.shape[1], case let .fixed(size) = info.shape[3] else {
                throw InkOrtError.invalidArgument("Unexpected shape of decoder input '\(info.name)'")
            }
            return Layer(
                past: info.name, new: "new_" + info.name.dropFirst("past_".count), heads: heads, dimension: size,
                slots: [TensorSlot(info.elementType), TensorSlot(info.elementType)])
        }
    }

    func reset(rows: Int) throws {
        self.rows = rows
        length = 0
        new = []
        try wrapPast()
    }

    /// Output tensors for a run that adds `tokens` positions, keyed by graph output name.
    func outputs(adding tokens: Int) throws -> [String: InkOrtValue] {
        new = try layers.map { try $0.slots[1 - front].tensor([rows, $0.heads, length + tokens, $0.dimension]) }
        return Dictionary(uniqueKeysWithValues: zip(layers.map(\.new), new))
    }

    /// Makes the last outputs the next inputs. Row `i` continues the old row `parents[i]`.
    func advance(parents: [Int]) throws {
        guard let first = new.first else { return }
        length = first.shape[2]
        if parents == Array(0..<rows) {
            front = 1 - front
            for (layer, value) in zip(layers, new) { past[layer.past] = value }
        } else {
            rows = parents.count
            try wrapPast()
            for (layer, source) in zip(layers, new) {
                guard let target = past[layer.past] else { continue }
                let rowBytes = source.byteCount / source.shape[0]
                source.withUnsafeBytes { from in
                    target.withUnsafeMutableBytes { to in
                        for (row, parent) in parents.enumerated() {
                            memcpy(to.baseAddress! + row * rowBytes, from.baseAddress! + parent * rowBytes, rowBytes)
                        }
                    }
                }
            }
        }
        new = []
    }

    func release() {
        past = [:]
        new = []
        layers.forEach { $0.slots.forEach { $0.release() } }
    }

    /// Call between equations. The next one starts with `reset`.
    func trim(toBytes limit: Int) {
        past = [:]
        new = []
        layers.forEach { $0.slots.forEach { $0.trim(toBytes: limit) } }
    }

    private func wrapPast() throws {
        for layer in layers {
            past[layer.past] = try layer.slots[front].tensor([rows, layer.heads, length, layer.dimension])
        }
    }
}
