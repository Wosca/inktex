import Accelerate
import Foundation

/// Reusable, 64-byte aligned memory that tensors can wrap without copying.
/// Every `InkOrtValue` made from it keeps it alive.
public final class InkOrtBuffer: @unchecked Sendable {
    public let byteCount: Int
    let baseAddress: UnsafeMutableRawPointer

    /// Allocates zeroed memory.
    public init(byteCount: Int) {
        precondition(byteCount >= 0)
        self.byteCount = byteCount
        baseAddress = .allocate(byteCount: max(byteCount, 1), alignment: 64)
        memset(baseAddress, 0, byteCount)
    }

    public convenience init(elementType: InkOrtElementType, count: Int) {
        self.init(byteCount: elementType.byteSize * count)
    }

    deinit { baseAddress.deallocate() }

    /// Do not call while a run that uses this buffer is in flight.
    public func withUnsafeMutableBytes<R>(_ body: (UnsafeMutableRawBufferPointer) throws -> R) rethrows -> R {
        defer { withExtendedLifetime(self) {} }
        return try body(UnsafeMutableRawBufferPointer(start: baseAddress, count: byteCount))
    }
}

/// A tensor. Values returned by a run can be passed straight back as inputs, and outlive their session.
///
/// Concurrent reads are safe. Writes through `withUnsafeMutableBytes` or a wrapped buffer must not overlap
/// a run or a read.
public final class InkOrtValue: @unchecked Sendable {
    public let elementType: InkOrtElementType
    public let shape: [Int]
    public let elementCount: Int
    public var byteCount: Int { elementCount * elementType.byteSize }

    let handle: OpaquePointer
    let data: UnsafeMutableRawPointer?
    /// Keeps wrapped memory alive for as long as the tensor points at it.
    private let owner: AnyObject?

    /// Takes ownership of `handle`, also when it throws.
    init(adopting handle: OpaquePointer, owner: AnyObject? = nil) throws {
        do {
            let info = try OrtRuntime.make { OrtRuntime.api.pointee.GetTensorTypeAndShape(handle, $0) }
            defer { OrtRuntime.api.pointee.ReleaseTensorTypeAndShapeInfo(info) }
            let (type, dims) = try OrtRuntime.typeAndDims(info)
            guard type.byteSize > 0 else {
                throw InkOrtError.runtime(code: .notImplemented, message: "Tensor type is not supported by InkOrtValue")
            }
            var data: UnsafeMutableRawPointer?
            try OrtRuntime.check(OrtRuntime.api.pointee.GetTensorMutableData(handle, &data))
            elementType = type
            shape = dims.map(Int.init)
            elementCount = shape.reduce(1, *)
            self.data = data
            self.handle = handle
            self.owner = owner
        } catch {
            OrtRuntime.api.pointee.ReleaseValue(handle)
            throw error
        }
    }

    deinit { OrtRuntime.api.pointee.ReleaseValue(handle) }

    // MARK: Creating

    /// Copies `floats` into a new tensor of type `.float`, or `.float16` with conversion.
    public convenience init(floats: [Float], shape: [Int], as elementType: InkOrtElementType = .float) throws {
        switch elementType {
        case .float:
            try self.init(copying: floats, elementType: .float, shape: shape)
        case .float16:
            try Self.checkCount(floats.count, shape)
            try self.init(adopting: Self.allocate(.float16, shape))
            try floats.withUnsafeBufferPointer { source in
                guard let from = source.baseAddress, let to = data, elementCount > 0 else { return }
                var input = Self.plane(UnsafeMutableRawPointer(mutating: from), elementCount, 4)
                var output = Self.plane(to, elementCount, 2)
                try Self.checkVImage(vImageConvert_PlanarFtoPlanar16F(&input, &output, 0))
            }
        default:
            throw InkOrtError.typeMismatch(name: nil, expected: .float, actual: elementType)
        }
    }

    public convenience init(int64s: [Int64], shape: [Int]) throws {
        try self.init(copying: int64s, elementType: .int64, shape: shape)
    }

    public convenience init(bools: [Bool], shape: [Int]) throws {
        try self.init(copying: bools, elementType: .bool, shape: shape)
    }

    /// Zero-filled tensor owned by ONNX Runtime. Any dimension may be 0.
    public static func zeros(_ elementType: InkOrtElementType, shape: [Int]) throws -> InkOrtValue {
        let value = try InkOrtValue(adopting: allocate(elementType, shape))
        if let data = value.data, value.byteCount > 0 { memset(data, 0, value.byteCount) }
        return value
    }

    /// Wraps part of `buffer` without copying. The buffer may be larger than the tensor.
    public convenience init(
        wrapping buffer: InkOrtBuffer, byteOffset: Int = 0, elementType: InkOrtElementType, shape: [Int]
    ) throws {
        guard byteOffset >= 0, byteOffset <= buffer.byteCount else {
            throw InkOrtError.invalidArgument("Offset \(byteOffset) is outside a \(buffer.byteCount)-byte buffer")
        }
        try self.init(
            wrapping: UnsafeMutableRawBufferPointer(
                start: buffer.baseAddress + byteOffset, count: buffer.byteCount - byteOffset),
            owner: buffer, elementType: elementType, shape: shape
        )
    }

    /// Wraps foreign memory (an `MTLBuffer`'s contents, a mapped file) without copying. `owner` is retained
    /// and must keep `memory` valid and in place for as long as it lives.
    public convenience init(
        wrapping memory: UnsafeMutableRawBufferPointer, owner: AnyObject,
        elementType: InkOrtElementType, shape: [Int]
    ) throws {
        let bytes = try Self.validatedCount(elementType, shape) * elementType.byteSize
        guard bytes <= memory.count, let base = memory.baseAddress else {
            throw InkOrtError.invalidArgument("Shape \(shape) needs \(bytes) bytes, the buffer has \(memory.count)")
        }
        guard Int(bitPattern: base) % elementType.byteSize == 0 else {
            throw InkOrtError.invalidArgument("Buffer is not aligned for \(elementType)")
        }
        let info = try OrtRuntime.make {
            OrtRuntime.api.pointee.CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, $0)
        }
        // The tensor copies the memory info, so it can go right away.
        defer { OrtRuntime.api.pointee.ReleaseMemoryInfo(info) }
        let dims = shape.map(Int64.init)
        let handle = try OrtRuntime.make {
            OrtRuntime.api.pointee.CreateTensorWithDataAsOrtValue(
                info, base, bytes, dims, dims.count, elementType.onnx, $0)
        }
        try self.init(adopting: handle, owner: owner)
    }

    // MARK: Reading

    /// Copies the elements out, converting `.float16`. Throws `typeMismatch` for other types.
    public func floats() throws -> [Float] {
        try checkIsFloatingPoint()
        return try [Float](unsafeUninitializedCapacity: elementCount) { buffer, count in
            try copyFloats(into: buffer)
            count = elementCount
        }
    }

    /// Allocation-free `floats()`. `destination` needs room for `elementCount` values.
    public func copyFloats(into destination: UnsafeMutableBufferPointer<Float>) throws {
        try checkIsFloatingPoint()
        guard destination.count >= elementCount else {
            throw InkOrtError.invalidArgument("Destination holds \(destination.count) of \(elementCount) values")
        }
        guard elementCount > 0, let from = data, let to = destination.baseAddress else { return }
        if elementType == .float {
            memcpy(to, from, byteCount)
        } else {
            var input = Self.plane(from, elementCount, 2)
            var output = Self.plane(UnsafeMutableRawPointer(to), elementCount, 4)
            try Self.checkVImage(vImageConvert_Planar16FtoPlanarF(&input, &output, 0))
        }
        withExtendedLifetime(self) {}
    }

    /// This value, or a copy of another floating-point type. In `.bool`, anything above 0.5 is true.
    func converted(to type: InkOrtElementType) throws -> InkOrtValue {
        if type == elementType { return self }
        if type == .bool { return try InkOrtValue(bools: floats().map { $0 > 0.5 }, shape: shape) }
        return try InkOrtValue(floats: floats(), shape: shape, as: type)
    }

    public func int64s() throws -> [Int64] { try copyElements(.int64) }
    public func bools() throws -> [Bool] {
        // Read as bytes: a Bool that is neither 0 nor 1 would be undefined behaviour in Swift.
        guard elementType == .bool else {
            throw InkOrtError.typeMismatch(name: nil, expected: .bool, actual: elementType)
        }
        return withUnsafeBytes { $0.map { $0 != 0 } }
    }

    /// Zero-copy read. The pointer is valid only inside `body`; it is empty for zero-length tensors.
    public func withUnsafeBytes<R>(_ body: (UnsafeRawBufferPointer) throws -> R) rethrows -> R {
        try withUnsafeMutableBytes { try body(UnsafeRawBufferPointer($0)) }
    }

    /// Zero-copy write. Do not call while a run that uses this value is in flight.
    public func withUnsafeMutableBytes<R>(_ body: (UnsafeMutableRawBufferPointer) throws -> R) rethrows -> R {
        defer { withExtendedLifetime(self) {} }
        return try body(UnsafeMutableRawBufferPointer(start: byteCount > 0 ? data : nil, count: data == nil ? 0 : byteCount))
    }

    // MARK: Helpers

    private convenience init<Element>(copying elements: [Element], elementType: InkOrtElementType, shape: [Int]) throws {
        assert(MemoryLayout<Element>.stride == elementType.byteSize)
        try Self.checkCount(elements.count, shape)
        try self.init(adopting: Self.allocate(elementType, shape))
        elements.withUnsafeBytes { source in
            if let from = source.baseAddress, let data, byteCount > 0 { memcpy(data, from, byteCount) }
        }
    }

    private static func allocate(_ elementType: InkOrtElementType, _ shape: [Int]) throws -> OpaquePointer {
        _ = try validatedCount(elementType, shape)
        // The default allocator is a process-wide singleton that must not be released.
        var allocator: UnsafeMutablePointer<OrtAllocator>?
        try OrtRuntime.check(OrtRuntime.api.pointee.GetAllocatorWithDefaultOptions(&allocator))
        let dims = shape.map(Int64.init)
        return try OrtRuntime.make {
            OrtRuntime.api.pointee.CreateTensorAsOrtValue(allocator, dims, dims.count, elementType.onnx, $0)
        }
    }

    private static func validatedCount(_ elementType: InkOrtElementType, _ shape: [Int]) throws -> Int {
        guard elementType.byteSize > 0 else {
            throw InkOrtError.invalidArgument("Cannot create tensors of type \(elementType)")
        }
        var count = 1
        for dim in shape {
            let (product, overflow) = count.multipliedReportingOverflow(by: dim)
            guard dim >= 0, !overflow else { throw InkOrtError.invalidArgument("Invalid shape \(shape)") }
            count = product
        }
        guard !count.multipliedReportingOverflow(by: elementType.byteSize).overflow else {
            throw InkOrtError.invalidArgument("Invalid shape \(shape)")
        }
        return count
    }

    private static func checkCount(_ count: Int, _ shape: [Int]) throws {
        guard try validatedCount(.int64, shape) == count else {
            throw InkOrtError.invalidArgument("\(count) values do not fill shape \(shape)")
        }
    }

    private func copyElements<Element>(_ expected: InkOrtElementType) throws -> [Element] {
        guard elementType == expected else {
            throw InkOrtError.typeMismatch(name: nil, expected: expected, actual: elementType)
        }
        return withUnsafeBytes { Array($0.bindMemory(to: Element.self)) }
    }

    private func checkIsFloatingPoint() throws {
        guard elementType == .float || elementType == .float16 else {
            throw InkOrtError.typeMismatch(name: nil, expected: .float, actual: elementType)
        }
    }

    private static func plane(_ data: UnsafeMutableRawPointer, _ count: Int, _ stride: Int) -> vImage_Buffer {
        vImage_Buffer(data: data, height: 1, width: vImagePixelCount(count), rowBytes: count * stride)
    }

    private static func checkVImage(_ error: vImage_Error) throws {
        guard error == kvImageNoError else {
            throw InkOrtError.runtime(code: .fail, message: "vImage float16 conversion failed (\(error))")
        }
    }
}
