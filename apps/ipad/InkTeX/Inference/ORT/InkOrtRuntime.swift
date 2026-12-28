import Foundation

/// Mirrors `OrtErrorCode`.
public enum InkOrtErrorCode: UInt32, Sendable {
    case ok = 0, fail, invalidArgument, noSuchFile, noModel, engineError, runtimeException
    case invalidProtobuf, modelLoaded, notImplemented, invalidGraph, epFail
    case modelLoadCanceled, modelRequiresCompilation, notFound
}

public enum InkOrtError: Error, Equatable, Sendable {
    /// ONNX Runtime returned a failure status.
    case runtime(code: InkOrtErrorCode, message: String)
    /// Configuring CoreML, or creating a session that uses it, failed. Retry with `coreML = nil` for CPU.
    case coreML(code: InkOrtErrorCode, message: String)
    /// `InkOrtRunOptions.terminate()` stopped the run.
    case cancelled
    case typeMismatch(name: String?, expected: InkOrtElementType, actual: InkOrtElementType)
    case missingInput(String)
    case unknownInput(String)
    case unknownOutput(String)
    /// Bad shape, count or buffer passed by the caller.
    case invalidArgument(String)
}

extension InkOrtError: LocalizedError {
    public var errorDescription: String? {
        switch self {
        case let .runtime(code, message): return "ONNX Runtime error (\(code)): \(message)"
        case let .coreML(code, message): return "CoreML execution provider error (\(code)): \(message)"
        case .cancelled: return "Inference was cancelled."
        case let .typeMismatch(name, expected, actual):
            return "Tensor \(name.map { "'\($0)' " } ?? "")has type \(actual), expected \(expected)."
        case let .missingInput(name): return "Missing model input '\(name)'."
        case let .unknownInput(name): return "The model has no input '\(name)'."
        case let .unknownOutput(name): return "The model has no output '\(name)'."
        case let .invalidArgument(message): return message
        }
    }
}

/// Mirrors the tensor subset of `ONNXTensorElementDataType`.
public enum InkOrtElementType: UInt32, Sendable {
    /// Anything this layer has no use for (complex, bfloat16, sub-byte types, non-tensors).
    case unsupported = 0
    case float = 1, uint8, int8, uint16, int16, int32, int64, string, bool, float16, double, uint32, uint64

    /// Bytes per element; 0 for types without a fixed-size layout.
    public var byteSize: Int {
        switch self {
        case .unsupported, .string: return 0
        case .uint8, .int8, .bool: return 1
        case .uint16, .int16, .float16: return 2
        case .float, .int32, .uint32: return 4
        case .int64, .double, .uint64: return 8
        }
    }

    init(_ onnx: ONNXTensorElementDataType) {
        self = InkOrtElementType(rawValue: UInt32(onnx.rawValue)) ?? .unsupported
    }

    var onnx: ONNXTensorElementDataType { ONNXTensorElementDataType(rawValue: rawValue) }
}

public enum InkOrtLogLevel: UInt32, Sendable, Comparable {
    case verbose = 0, info, warning, error, fatal

    public static func < (lhs: Self, rhs: Self) -> Bool { lhs.rawValue < rhs.rawValue }
    var onnx: OrtLoggingLevel { OrtLoggingLevel(rawValue: rawValue) }
}

enum OrtRuntime {
    /// The process-wide function table. Headers and library come from the same xcframework, so the
    /// requested API version is always available.
    static let api: UnsafePointer<OrtApi> = {
        guard let base = OrtGetApiBase(), let api = base.pointee.GetApi(UInt32(ORT_API_VERSION)) else {
            preconditionFailure("The linked ONNX Runtime is older than its headers")
        }
        return api
    }()

    static let version = OrtGetApiBase().flatMap { $0.pointee.GetVersionString() }.map { String(cString: $0) } ?? ""

    /// Throws if `status` is an error, and releases it.
    static func check(_ status: OrtStatusPtr?) throws {
        guard let status else { return }
        defer { api.pointee.ReleaseStatus(status) }
        throw InkOrtError.runtime(
            code: InkOrtErrorCode(rawValue: UInt32(api.pointee.GetErrorCode(status).rawValue)) ?? .fail,
            message: api.pointee.GetErrorMessage(status).map { String(cString: $0) } ?? ""
        )
    }

    /// Calls a C API that creates an object, and returns the object.
    static func make(_ body: (UnsafeMutablePointer<OpaquePointer?>) -> OrtStatusPtr?) throws -> OpaquePointer {
        var out: OpaquePointer?
        try check(body(&out))
        guard let out else {
            throw InkOrtError.runtime(code: .fail, message: "ONNX Runtime returned no object")
        }
        return out
    }

    /// Element type and dimensions of an `OrtTensorTypeAndShapeInfo`.
    static func typeAndDims(_ info: OpaquePointer) throws -> (InkOrtElementType, [Int64]) {
        var type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED
        try check(api.pointee.GetTensorElementType(info, &type))
        var rank = 0
        try check(api.pointee.GetDimensionsCount(info, &rank))
        var dims = [Int64](repeating: 0, count: rank)
        try check(api.pointee.GetDimensions(info, &dims, rank))
        return (InkOrtElementType(type), dims)
    }
}
