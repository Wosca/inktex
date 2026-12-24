import Foundation
import os

/// The ONNX Runtime environment, one per process and never released.
///
/// ONNX Runtime itself keeps a single reference-counted environment. If the legacy engine creates its
/// `ORTEnv` first, this class joins that one: sessions work the same, but log lines go to ONNX Runtime's
/// default sink instead of `logHandler`.
public final class InkOrtEnv: @unchecked Sendable {
    public typealias LogHandler = @Sendable (_ level: InkOrtLogLevel, _ category: String, _ message: String) -> Void

    public static let shared = InkOrtEnv()

    private struct State {
        var level = InkOrtLogLevel.warning
        var handler: LogHandler?
    }

    private static let state = OSAllocatedUnfairLock(initialState: State())
    private static let logger = Logger(subsystem: "com.wosca.inktex", category: "onnxruntime")
    private let result: Result<OpaquePointer, Error>

    private init() {
        result = Result {
            try OrtRuntime.make {
                OrtRuntime.api.pointee.CreateEnvWithCustomLogger(
                    { _, severity, category, _, _, message in
                        InkOrtEnv.log(
                            InkOrtLogLevel(rawValue: UInt32(severity.rawValue)) ?? .error,
                            category.map { String(cString: $0) } ?? "",
                            message.map { String(cString: $0) } ?? ""
                        )
                    },
                    nil, InkOrtLogLevel.warning.onnx, "inktex", $0
                )
            }
        }
    }

    func handle() throws -> OpaquePointer { try result.get() }

    /// Minimum severity for sessions that do not set their own. Applies to sessions created afterwards.
    public var logLevel: InkOrtLogLevel { Self.state.withLock { $0.level } }

    public func setLogLevel(_ level: InkOrtLogLevel) throws {
        try OrtRuntime.check(OrtRuntime.api.pointee.UpdateEnvWithCustomLogLevel(handle(), level.onnx))
        Self.state.withLock { $0.level = level }
    }

    /// Receives log lines in place of the unified log. Called on arbitrary threads.
    public func setLogHandler(_ handler: LogHandler?) {
        Self.state.withLock { $0.handler = handler }
    }

    private static func log(_ level: InkOrtLogLevel, _ category: String, _ message: String) {
        if let handler = state.withLock({ $0.handler }) {
            handler(level, category, message)
            return
        }
        switch level {
        case .verbose, .info: logger.debug("\(category, privacy: .public): \(message, privacy: .public)")
        case .warning: logger.warning("\(category, privacy: .public): \(message, privacy: .public)")
        case .error, .fatal: logger.error("\(category, privacy: .public): \(message, privacy: .public)")
        }
    }
}
