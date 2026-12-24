import Foundation

public enum InkOrtDimension: Equatable, Sendable {
    case fixed(Int)
    /// A named size, or `nil` when the model does not name it.
    case symbolic(String?)
}

public struct InkOrtTensorInfo: Equatable, Sendable {
    public let name: String
    public let elementType: InkOrtElementType
    public let shape: [InkOrtDimension]
}

/// Nodes that one execution provider runs as a unit. CoreML has one entry per compiled partition; the CPU
/// provider has one per node.
public struct InkOrtGraphPartition: Sendable {
    public let provider: String
    public let operatorTypes: [String]
}

/// A loaded model. Runs may come from any thread; ONNX Runtime allows them to overlap.
public final class InkOrtSession: @unchecked Sendable {
    /// In model order.
    public let inputs: [InkOrtTensorInfo]
    /// In model order.
    public let outputs: [InkOrtTensorInfo]

    private let handle: OpaquePointer
    private let inputTypes: [String: InkOrtElementType]
    private let outputNames: Set<String>
    /// Model bytes that the session may keep reading, see `init(mappingModelPath:options:)`.
    private let modelBytes: NSData?

    public convenience init(modelPath: String, options: InkOrtSessionOptions = .init()) throws {
        try self.init(options: options, modelBytes: nil) { env, options, out in
            OrtRuntime.api.pointee.CreateSession(env, modelPath, options, out)
        }
    }

    /// Memory-maps the file and keeps it mapped while the session lives. Use it for `.ort` files together with
    /// `session.use_ort_model_bytes_directly` and `session.use_ort_model_bytes_for_initializers`, so that weights
    /// stay clean file-backed pages.
    public convenience init(mappingModelPath path: String, options: InkOrtSessionOptions = .init()) throws {
        let bytes = try NSData(contentsOfFile: path, options: .alwaysMapped)
        try self.init(options: options, modelBytes: bytes) { env, options, out in
            OrtRuntime.api.pointee.CreateSessionFromArray(env, bytes.bytes, bytes.length, options, out)
        }
    }

    private init(
        options: InkOrtSessionOptions, modelBytes: NSData?,
        create: (OpaquePointer, OpaquePointer, UnsafeMutablePointer<OpaquePointer?>) -> OrtStatusPtr?
    ) throws {
        let api = OrtRuntime.api
        let env = try InkOrtEnv.shared.handle()
        let optionsHandle = try options.makeHandle()
        defer { api.pointee.ReleaseSessionOptions(optionsHandle) }
        let handle: OpaquePointer
        do {
            handle = try OrtRuntime.make { create(env, optionsHandle, $0) }
        } catch let InkOrtError.runtime(code, message) where options.coreML != nil && code != .noSuchFile {
            throw InkOrtError.coreML(code: code, message: message)
        }
        do {
            inputs = try Self.describe(handle, api.pointee.SessionGetInputCount, api.pointee.SessionGetInputName,
                                       api.pointee.SessionGetInputTypeInfo)
            outputs = try Self.describe(handle, api.pointee.SessionGetOutputCount, api.pointee.SessionGetOutputName,
                                        api.pointee.SessionGetOutputTypeInfo)
        } catch {
            api.pointee.ReleaseSession(handle)
            throw error
        }
        self.handle = handle
        self.modelBytes = modelBytes
        inputTypes = Dictionary(uniqueKeysWithValues: inputs.map { ($0.name, $0.elementType) })
        outputNames = Set(outputs.map(\.name))
    }

    deinit { OrtRuntime.api.pointee.ReleaseSession(handle) }

    // MARK: Running

    /// Runs the model and returns the requested outputs in order.
    /// - Throws: `InkOrtError.cancelled` if `runOptions` was terminated.
    public func run(
        inputs: [String: InkOrtValue], outputs: [String], runOptions: InkOrtRunOptions? = nil
    ) throws -> [InkOrtValue] {
        var handles = [OpaquePointer?](repeating: nil, count: outputs.count)
        try run(inputs: inputs, outputNames: outputs, outputHandles: &handles, runOptions: runOptions)
        // Adopt every handle before looking at errors, so that none leaks if one is unsupported.
        let values = handles.map { handle in
            Result {
                guard let handle else {
                    throw InkOrtError.runtime(code: .fail, message: "ONNX Runtime returned no output")
                }
                return try InkOrtValue(adopting: handle)
            }
        }
        return try values.map { try $0.get() }
    }

    /// Runs the model and writes into existing tensors, which must have the exact output type and shape and must
    /// not share memory with an input.
    public func run(
        inputs: [String: InkOrtValue], into outputs: [String: InkOrtValue], runOptions: InkOrtRunOptions? = nil
    ) throws {
        for (name, output) in outputs {
            if let expected = self.outputs.first(where: { $0.name == name })?.elementType, expected != output.elementType {
                throw InkOrtError.typeMismatch(name: name, expected: expected, actual: output.elementType)
            }
            if let input = inputs.first(where: { Self.overlap($0.value, output) }) {
                throw InkOrtError.invalidArgument("Output '\(name)' shares memory with input '\(input.key)'")
            }
        }
        let names = Array(outputs.keys)
        var handles: [OpaquePointer?] = names.map { outputs[$0]?.handle }
        try run(inputs: inputs, outputNames: names, outputHandles: &handles, runOptions: runOptions)
        withExtendedLifetime(outputs) {}
    }

    private func run(
        inputs: [String: InkOrtValue], outputNames names: [String], outputHandles: inout [OpaquePointer?],
        runOptions: InkOrtRunOptions?
    ) throws {
        if runOptions?.isTerminated == true { throw InkOrtError.cancelled }
        for (name, value) in inputs {
            guard let expected = inputTypes[name] else { throw InkOrtError.unknownInput(name) }
            guard expected == value.elementType else {
                throw InkOrtError.typeMismatch(name: name, expected: expected, actual: value.elementType)
            }
        }
        if let missing = self.inputs.first(where: { inputs[$0.name] == nil }) {
            throw InkOrtError.missingInput(missing.name)
        }
        if let unknown = names.first(where: { !outputNames.contains($0) }) {
            throw InkOrtError.unknownOutput(unknown)
        }

        let pairs = Array(inputs)
        let inputNames = pairs.map { strdup($0.key) }
        let cOutputNames = names.map { strdup($0) }
        defer { (inputNames + cOutputNames).forEach { free($0) } }
        // The C call only sees raw handles, so keep their owners alive across it.
        try withExtendedLifetime((self, inputs, runOptions)) {
            do {
                try OrtRuntime.check(OrtRuntime.api.pointee.Run(
                    handle, runOptions?.handle,
                    inputNames.map { UnsafePointer($0) }, pairs.map { $0.value.handle }, pairs.count,
                    cOutputNames.map { UnsafePointer($0) }, names.count, &outputHandles))
            } catch {
                throw runOptions?.isTerminated == true ? InkOrtError.cancelled : error
            }
        }
    }

    private static func overlap(_ a: InkOrtValue, _ b: InkOrtValue) -> Bool {
        guard let aStart = a.data, let bStart = b.data, a.byteCount > 0, b.byteCount > 0 else { return false }
        return aStart < bStart + b.byteCount && bStart < aStart + a.byteCount
    }

    // MARK: Inspecting

    /// Which provider runs which nodes after graph optimisation. Needs `recordGraphAssignment`.
    public func graphAssignment() throws -> [InkOrtGraphPartition] {
        let api = OrtRuntime.api
        defer { withExtendedLifetime(self) {} }
        var subgraphs: UnsafePointer<OpaquePointer?>?
        var count = 0
        try OrtRuntime.check(api.pointee.Session_GetEpGraphAssignmentInfo(handle, &subgraphs, &count))
        return try UnsafeBufferPointer(start: subgraphs, count: count).map { subgraph in
            var name: UnsafePointer<CChar>?
            try OrtRuntime.check(api.pointee.EpAssignedSubgraph_GetEpName(subgraph, &name))
            var nodes: UnsafePointer<OpaquePointer?>?
            var nodeCount = 0
            try OrtRuntime.check(api.pointee.EpAssignedSubgraph_GetNodes(subgraph, &nodes, &nodeCount))
            let types = try UnsafeBufferPointer(start: nodes, count: nodeCount).map { node in
                var type: UnsafePointer<CChar>?
                try OrtRuntime.check(api.pointee.EpAssignedNode_GetOperatorType(node, &type))
                return type.map { String(cString: $0) } ?? ""
            }
            return InkOrtGraphPartition(provider: name.map { String(cString: $0) } ?? "", operatorTypes: types)
        }
    }

    private static func describe(
        _ session: OpaquePointer,
        _ getCount: (OpaquePointer?, UnsafeMutablePointer<Int>?) -> OrtStatusPtr?,
        _ getName: (OpaquePointer?, Int, UnsafeMutablePointer<OrtAllocator>?,
                    UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?) -> OrtStatusPtr?,
        _ getType: (OpaquePointer?, Int, UnsafeMutablePointer<OpaquePointer?>?) -> OrtStatusPtr?
    ) throws -> [InkOrtTensorInfo] {
        let api = OrtRuntime.api
        var allocator: UnsafeMutablePointer<OrtAllocator>?
        try OrtRuntime.check(api.pointee.GetAllocatorWithDefaultOptions(&allocator))
        var count = 0
        try OrtRuntime.check(getCount(session, &count))
        return try (0..<count).map { index in
            var cName: UnsafeMutablePointer<CChar>?
            try OrtRuntime.check(getName(session, index, allocator, &cName))
            let name = cName.map { String(cString: $0) } ?? ""
            if let cName { try OrtRuntime.check(api.pointee.AllocatorFree(allocator, cName)) }

            let typeInfo = try OrtRuntime.make { getType(session, index, $0) }
            defer { api.pointee.ReleaseTypeInfo(typeInfo) }
            // Borrowed from typeInfo; null for sequences, maps and optionals.
            var tensorInfo: OpaquePointer?
            try OrtRuntime.check(api.pointee.CastTypeInfoToTensorInfo(typeInfo, &tensorInfo))
            guard let tensorInfo else {
                return InkOrtTensorInfo(name: name, elementType: .unsupported, shape: [])
            }
            let (type, dims) = try OrtRuntime.typeAndDims(tensorInfo)
            var symbols = [UnsafePointer<CChar>?](repeating: nil, count: dims.count)
            try OrtRuntime.check(api.pointee.GetSymbolicDimensions(tensorInfo, &symbols, dims.count))
            let shape = zip(dims, symbols).map { dim, symbol -> InkOrtDimension in
                if dim >= 0 { return .fixed(Int(dim)) }
                let symbol = symbol.map { String(cString: $0) } ?? ""
                return .symbolic(symbol.isEmpty ? nil : symbol)
            }
            return InkOrtTensorInfo(name: name, elementType: type, shape: shape)
        }
    }
}
