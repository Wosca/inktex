import Foundation

/// `inkforge_manifest.json`, written by apps/ipad/tools/export_inkforge_bundle.py.
struct InkForgeManifest: Decodable {
    struct FileEntry: Decodable { let file: String; let sha256: String?; let bytes: Int? }
    struct Config: Decodable {
        let dModel: Int, nHeads: Int, headDim: Int, decLayers: Int, mdnComponents: Int, styleDim: Int
        let coordClip: Double, absXClip: Double, absYClip: Double, sigmaMin: Double, maxSteps: Int
    }
    struct Sampling: Decodable {
        let temperature: Double, cfgScale: Double, penTemperature: Double, jumpTempScale: Double, minP: Double
        let candidates: Int
    }
    struct Tokenizer: Decodable {
        let tokens: [String]
        let spellFunctions: String?
        let padId: Int, bosId: Int, eosId: Int, unkId: Int
    }
    struct Timing: Decodable { let noise: Double?; let writerSpread: Double? }

    let format: String
    let modelName: String
    let files: [String: FileEntry]
    let config: Config
    let sampling: Sampling
    let tokenizer: Tokenizer
    let neatStyle: [Float]
    let timing: Timing?

    static let fileName = "inkforge_manifest.json"

    static func load(from directory: URL) throws -> InkForgeManifest {
        let data = try Data(contentsOf: directory.appendingPathComponent(fileName))
        let dec = JSONDecoder()
        dec.keyDecodingStrategy = .convertFromSnakeCase
        let m = try dec.decode(InkForgeManifest.self, from: data)
        guard m.format == "inkforge-ipad-v1" else {
            throw NSError(domain: "InkTeX.Tutor", code: 20,
                          userInfo: [NSLocalizedDescriptionKey: "Unsupported InkForge bundle format \(m.format)"])
        }
        return m
    }

    func makeTokenizer() -> InkForgeTokenizer {
        InkForgeTokenizer(tokens: tokenizer.tokens, spellFunctions: tokenizer.spellFunctions, padId: tokenizer.padId,
                          bosId: tokenizer.bosId, eosId: tokenizer.eosId, unkId: tokenizer.unkId)
    }

    func makeSampling() -> InkForgeSamplingConfig {
        var s = InkForgeSamplingConfig()
        s.temperature = sampling.temperature
        s.cfgScale = sampling.cfgScale
        s.penTemperature = sampling.penTemperature
        s.jumpTempScale = sampling.jumpTempScale
        s.minP = sampling.minP
        s.mdnComponents = config.mdnComponents
        s.sigmaMin = config.sigmaMin
        s.coordClip = config.coordClip
        s.absXClip = config.absXClip
        s.absYClip = config.absYClip
        return s
    }
}
