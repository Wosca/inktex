import Foundation

extension InkTeXEngine {
    /// Reads equations with the loaded v3-format model. `nil` until one is loaded.
    var equationRecognizer: (any EquationRecognizing)? { readerV3 }

    /// What Core ML does for the loaded model. `nil` if the model has no Core ML version.
    var accelerator: AcceleratorInfo? { readerV3?.accelerator }

    /// Models from before v3 are here, but nobody chose one.
    var hasOnlyOlderModels: Bool { status == .missingModel && !availableBundles.isEmpty }

    var recognizerInfo: RecognizerInfo? {
        if let readerV3 { return readerV3.facts.info }
        guard status == .ready, let bundle = loadedBundle else { return nil }
        return RecognizerInfo(
            name: bundle.manifest.modelName, precision: ModelPrecision(rawValue: bundle.manifest.quantization ?? "fp32"),
            provider: memorySnapshot.components.contains(where: \.coreMLEnabled) ? .mixed : .cpu)
    }
}
