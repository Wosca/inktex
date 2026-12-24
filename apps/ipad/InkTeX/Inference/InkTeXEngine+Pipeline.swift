import Foundation

// Stub: the engine work replaces these with real implementations and keeps the signatures.
extension InkTeXEngine {
    /// Reads equations with the loaded v3-format model. `nil` until one is loaded.
    var equationRecognizer: (any EquationRecognizing)? { nil }

    var recognizerInfo: RecognizerInfo? { nil }

    /// Cancels running work and frees the model.
    func unloadModel() {}
}
