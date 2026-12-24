import Foundation

/// A model the app can offer. Without a `download` it can only be imported from Files.
struct CatalogModel: Identifiable, Equatable {
    struct Download: Equatable {
        let url: URL
        let bytes: Int64
        let sha256: String
    }

    let id: String
    let title: String
    let detail: String
    let kind: InstalledModel.Kind
    let precision: ModelPrecision
    /// Rough RAM use in MB while reading: about 3 times the download for FP16, 1.5 times for INT8.
    let estimatedRAM: Int
    /// The folder inside the zip, and so the folder under `ModelBundleLocator.importedModelsDirectory`.
    let folderName: String
    let download: Download?
}

enum ModelCatalog {
    static let all = [miniFP16, miniINT8, baseFP16, coordinator]

    static let miniFP16 = CatalogModel(
        id: "v4-mini-fp16", title: "InkTeX v4-Mini", detail: "The best choice for most iPads.",
        kind: .recognizer, precision: .fp16, estimatedRAM: 500, folderName: "inktex-v4-mini-onnx-fp16",
        download: release(
            "v0.8.0-inktex-v4-mini/inktex-v4-mini-onnx-fp16.zip", bytes: 171_098_735,
            sha256: "b406d5fdf986a80c800ba4611093761d445f12b694ffdf5d740edced5d9df545"))

    static let miniINT8 = CatalogModel(
        id: "v4-mini-int8", title: "InkTeX v4-Mini", detail: "The smallest download and the least memory.",
        kind: .recognizer, precision: .int8, estimatedRAM: 200, folderName: "inktex-v4-mini-onnx-int8",
        download: release(
            "v0.8.0-inktex-v4-mini/inktex-v4-mini-onnx-int8.zip", bytes: 131_317_798,
            sha256: "4d9fed161046c1172922e9904e1ca86c77c1a175cd669b74fd9d4b0b6c774c95"))

    static let baseFP16 = CatalogModel(
        id: "v4-base-fp16", title: "InkTeX v4 Base", detail: "The full-size model. Slower, and needs more memory.",
        kind: .recognizer, precision: .fp16, estimatedRAM: 1200, folderName: "inktex-v4-onnx-fp16",
        download: release(
            "v0.7.0-inktex-v4/inktex-v4-onnx-fp16.zip", bytes: 403_204_708,
            sha256: "a5691f929e7a463e61816b5f3f4d777e5fd50cdc328e5d195037eda669b9b5a8"))

    /// Not published yet. Once it is, replace `nil` with `release(...)`.
    static let coordinator = CatalogModel(
        id: "coordinator-fp16", title: "Page coordinator", detail: "Finds the equations, boxes and arrows on a full page.",
        kind: .coordinator, precision: .fp16, estimatedRAM: 200, folderName: "inktex-coordinator-v2-onnx-fp16",
        download: nil)

    private static func release(_ path: String, bytes: Int64, sha256: String) -> CatalogModel.Download {
        let url = URL(string: "https://github.com/Wosca/inktex/releases/download/\(path)")!
        return CatalogModel.Download(url: url, bytes: bytes, sha256: sha256)
    }
}
