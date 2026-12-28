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
    /// Most RAM in MB that this model needs, which is on its first launch: about 2.3 times the download for FP16 and 1.5
    /// times for INT8, measured for v4-Mini. Later launches need about half.
    let estimatedRAM: Int
    /// The folder inside the zip, and so the folder under `ModelBundleLocator.importedModelsDirectory`.
    let folderName: String
    let download: Download?
}

enum ModelCatalog {
    static let all = [miniFP16, miniINT8, baseFP16, coordinator]

    static let miniFP16 = CatalogModel(
        id: "v4-mini-fp16", title: "InkTeX v4-Mini", detail: "The best choice for most iPads.",
        kind: .recognizer, precision: .fp16, estimatedRAM: 400, folderName: "inktex-v4-mini-onnx-fp16",
        download: release(
            "v0.8.0-inktex-v4-mini/inktex-v4-mini-onnx-fp16.zip", bytes: 170_304_565,
            sha256: "275dd25e93d16a8fa573d0849a86d366824f3903f2bf30fed096ae2bdfac6a04"))

    static let miniINT8 = CatalogModel(
        id: "v4-mini-int8", title: "InkTeX v4-Mini", detail: "The smallest download and the least memory.",
        kind: .recognizer, precision: .int8, estimatedRAM: 200, folderName: "inktex-v4-mini-onnx-int8",
        download: release(
            "v0.8.0-inktex-v4-mini/inktex-v4-mini-onnx-int8.zip", bytes: 130_775_031,
            sha256: "fc4b95b49ff613b8cc383b80b2db237a8e705ef53eac3c4c307fd781788718a2"))

    static let baseFP16 = CatalogModel(
        id: "v4-base-fp16", title: "InkTeX v4 Base", detail: "The full-size model. Slower, and needs more memory.",
        kind: .recognizer, precision: .fp16, estimatedRAM: 900, folderName: "inktex-v4-onnx-fp16",
        download: release(
            "v0.7.0-inktex-v4/inktex-v4-onnx-fp16.zip", bytes: 401_484_157,
            sha256: "6fbcbe5afdb1db1ef882b103c9883901e6af2e9980a99f5ee20e3af46f34589c"))

    static let coordinator = CatalogModel(
        id: "coordinator-fp16", title: "Page coordinator", detail: "Finds the equations, boxes and arrows on a full page.",
        kind: .coordinator, precision: .fp16, estimatedRAM: 200, folderName: "inktex-coordinator-v2-onnx-fp16",
        download: release(
            "v0.7.0-inktex-v4/inktex-coordinator-v2-onnx-fp16.zip", bytes: 58_582_109,
            sha256: "4d3b4110c60b0917faa3f1ce9ee3549078fe541ca376461079e178d7584ed055"))

    private static func release(_ path: String, bytes: Int64, sha256: String) -> CatalogModel.Download {
        let url = URL(string: "https://github.com/Wosca/inktex/releases/download/\(path)")!
        return CatalogModel.Download(url: url, bytes: bytes, sha256: sha256)
    }
}
