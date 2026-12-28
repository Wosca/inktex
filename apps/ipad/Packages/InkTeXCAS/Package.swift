// swift-tools-version:5.9
import PackageDescription

// The maths engine of the iPad app: parser, computer algebra, step checker. Pure Swift on Foundation, no dependencies,
// so it also builds and tests on Linux with `swift test`.
let package = Package(
    name: "InkTeXCAS",
    platforms: [.iOS(.v17), .macOS(.v13)],
    products: [.library(name: "InkTeXCAS", targets: ["InkTeXCAS"])],
    targets: [
        .target(name: "InkTeXCAS"),
        // Checks lines from standard input and measures the time per step.
        .executableTarget(name: "casprobe", dependencies: ["InkTeXCAS"]),
        .testTarget(name: "InkTeXCASTests", dependencies: ["InkTeXCAS"], resources: [.copy("Pages")]),
    ]
)
