// swift-tools-version: 5.9
import PackageDescription

// The app links the device XCFrameworks staged by Scripts/prepare-frameworks.sh.
// CMNNInference compiles against the corresponding engine and speech headers.

let package = Package(
    name: "MNNChatCore",
    platforms: [.iOS(.v17)],
    products: [
        .library(name: "MNNChatCore", targets: ["MNNChatCore"]),
    ],
    dependencies: [
        .package(path: "../LocalPackages/Chat"),
        .package(path: "../LocalPackages/MarkdownView"),
        .package(path: "../LocalPackages/MediaPicker"),
        .package(path: "../LocalPackages/SQLite.swift"),
        .package(path: "../LocalPackages/swift-transformers"),
        .package(path: "../LocalPackages/Jinja"),
        .package(path: "../LocalPackages/NetworkImage"),
        .package(path: "../LocalPackages/LRUCache"),
    ],
    targets: [
        .target(
            name: "CMNNInference",
            path: "Sources/CMNNInference",
            publicHeadersPath: "include",
            cxxSettings: [
                .headerSearchPath("provisioned-include"),
            ]
        ),
        .target(
            name: "MNNChatCore",
            dependencies: [
                "CMNNInference",
                .product(name: "ExyteChat", package: "Chat"),
                .product(name: "ExyteMediaPicker", package: "MediaPicker"),
                .product(name: "MarkdownView", package: "MarkdownView"),
                .product(name: "SQLite", package: "SQLite.swift"),
                .product(name: "Transformers", package: "swift-transformers"),
            ],
            resources: [.process("Resources")]
        ),
    ],
    cxxLanguageStandard: .cxx17
)
