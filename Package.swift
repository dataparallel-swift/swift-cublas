// swift-tools-version: 6.0
// The swift-tools-version declares the minimum version of Swift required to build this package.

import Foundation
import PackageDescription

let libraryType: Product.Library.LibraryType? = (ProcessInfo.processInfo.environment["BUILD_STATIC_LIBRARIES"] == "true") ? .static : nil

let package = Package(
    name: "swift-cublas",
    products: [
        // Products define the executables and libraries a package produces, making them visible to other packages.
        .library(name: "CUBLAS", type: libraryType, targets: ["CUBLAS"]),
    ],
    dependencies: [
        .package(url: "https://github.com/swiftlang/swift-testing.git", revision: "6.0.3"),
        .package(url: "git@gitlab.com:PassiveLogic/compiler/swift-cuda.git", revision: "0.1"),
    ],
    targets: [
        // Targets are the basic building blocks of a package, defining a module or a test suite.
        // Targets can depend on other targets in this package and products from dependencies.
        .systemLibrary(
            name: "CUBLAS",
            pkgConfig: "cublas-12.2"
        ),
        .testTarget(
            name: "swift-cublas-tests",
            dependencies: [
                "CUBLAS",
                .product(name: "CUDA", package: "swift-cuda"),
                .product(name: "Testing", package: "swift-testing"),
            ]
        ),
    ]
)
