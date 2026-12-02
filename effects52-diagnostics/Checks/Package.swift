// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "EffectsAudioChecks",
    platforms: [.macOS("15.0")],
    targets: [
        .target(name: "VoiceChanger"),
        .testTarget(name: "VoiceChangerTests", dependencies: ["VoiceChanger"])
    ]
)
