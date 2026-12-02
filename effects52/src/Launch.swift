import Foundation

enum Launch {
    static let freePeriod = false
    static var seed: Bool { debugFlag("-seed") }
    static var screenshots: Bool { seed && debugFlag("-store-shots") }
    static var skipFirstPaywall: Bool { debugFlag("-skip-first-paywall") }
    static var seedPro: Bool { seed && debugFlag("-seed-pro") }
    static var seedVoiceImport: Bool { seed && debugFlag("-seed-voice-import") }
    static var shotHome: Bool { screenshots && debugFlag("-shot-home") }
    static var shotEditor: Bool { screenshots && debugFlag("-shot-editor") }
    static var shotVideo: Bool { screenshots && debugFlag("-shot-video") }

    private static func debugFlag(_ name: String) -> Bool {
        #if DEBUG
        return ProcessInfo.processInfo.arguments.contains(name)
        #else
        return false
        #endif
    }
}

enum L {
    static func t(_ key: String) -> String { NSLocalizedString(key, comment: "") }
    static func f(_ key: String, _ values: CVarArg...) -> String {
        String(format: t(key), locale: Locale.current, arguments: values)
    }
    static func time(_ duration: Double) -> String {
        let seconds = Int(max(0, duration.isFinite ? duration : 0))
        return String(format: "%02d:%02d", seconds / 60, seconds % 60)
    }
}
