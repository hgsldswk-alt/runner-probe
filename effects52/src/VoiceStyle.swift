import Foundation

struct VoiceFeatures: Codable, Equatable, Sendable {
    let pitch: Float
    let syllables: Float
    let bands: [Float]
    let envelope: [Float]

    var valid: Bool {
        (60...500).contains(pitch) && (0...12).contains(syllables)
            && bands.count == 8 && bands.allSatisfy { (-160...0).contains($0) }
            && envelope.count == 513 && envelope.allSatisfy { (-30...20).contains($0) }
    }
}

struct VoiceStyle: Codable, Equatable, Identifiable, Sendable {
    let id: UUID
    let name: String
    let features: VoiceFeatures

    var valid: Bool {
        !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && name.count <= 32 && !name.unicodeScalars.contains { CharacterSet.controlCharacters.contains($0) }
            && features.valid
    }
}

struct VoicePackage: Codable {
    static let type = "com.hgsldswk.voicechanger.style"
    static let fileExtension = "voicech"
    static let maxBytes = 2_000_000

    let version: Int
    let style: VoiceStyle
    let preview: Data

    init(style: VoiceStyle, preview: Data) {
        self.version = 1
        self.style = style
        self.preview = preview
    }

    var valid: Bool {
        version == 1 && style.valid && (12...1_400_000).contains(preview.count)
            && preview.dropFirst(4).prefix(4).elementsEqual("ftyp".utf8)
    }
}

struct VoiceLibrary: Codable {
    private(set) var styles: [VoiceStyle] = []
    private(set) var trialUsed = false
    private(set) var recent: [Settings] = []

    mutating func add(_ style: VoiceStyle, usingTrial: Bool) -> Bool {
        guard style.valid, !styles.contains(where: { $0.id == style.id }),
              !usingTrial || !trialUsed else { return false }
        styles.insert(style, at: 0)
        if usingTrial { trialUsed = true }
        return true
    }

    mutating func use(_ settings: Settings) {
        guard settings.valid else { return }
        recent.removeAll {
            if let style = settings.style { return $0.style?.id == style.id }
            return $0.style == nil && $0.effect == settings.effect
        }
        recent.insert(settings, at: 0)
        recent = Array(recent.prefix(3))
    }
}
