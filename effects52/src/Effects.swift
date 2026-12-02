import Foundation

enum Effect: String, CaseIterable, Codable, Identifiable, Sendable {
    case chipmunk, robot, deep, alien, echo, reverse
    case phone, radio, monster, choir, speed, slow, cave, underwater
    case distortion, metal, vinyl, walkie, puppet, fan, theater, double, synth, bubbles
    case girl, boy, baby, grandpa, grandma, giant, dwarf
    case ghost, zombie, demon, angel, villain, cyborg, astronaut, helium
    case cat, dog, bird, bee, duck, mouse
    case stadium, church, bathroom, megaphone
    case drunk, whisper, nervous

    enum Category: String, CaseIterable, Identifiable {
        case all, people, fantasy, animals, scenes, fun, effects

        var id: String { rawValue }
        var title: String {
            switch self {
            case .all: return L.t("editor.category.all")
            case .people: return L.t("editor.category.people")
            case .fantasy: return L.t("editor.category.fantasy")
            case .animals: return L.t("editor.category.animals")
            case .scenes: return L.t("editor.category.scenes")
            case .fun: return L.t("editor.category.fun")
            case .effects: return L.t("editor.category.effects")
            }
        }
    }

    var id: String { rawValue }
    var name: String { L.t("effect.\(id)") }
    var detail: String { L.t("effect.\(id).detail") }
    var premium: Bool { !Self.allCases.prefix(6).contains(self) }

    var category: Category {
        switch self {
        case .deep, .girl, .boy, .baby, .grandpa, .grandma, .giant, .dwarf:
            return .people
        case .robot, .alien, .monster, .synth, .ghost, .zombie, .demon, .angel, .villain, .cyborg, .astronaut, .helium:
            return .fantasy
        case .chipmunk, .cat, .dog, .bird, .bee, .duck, .mouse:
            return .animals
        case .cave, .underwater, .theater, .choir, .stadium, .church, .bathroom, .megaphone:
            return .scenes
        case .puppet, .drunk, .whisper, .nervous:
            return .fun
        case .phone, .radio, .walkie, .vinyl, .fan, .metal, .distortion, .bubbles, .double, .speed, .slow, .reverse, .echo:
            return .effects
        }
    }

    var preset: Sound {
        var sound = basePreset
        sound.previewGainDB = min(Sound.maximumBoostDB, measuredPreviewGainDB)
        return sound
    }

    private var measuredPreviewGainDB: Float {
        switch self {
        case .chipmunk: return 6.5
        case .robot: return 9.7
        case .deep: return 6.2
        case .alien: return 5.7
        case .echo: return 4.7
        case .reverse: return 0
        case .phone: return 12.7
        case .radio: return 7.0
        case .monster: return 8.6
        case .choir: return 6.1
        case .speed: return 6.4
        case .slow: return 5.4
        case .cave: return 7.1
        case .underwater: return 6.7
        case .distortion: return 7.1
        case .metal: return 10.6
        case .vinyl: return 5.7
        case .walkie: return 13.1
        case .puppet: return 10.7
        case .fan: return 6.5
        case .theater: return 6.7
        case .double: return 4.7
        case .synth: return 7.3
        case .bubbles: return 6.3
        case .girl: return 6.4
        case .boy: return 6.6
        case .baby: return 7.1
        case .grandpa: return 7.2
        case .grandma: return 6.3
        case .giant: return 7.8
        case .dwarf: return 8.9
        case .ghost: return 9.3
        case .zombie: return 9.2
        case .demon: return 9.1
        case .angel: return 7.6
        case .villain: return 10.4
        case .cyborg: return 9.3
        case .astronaut: return 11.5
        case .helium: return 6.5
        case .cat: return 7.4
        case .dog: return 8.1
        case .bird: return 8.4
        case .bee: return 9.1
        case .duck: return 10.3
        case .mouse: return 7.4
        case .stadium: return 7.3
        case .church: return 8.1
        case .bathroom: return 7.5
        case .megaphone: return 12.5
        case .drunk: return 6.7
        case .whisper: return 10.5
        case .nervous: return 8.7
        }
    }

    private var basePreset: Sound {
        switch self {
        case .chipmunk: return Sound(pitch: 430)
        case .robot: return Sound(pitch: -180, grit: 34, distortion: .electronic, low: 210, high: 5100)
        case .deep: return Sound(pitch: -430, high: 10_500)
        case .alien: return Sound(pitch: 220, grit: 12, distortion: .radio, delay: 11, interval: 0.082)
        case .echo: return Sound(delay: 11, interval: 0.23, feedback: 8)
        case .reverse: return Sound(reversed: true)
        case .phone: return Sound(low: 580, high: 2700)
        case .radio: return Sound(grit: 13, distortion: .radio, low: 220, high: 3900)
        case .monster: return Sound(pitch: -420, grit: 20, distortion: .growl, room: 7, high: 9500)
        case .choir: return Sound(room: 31, hall: .hall, delay: 25, interval: 0.037)
        case .speed: return Sound(pitch: 190, rate: 1.42)
        case .slow: return Sound(pitch: -130, rate: 0.72)
        case .cave: return Sound(room: 22, hall: .cave, delay: 8, interval: 0.22, feedback: 10)
        case .underwater: return Sound(pitch: -210, room: 19, high: 790)
        case .distortion: return Sound(grit: 42, distortion: .growl, high: 7000)
        case .metal: return Sound(grit: 18, distortion: .electronic, delay: 34, interval: 0.018, feedback: 40, low: 420)
        case .vinyl: return Sound(rate: 0.94, grit: 21, distortion: .vinyl, low: 185, high: 5150)
        case .walkie: return Sound(grit: 26, distortion: .radio, low: 720, high: 2250)
        case .puppet: return Sound(pitch: 425, rate: 1.13, low: 390, high: 7500)
        case .fan: return Sound(grit: 32, distortion: .fan, low: 145, high: 4400)
        case .theater: return Sound(room: 44, hall: .hall)
        case .double: return Sound(delay: 48, interval: 0.048, feedback: 7)
        case .synth: return Sound(pitch: 135, grit: 23, distortion: .electronic, delay: 10, interval: 0.042, high: 8800)
        case .bubbles: return Sound(pitch: 205, grit: 14, distortion: .fan, delay: 12, interval: 0.053,
                                    feedback: 21, low: 120, high: 6700)
        case .girl: return Sound(pitch: 345, rate: 1.06, low: 135)
        case .boy: return Sound(pitch: 215, rate: 1.14, high: 11_000)
        case .baby: return Sound(pitch: 465, rate: 1.04, low: 110, wobble: 22, wobbleHz: 3.5)
        case .grandpa: return Sound(pitch: -310, rate: 0.88, high: 9600, wobble: 28, wobbleHz: 2.3)
        case .grandma: return Sound(pitch: 155, rate: 0.89, low: 105, high: 9800, wobble: 37, wobbleHz: 4.2)
        case .giant: return Sound(pitch: -360, rate: 0.90, room: 16, hall: .hall, delay: 7, interval: 0.16, high: 9200)
        case .dwarf: return Sound(pitch: -205, rate: 1.24, low: 175, high: 9400)
        case .ghost: return Sound(pitch: 105, room: 19, hall: .cave, delay: 9, interval: 0.24, feedback: 15,
                                  tremolo: 0.29, tremoloHz: 0.65)
        case .zombie: return Sound(pitch: -380, rate: 0.76, grit: 26, distortion: .growl, low: 95, high: 7500)
        case .demon: return Sound(pitch: -455, rate: 0.93, grit: 24, distortion: .growl, room: 12,
                                  hall: .cave, delay: 9, interval: 0.13, feedback: 16)
        case .angel: return Sound(pitch: 270, room: 24, hall: .cave, delay: 10, interval: 0.042, low: 135)
        case .villain: return Sound(pitch: -300, grit: 13, distortion: .electronic, delay: 10, interval: 0.024, low: 220, high: 6300)
        case .cyborg: return Sound(pitch: -95, grit: 51, distortion: .synth, delay: 33, interval: 0.016, feedback: 23, low: 315, high: 5400, tremolo: 0.29, tremoloHz: 9.2)
        case .astronaut: return Sound(pitch: -70, grit: 16, distortion: .radio, room: 10, delay: 10, interval: 0.064, low: 310, high: 5100)
        case .helium: return Sound(pitch: 490, rate: 1.10, low: 195)
        case .cat: return Sound(pitch: 570, rate: 0.96, low: 400, high: 6900, wobble: 155, wobbleHz: 1.3)
        case .dog: return Sound(pitch: -260, rate: 1.22, grit: 37, distortion: .growl, high: 4750, tremolo: 0.32, tremoloHz: 5.5)
        case .bird: return Sound(pitch: 435, rate: 1.14, delay: 12, interval: 0.038, low: 365, wobble: 49, wobbleHz: 6.6)
        case .bee: return Sound(pitch: 275, grit: 25, distortion: .electronic, delay: 15, interval: 0.012,
                                low: 370, high: 5800, tremolo: 0.51, tremoloHz: 12)
        case .duck: return Sound(pitch: 325, rate: 0.91, grit: 35, distortion: .growl, low: 700, high: 3050)
        case .mouse: return Sound(pitch: 450, rate: 1.25, low: 320, high: 11_500)
        case .stadium: return Sound(room: 24, hall: .hall, delay: 8, interval: 0.27, feedback: 12, low: 170, high: 7000)
        case .church: return Sound(room: 72, hall: .cave, delay: 10, interval: 0.078, high: 7600)
        case .bathroom: return Sound(room: 62, hall: .room, delay: 21, interval: 0.029, feedback: 15, low: 145)
        case .megaphone: return Sound(grit: 46, distortion: .radio, low: 650, high: 3420)
        case .drunk: return Sound(pitch: -150, rate: 0.81, high: 5200, wobble: 275, wobbleHz: 0.74)
        case .whisper: return Sound(pitch: 45, rate: 0.95, grit: 33, distortion: .vinyl, low: 830, high: 10_500, tremolo: 0.24, tremoloHz: 3.2)
        case .nervous: return Sound(pitch: 165, rate: 1.08, low: 285, wobble: 135, wobbleHz: 6.1, tremolo: 0.53, tremoloHz: 6.1)
        }
    }
}

struct Sound: Equatable, Sendable {
    enum Distortion: Equatable, Sendable { case electronic, growl, radio, vinyl, fan, synth }
    enum Hall: Equatable, Sendable { case room, hall, cave }

    static let maximumBoostDB: Float = 18

    var pitch: Float = 0
    var rate: Float = 1
    var grit: Float = 0
    var distortion: Distortion = .electronic
    var room: Float = 0
    var hall: Hall = .room
    var delay: Float = 0
    var interval: Double = 0.1
    var feedback: Float = 0
    var low: Float = 25
    var high: Float = 18_000
    var reversed = false
    var previewGainDB: Float = 0
    var wobble: Float = 0
    var wobbleHz: Double = 0
    var tremolo: Float = 0
    var tremoloHz: Double = 0

    var modulatesPitch: Bool { wobble > 0 && wobbleHz > 0 }
    var modulatesVolume: Bool { tremolo > 0 && tremoloHz > 0 }
    var isModulated: Bool { modulatesPitch || modulatesVolume }

    var valid: Bool {
        (-1200...1200).contains(pitch) && (0.5...2).contains(rate) &&
        (0...100).contains(grit) && (0...100).contains(room) && (0...100).contains(delay) &&
        (0.001...1).contains(interval) && (0...60).contains(feedback) &&
        (20...1000).contains(low) && (100...20_000).contains(high) && low < high &&
        (0...400).contains(wobble) && (0...12).contains(wobbleHz) &&
        (0...0.8).contains(tremolo) && (0...12).contains(tremoloHz)
    }
}

struct Settings: Codable, Equatable, Sendable {
    var effect: Effect = .chipmunk
    var semitones: Int = 0
    var speedPercent: Int = 100
    var style: VoiceStyle? = nil

    var valid: Bool { (-12...12).contains(semitones) && (50...200).contains(speedPercent) && (style?.valid ?? true) }
    var customized: Bool { semitones != 0 || speedPercent != 100 }
    var name: String { style?.name ?? effect.name }
    var image: String { style == nil ? effect.id : "chipmunk" }
    var premium: Bool { style == nil && effect.premium }
    var voiceID: String { style?.id.uuidString ?? effect.id }

    var sound: Sound {
        var sound = style == nil ? effect.preset : Sound()
        sound.pitch = min(1200, max(-1200, sound.pitch + Float(semitones * 100)))
        sound.rate = min(2, max(0.5, sound.rate * Float(speedPercent) / 100))
        return sound
    }
}
