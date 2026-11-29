import Foundation

enum Effect: String, CaseIterable, Codable, Identifiable, Sendable {
    case chipmunk, robot, deep, alien, echo, reverse
    case phone, radio, monster, choir, speed, slow, cave, underwater
    case distortion, metal, vinyl, walkie, puppet, fan, theater, double, synth, bubbles

    var id: String { rawValue }
    var name: String { L.t("effect.\(id)") }
    var detail: String { L.t("effect.\(id).detail") }
    var premium: Bool { !Self.allCases.prefix(6).contains(self) }

    var preset: Sound {
        switch self {
        case .chipmunk: return Sound(pitch: 690)
        case .robot: return Sound(pitch: -180, grit: 34, distortion: .electronic, low: 210, high: 5100)
        case .deep: return Sound(pitch: -520, high: 6400)
        case .alien: return Sound(pitch: 310, grit: 19, distortion: .radio, delay: 22, interval: 0.082)
        case .echo: return Sound(delay: 41, interval: 0.28, feedback: 32)
        case .reverse: return Sound(reversed: true)
        case .phone: return Sound(low: 580, high: 2700)
        case .radio: return Sound(grit: 13, distortion: .radio, low: 220, high: 3900)
        case .monster: return Sound(pitch: -870, grit: 28, distortion: .growl, room: 14, high: 4600)
        case .choir: return Sound(room: 31, hall: .hall, delay: 25, interval: 0.037)
        case .speed: return Sound(pitch: 190, rate: 1.42)
        case .slow: return Sound(pitch: -130, rate: 0.72)
        case .cave: return Sound(room: 51, hall: .cave, delay: 16, interval: 0.22, feedback: 21)
        case .underwater: return Sound(pitch: -210, room: 19, high: 790)
        case .distortion: return Sound(grit: 42, distortion: .growl, high: 7000)
        case .metal: return Sound(grit: 18, distortion: .electronic, delay: 34, interval: 0.018, feedback: 40, low: 420)
        case .vinyl: return Sound(rate: 0.94, grit: 21, distortion: .vinyl, low: 185, high: 5150)
        case .walkie: return Sound(grit: 26, distortion: .radio, low: 720, high: 2250)
        case .puppet: return Sound(pitch: 425, rate: 1.13, low: 390, high: 7500)
        case .fan: return Sound(grit: 32, distortion: .fan, low: 145, high: 4400)
        case .theater: return Sound(room: 44, hall: .hall)
        case .double: return Sound(delay: 48, interval: 0.048, feedback: 7)
        case .synth: return Sound(pitch: 135, grit: 42, distortion: .synth, delay: 17, interval: 0.11)
        case .bubbles: return Sound(pitch: 460, grit: 17, distortion: .fan, delay: 23, interval: 0.105, high: 3480)
        }
    }
}

struct Sound: Equatable, Sendable {
    enum Distortion: Equatable, Sendable { case electronic, growl, radio, vinyl, fan, synth }
    enum Hall: Equatable, Sendable { case room, hall, cave }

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

    var valid: Bool {
        (-1200...1200).contains(pitch) && (0.5...2).contains(rate) &&
        (0...100).contains(grit) && (0...100).contains(room) && (0...100).contains(delay) &&
        (0.001...1).contains(interval) && (0...60).contains(feedback) &&
        (20...1000).contains(low) && (100...20_000).contains(high) && low < high
    }
}

struct Settings: Codable, Equatable, Sendable {
    var effect: Effect = .chipmunk
    var semitones: Int = 0
    var speedPercent: Int = 100

    var valid: Bool { (-12...12).contains(semitones) && (50...200).contains(speedPercent) }
    var customized: Bool { semitones != 0 || speedPercent != 100 }

    var sound: Sound {
        var sound = effect.preset
        sound.pitch = min(1200, max(-1200, sound.pitch + Float(semitones * 100)))
        sound.rate = min(2, max(0.5, sound.rate * Float(speedPercent) / 100))
        return sound
    }
}
