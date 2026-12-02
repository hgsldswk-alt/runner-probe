import Foundation

struct Candidate {
    let effect: Effect
    let suffix: String
    let sound: Sound
}

let arguments = CommandLine.arguments
let samples = URL(fileURLWithPath: arguments[1], isDirectory: true)
let output = URL(fileURLWithPath: arguments[2], isDirectory: true)
try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
let effects = Effect.allCases
precondition(effects.count == 52 && Set(effects.map(\.id)).count == 52)
precondition(effects.prefix(24).allSatisfy { !$0.preset.isModulated })
var candidates = effects.filter { $0 != .reverse }.map { Candidate(effect: $0, suffix: "latest", sound: $0.preset) }

func add(_ effect: Effect, _ suffix: String, _ sound: Sound) {
    candidates.append(Candidate(effect: effect, suffix: suffix, sound: sound))
}

add(.echo, "shorter", Sound(delay: 14, interval: 0.17, feedback: 10))
add(.echo, "clean", Sound(delay: 11, interval: 0.23, feedback: 8))
add(.echo, "distant", Sound(delay: 10, interval: 0.30, feedback: 13))
add(.echo, "slap", Sound(delay: 18, interval: 0.119, feedback: 10))
add(.stadium, "wash", Sound(room: 24, hall: .hall, delay: 8, interval: 0.27, feedback: 12, low: 170, high: 7000))
add(.stadium, "reflect", Sound(room: 18, hall: .hall, delay: 8, interval: 0.32, feedback: 8, low: 155, high: 6600))
add(.stadium, "grandstand", Sound(room: 19, hall: .cave, delay: 7, interval: 0.28, feedback: 10, low: 120, high: 7700))
add(.stadium, "shorter", Sound(room: 20, hall: .hall, delay: 11, interval: 0.19, feedback: 7, low: 150, high: 7100))
add(.mouse, "fast", Sound(pitch: 450, rate: 1.25, low: 320, high: 11_500))
add(.mouse, "squeak", Sound(pitch: 540, rate: 1.19, low: 250, high: 11_000, wobble: 38, wobbleHz: 4))
add(.mouse, "lighter", Sound(pitch: 480, rate: 1.22, low: 285, high: 9600))
add(.mouse, "quick", Sound(pitch: 390, rate: 1.29, low: 365, high: 10_500))
add(.bubbles, "soft", Sound(pitch: 135, grit: 10, distortion: .fan, room: 7, delay: 12, interval: 0.072, feedback: 18, high: 8200))
add(.bubbles, "clear", Sound(pitch: 170, grit: 10, distortion: .fan, delay: 14, interval: 0.087, feedback: 18, low: 110, high: 7900))
add(.bubbles, "bright", Sound(pitch: 240, grit: 9, distortion: .fan, room: 6, delay: 11, interval: 0.06, feedback: 14, high: 8300))
add(.bubbles, "taps", Sound(pitch: 205, grit: 14, distortion: .fan, delay: 12, interval: 0.053, feedback: 21, low: 120, high: 6700))

for candidate in candidates {
    for sample in ["female", "male", "light_noise"] {
        let input = samples.appendingPathComponent(sample).appendingPathExtension("wav")
        let name = [candidate.effect.id, candidate.suffix, sample].joined(separator: "__")
        let export = output.appendingPathComponent(name).appendingPathExtension("m4a")
        _ = try AudioDSP.render(input, into: export, sound: candidate.sound)
        print("渲染完成 \(name)")
    }
}
