import AVFoundation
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
let old = arguments[3] == "baseline"
var candidates: [Candidate] = []

func add(_ effect: Effect, _ suffix: String, _ adjust: (inout Sound) -> Void = { _ in }) {
    var sound = effect.preset
    adjust(&sound)
    candidates.append(Candidate(effect: effect, suffix: suffix, sound: sound))
}

if old {
    add(.synth, "old")
    add(.synth, "old-no-grit") { $0.grit = 0 }
    add(.synth, "old-no-delay") { $0.delay = 0 }
    add(.synth, "old-no-pitch") { $0.pitch = 0 }
    add(.synth, "old-radio-unit") { $0.distortion = .electronic }
    add(.synth, "old-dry") { $0 = Sound() }
} else {
    add(.synth, "r1")
    add(.synth, "gentle") { $0.grit = 18; $0.delay = 8; $0.high = 7600 }
    add(.synth, "robotic") { $0.grit = 23; $0.distortion = .electronic; $0.delay = 10; $0.interval = 0.042 }
    add(.alien, "gentle") { $0.pitch = 220; $0.grit = 12; $0.delay = 11 }
    add(.angel, "gentle") { $0.room = 24; $0.delay = 10; $0.pitch = 270 }
    add(.astronaut, "gentle") { $0.grit = 16; $0.low = 310; $0.high = 5100 }
    add(.baby, "gentle") { $0.pitch = 465; $0.wobble = 22; $0.low = 110 }
    add(.bird, "gentle") { $0.pitch = 435; $0.rate = 1.14; $0.low = 365; $0.wobble = 49 }
    add(.bubbles, "gentle") { $0.pitch = 195; $0.grit = 7; $0.delay = 11; $0.high = 7500 }
    add(.bubbles, "warble") { $0.pitch = 135; $0.low = 150; $0.wobble = 85; $0.wobbleHz = 3; $0.delay = 16 }
    add(.cave, "gentle") { $0.room = 22; $0.delay = 8; $0.feedback = 10 }
    add(.chipmunk, "gentle") { $0.pitch = 430 }
    add(.demon, "gentle") { $0.pitch = -455; $0.grit = 24; $0.room = 12; $0.delay = 9 }
    add(.demon, "growl") { $0.pitch = -350; $0.grit = 40; $0.room = 8; $0.delay = 0; $0.high = 6800 }
    add(.echo, "gentle") { $0.delay = 16; $0.feedback = 10 }
    add(.echo, "single") { $0.delay = 20; $0.feedback = 0; $0.interval = 0.23 }
    add(.ghost, "gentle") { $0.room = 19; $0.delay = 9; $0.tremolo = 0.29 }
    add(.ghost, "flutter") { $0.pitch = 75; $0.room = 21; $0.delay = 8; $0.tremolo = 0.41; $0.wobble = 58; $0.wobbleHz = 0.9 }
    add(.giant, "gentle") { $0.pitch = -360; $0.rate = 0.9; $0.room = 16; $0.delay = 7; $0.high = 9200 }
    add(.helium, "gentle") { $0.pitch = 650; $0.rate = 1.08; $0.low = 100 }
    add(.helium, "bright") { $0.pitch = 490; $0.rate = 1.10; $0.low = 195 }
    add(.monster, "gentle") { $0.pitch = -420; $0.grit = 20; $0.room = 7; $0.high = 9500 }
    add(.monster, "growl") { $0.pitch = -300; $0.grit = 35; $0.room = 6; $0.high = 11_000 }
    add(.mouse, "gentle") { $0.pitch = 585; $0.rate = 1.24; $0.low = 260 }
    add(.stadium, "gentle") { $0.room = 17; $0.delay = 16; $0.feedback = 10 }
    add(.stadium, "distant") { $0.room = 23; $0.delay = 13; $0.interval = 0.34; $0.feedback = 8 }
    add(.villain, "gentle") { $0.pitch = -300; $0.grit = 13; $0.delay = 10; $0.high = 6300 }
    add(.zombie, "gentle") { $0.pitch = -380; $0.grit = 26; $0.high = 7500; $0.rate = 0.76 }
}

for candidate in candidates {
    for sample in old ? ["female"] : ["female", "male", "light_noise"] {
        let input = samples.appendingPathComponent(sample).appendingPathExtension("wav")
        let name = [candidate.effect.id, candidate.suffix, sample].joined(separator: "__")
        let export = output.appendingPathComponent(name).appendingPathExtension("m4a")
        try AudioDSP.render(input, into: export, sound: candidate.sound)
        print("渲染完成 \(name)")
    }
}
