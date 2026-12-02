import AVFoundation
import Foundation

struct Preset: Encodable {
    let id: String
    let rate: Float
    let pitch: Float
    let grit: Float
    let room: Float
    let delay: Float
    let feedback: Float
    let low: Float
    let high: Float
    let wobble: Float
    let tremolo: Float
    let reversed: Bool

    init(_ effect: Effect) {
        let sound = effect.preset
        id = effect.rawValue
        rate = sound.rate
        pitch = sound.pitch
        grit = sound.grit
        room = sound.room
        delay = sound.delay
        feedback = sound.feedback
        low = sound.low
        high = sound.high
        wobble = sound.wobble
        tremolo = sound.tremolo
        reversed = sound.reversed
    }
}

struct Render: Encodable {
    let effect: String
    let sample: String
    let file: String?
    let requestedSeconds: Double?
    let error: String?
}

struct Run: Encodable {
    let presets: [Preset]
    let renders: [Render]
}

func run() throws {
    let arguments = CommandLine.arguments
    guard arguments.count == 3 else {
        throw AudioOperationFailure("effects52", "expected sample-directory output-directory")
    }
    let input = URL(fileURLWithPath: arguments[1], isDirectory: true)
    let output = URL(fileURLWithPath: arguments[2], isDirectory: true)
    let files = FileManager.default
    let audio = output.appendingPathComponent("audio", isDirectory: true)
    try files.createDirectory(at: audio, withIntermediateDirectories: true)
    let samples = ["male", "female", "light_noise"]
    for sample in samples {
        let url = input.appendingPathComponent("\(sample).wav")
        guard try AVAudioFile(forReading: url).length > 0 else {
            throw AudioOperationFailure("effects52", "empty input \(sample)")
        }
    }
    let effects = Effect.allCases
    guard effects.count == 52 else {
        throw AudioOperationFailure("Effect.allCases", "expected 52, got \(effects.count)")
    }
    var renders: [Render] = []
    for effect in effects {
        for sample in samples {
            let source = input.appendingPathComponent("\(sample).wav")
            let name = "\(effect.rawValue)__\(sample).m4a"
            let target = audio.appendingPathComponent(name)
            do {
                let seconds = try AudioDSP.render(source, into: target, settings: Settings(effect: effect))
                renders.append(Render(effect: effect.rawValue, sample: sample, file: "audio/\(name)",
                                      requestedSeconds: seconds, error: nil))
                print("渲染完成 \(name) · \(seconds) s")
            } catch {
                renders.append(Render(effect: effect.rawValue, sample: sample, file: nil,
                                      requestedSeconds: nil, error: String(describing: error)))
                print("渲染出错 \(name) · \(error)")
            }
        }
    }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let result = Run(presets: effects.map(Preset.init), renders: renders)
    try encoder.encode(result).write(to: output.appendingPathComponent("renders.json"), options: .atomic)
    print("EFF_DONE \(renders.filter { $0.error == nil }.count)/\(renders.count)")
}

do {
    try run()
} catch {
    FileHandle.standardError.write(Data("\(error)\n".utf8))
    exit(1)
}
