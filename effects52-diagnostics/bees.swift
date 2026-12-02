import Foundation

let arguments = CommandLine.arguments
let samples = URL(fileURLWithPath: arguments[1], isDirectory: true)
let output = URL(fileURLWithPath: arguments[2], isDirectory: true)
try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)

let original = Effect.bee.preset
var lessDecimation = original
lessDecimation.grit = 20
var noTremolo = original
noTremolo.tremolo = 0
var noDecimation = original
noDecimation.grit = 0
var electronic = original
electronic.grit = 25
electronic.distortion = .electronic
electronic.high = 5800
var growl = original
growl.grit = 28
growl.distortion = .growl
growl.high = 5600

let variants = [("latest", original), ("light", lessDecimation), ("no-tremolo", noTremolo),
                ("no-decimation", noDecimation), ("electric", electronic), ("growl", growl)]
for (name, sound) in variants {
    for sample in ["female", "male", "light_noise"] {
        let input = samples.appendingPathComponent(sample).appendingPathExtension("wav")
        let tag = ["bee", name, sample].joined(separator: "__")
        let export = output.appendingPathComponent(tag).appendingPathExtension("m4a")
        _ = try AudioDSP.render(input, into: export, sound: sound)
        print("渲染完成 \(tag)")
    }
}
