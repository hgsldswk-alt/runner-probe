import AVFoundation
import Foundation

struct Pair: Decodable {
    let id: String
    let source: String
    let sourceReference: String
    let targetReference: String
}

struct Measurement: Encodable {
    let id: String
    let seconds: Double
    let frameCount: Int
    let framesInSource: Int
    let peak: Float
}

func write(_ samples: [Float], to url: URL) throws {
    guard let format = AVAudioFormat(standardFormatWithSampleRate: VoiceEngine.sampleRate, channels: 1),
          let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count)),
          let channel = buffer.floatChannelData?[0] else { throw VoiceEngine.Failure.invalidAudio }
    buffer.frameLength = buffer.frameCapacity
    samples.withUnsafeBufferPointer { data in
        if let base = data.baseAddress { channel.update(from: base, count: data.count) }
    }
    var settings = format.settings
    settings[AVLinearPCMIsNonInterleaved] = false
    let file = try AVAudioFile(forWriting: url, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
    try file.write(from: buffer)
}

let arguments = CommandLine.arguments
precondition(arguments.count == 4, "Expected compiled model directory, pair manifest, output directory")
let models = URL(fileURLWithPath: arguments[1])
let manifest = URL(fileURLWithPath: arguments[2])
let output = URL(fileURLWithPath: arguments[3])
let engine = VoiceEngine(reference: models.appendingPathComponent("Reference.mlmodelc"),
                         converter: models.appendingPathComponent("Converter.mlmodelc"))
let pairs = try JSONDecoder().decode([Pair].self, from: Data(contentsOf: manifest))
var results: [Measurement] = []
var targets: [String: VoiceEmbedding] = [:]
for pair in pairs {
    if targets[pair.targetReference] == nil {
        targets[pair.targetReference] = try engine.enroll(VoiceEngine.read(URL(fileURLWithPath: pair.targetReference)))
    }
}
if let pair = pairs.first, let target = targets[pair.targetReference] {
    _ = try engine.convert(VoiceEngine.read(URL(fileURLWithPath: pair.source)), toward: target)
}
let clock = ContinuousClock()
for pair in pairs {
    guard let target = targets[pair.targetReference] else { throw VoiceEngine.Failure.invalidAudio }
    let source = try VoiceEngine.read(URL(fileURLWithPath: pair.source))
    let start = clock.now
    let actual = try engine.convert(source, toward: target)
    let elapsed = start.duration(to: clock.now).components
    let seconds = Double(elapsed.seconds) + Double(elapsed.attoseconds) / 1e18
    try write(actual, to: output.appendingPathComponent(pair.id + ".wav"))
    let enrolledSource = try VoiceEngine.read(URL(fileURLWithPath: pair.sourceReference))
    let equivalent = try engine.convert(source, toward: target, sourceReference: enrolledSource)
    try write(equivalent, to: output.appendingPathComponent(pair.id + "_enrolled.wav"))
    let peak = actual.reduce(Float.zero) { max($0, abs($1)) }
    results.append(Measurement(id: pair.id, seconds: seconds, frameCount: actual.count,
                               framesInSource: source.count, peak: peak))
    print("\(pair.id) \(seconds)s")
}
try JSONEncoder().encode(results).write(to: output.appendingPathComponent("timing.json"))
