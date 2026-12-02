import AVFoundation
import AudioToolbox
import Accelerate
import Foundation

final class AudioGraph {
    let engine: AVAudioEngine
    let player = AVAudioPlayerNode()
    private let pitch = AVAudioUnitTimePitch()
    private let distortion = AVAudioUnitDistortion()
    private let room = AVAudioUnitReverb()
    private let delay = AVAudioUnitDelay()
    private let eq: AVAudioUnitEQ
    private var applied: Sound?
    private let adapter = AVAudioMixerNode()
    let chainFormat: AVAudioFormat

    init(format: AVAudioFormat, effectSampleRate: Double? = nil,
         microphone: AVAudioEngine? = nil, liveBands: [Float]? = nil) throws {
        engine = microphone ?? AVAudioEngine()
        eq = AVAudioUnitEQ(numberOfBands: liveBands?.count ?? 2)
        let rate = effectSampleRate ?? format.sampleRate
        guard let stereo = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2) else {
            throw AudioOperationFailure("AVAudioFormat(standardFormatWithSampleRate:channels:)",
                                        "sampleRate=\(rate), channels=2")
        }
        chainFormat = stereo
        var descriptor = AudioComponentDescription(
            componentType: kAudioUnitType_Effect, componentSubType: kAudioUnitSubType_PeakLimiter,
            componentManufacturer: kAudioUnitManufacturer_Apple, componentFlags: 0, componentFlagsMask: 0
        )
        var effects: [AVAudioNode] = [pitch, distortion, room, delay, eq]
        if AudioComponentFindNext(nil, &descriptor) != nil {
            effects.append(AVAudioUnitEffect(audioComponentDescription: descriptor))
        }
        engine.attach(player)
        engine.attach(adapter)
        effects.forEach { self.engine.attach($0) }
        let source = microphone == nil ? player as AVAudioNode : engine.inputNode
        engine.connect(source, to: adapter, format: format)
        let nodes = [adapter as AVAudioNode] + effects + [engine.mainMixerNode]
        for (source, target) in zip(nodes, nodes.dropFirst()) {
            engine.connect(source, to: target, format: chainFormat)
        }
        if let liveBands { VoiceMatch.configure(eq, gains: liveBands) }
        else {
            eq.bands[0].filterType = .highPass
            eq.bands[1].filterType = .lowPass
        }
        player.volume = 0.82
    }

    func apply(_ sound: Sound, usesStyleEQ: Bool = false) {
        guard applied != sound else { return }
        if applied?.distortion != sound.distortion {
            distortion.loadFactoryPreset(distortionPreset(sound.distortion))
        }
        if applied?.hall != sound.hall { room.loadFactoryPreset(roomPreset(sound.hall)) }
        applied = sound
        pitch.pitch = sound.pitch
        pitch.rate = sound.rate
        pitch.overlap = 8
        distortion.preGain = -5
        distortion.wetDryMix = sound.grit
        room.wetDryMix = sound.room
        delay.wetDryMix = sound.delay
        delay.delayTime = sound.interval
        delay.feedback = sound.feedback
        if !usesStyleEQ {
            eq.bands[0].frequency = sound.low
            eq.bands[0].bypass = sound.low <= 25
            eq.bands[1].frequency = sound.high
            eq.bands[1].bypass = sound.high >= 18_000
        }
    }

    func applyPreview(_ sound: Sound) {
        apply(sound)
        eq.globalGain = sound.previewGainDB
    }

    func modulate(_ sound: Sound, at seconds: Double, preview: Bool = false) {
        if sound.modulatesPitch {
            let wave = Float(sin(2 * .pi * sound.wobbleHz * seconds))
            pitch.pitch = min(1200, max(-1200, sound.pitch + sound.wobble * wave))
        }
        if sound.modulatesVolume {
            let wave = Float(sin(2 * .pi * sound.tremoloHz * seconds))
            let amplitude = 1 - sound.tremolo * (1 - wave) / 2
            let gain = preview ? sound.previewGainDB : 0
            eq.globalGain = gain + 20 * log10(amplitude)
        }
    }

    private func distortionPreset(_ preset: Sound.Distortion) -> AVAudioUnitDistortionPreset {
        switch preset {
        case .electronic: return .speechCosmicInterference
        case .growl: return .speechWaves
        case .radio: return .multiBrokenSpeaker
        case .vinyl: return .multiCellphoneConcert
        case .fan: return .multiDecimated4
        case .synth: return .multiDistortedFunk
        }
    }

    private func roomPreset(_ preset: Sound.Hall) -> AVAudioUnitReverbPreset {
        switch preset {
        case .room: return .mediumRoom
        case .hall: return .mediumHall2
        case .cave: return .cathedral
        }
    }
}

struct AudioOperationFailure: LocalizedError, CustomStringConvertible {
    let api: String
    let parameters: String
    let underlying: Error?

    init(_ api: String, _ parameters: String, underlying: Error? = nil) {
        self.api = api
        self.parameters = parameters
        self.underlying = underlying
    }

    var description: String {
        let context = "\(api) [\(parameters)]"
        guard let underlying else { return "\(context): OSStatus unavailable" }
        if let failure = underlying as? Self { return "\(context): \(failure)" }
        var error = underlying as NSError
        var causes: [String] = []
        var hasOSStatus = false
        for _ in 0..<8 {
            hasOSStatus = hasOSStatus || error.domain == NSOSStatusErrorDomain
            let code = error.domain == NSOSStatusErrorDomain ? "OSStatus=\(error.code)" : "code=\(error.code)"
            causes.append("domain=\(error.domain), \(code), \(error.localizedDescription)")
            guard let next = error.userInfo[NSUnderlyingErrorKey] as? NSError else { break }
            error = next
        }
        let status = hasOSStatus ? "" : ", OSStatus unavailable"
        return "\(context): \(underlying) [\(causes.joined(separator: " → "))\(status)]"
    }

    var errorDescription: String? { description }

    static func check<T>(_ api: String, _ parameters: @autoclosure () -> String,
                         _ action: () throws -> T) throws -> T {
        do { return try action() }
        catch let cancellation as CancellationError { throw cancellation }
        catch let error as CocoaError where error.code == .fileWriteOutOfSpace { throw error }
        catch { throw Self(api, parameters(), underlying: error) }
    }
}

enum AudioDSP {
    static let sampleRate = 44_100.0
    static let block: AVAudioFrameCount = 4096
    private static let maxGain = pow(10, Double(Sound.maximumBoostDB) / 20)
    private static let peakLimit: Float = pow(10.0, -1.15 / 20)

    static func render(_ input: URL, into output: URL, settings: Settings,
                       progress: @Sendable (Double) -> Void = { _ in }) throws -> Double {
        guard settings.valid else { throw MediaFailure.invalid }
        let folder = output.deletingLastPathComponent()
        let pcm = folder.appendingPathComponent(UUID().uuidString).appendingPathExtension("caf")
        defer { try? FileManager.default.removeItem(at: pcm) }
        if let style = settings.style {
            let file = try AVAudioFile(forReading: input)
            let duration = Double(file.length) / file.processingFormat.sampleRate
            guard duration <= VoiceMatch.renderLimit else { throw VoiceFailure.clipTooLong }
            try MediaIO.space(at: folder, required: Int64(duration * 380_000) + 8_000_000)
            let samples = try VoiceMatch.read(input)
            let processed = try VoiceMatch().transform(samples, toward: style.features, tuning: settings)
            let peak = processed.reduce(0) { max($0, abs($1)) }
            let gain = peak > 0.89 ? 0.89 / peak : 1
            try VoiceMatch.write(processed.map { $0 * gain }, to: pcm)
            progress(0.65)
            return try render(pcm, into: output, sound: Sound(), loudnessReference: input) {
                progress(0.65 + $0 * 0.35)
            }
        }
        if settings.sound.reversed {
            try MediaIO.reverse(input, to: pcm)
            return try render(pcm, into: output, sound: settings.sound, loudnessReference: input, progress: progress)
        }
        return try render(input, into: output, sound: settings.sound, progress: progress)
    }

    static func render(
        _ input: URL, into output: URL, sound: Sound,
        progress: @Sendable (Double) -> Void = { _ in }
    ) throws -> Double {
        try render(input, into: output, sound: sound, loudnessReference: input, progress: progress)
    }

    private static func render(
        _ input: URL, into output: URL, sound: Sound, loudnessReference: URL,
        progress: @Sendable (Double) -> Void
    ) throws -> Double {
        let source = try openPCM(input)
        let format = source.processingFormat
        let sourceFrames = source.length
        guard sound.valid else { throw MediaFailure.invalid }
        guard sourceFrames > 0, sourceFrames <= Int64(UInt32.max) else {
            throw AudioOperationFailure("AVAudioFile.length",
                                        "input=\(input.lastPathComponent), frames=\(sourceFrames), expected=1...\(UInt32.max)")
        }
        guard output.pathExtension.lowercased() == "m4a" else {
            throw AudioOperationFailure("AudioDSP.render", "output=\(output.lastPathComponent), expected .m4a")
        }
        let frames = Double(sourceFrames) / format.sampleRate / Double(sound.rate) * sampleRate
        guard frames.isFinite, frames < Double(Int64.max / 16) else {
            throw AudioOperationFailure("AudioDSP.render", "invalid output frame count=\(frames), source=\(format)")
        }
        let target = max(1, Int64(frames.rounded()))
        let duration = Double(target) / sampleRate
        let folder = output.deletingLastPathComponent()
        try MediaIO.space(at: folder, required: target * 8 + Int64(duration * 24_000) + 8_000_000)
        let scratch = folder.appendingPathComponent(UUID().uuidString).appendingPathExtension("caf")
        let encoded = folder.appendingPathComponent(UUID().uuidString).appendingPathExtension("m4a")
        defer {
            try? FileManager.default.removeItem(at: scratch)
            try? FileManager.default.removeItem(at: encoded)
        }

        let reference = input == loudnessReference ? source : try openPCM(loudnessReference)
        let original = try measureLoudness(reference)
        source.framePosition = 0
        let rendered = try self.renderPCM(source, into: scratch, sound: sound, target: target) {
            progress(0.08 + $0 * 0.62)
        }
        var gain: Float = 1
        if let original, let rendered {
            gain = Float(min(maxGain, pow(10, (original - rendered) / 20)))
        }
        let pcm = try openPCM(scratch)
        var ceiling = Float(pow(10.0, -2.0 / 20))
        var peak: Float = 0
        for attempt in 0..<3 {
            pcm.framePosition = 0
            try self.encode(pcm, into: encoded, gain: gain, ceiling: ceiling) {
                if attempt == 0 { progress(0.70 + $0 * 0.25) }
            }
            peak = try measureTruePeak(openPCM(encoded))
            if peak <= self.peakLimit {
                try Task.checkCancellation()
                let files = FileManager.default
                if files.fileExists(atPath: output.path) {
                    _ = try AudioOperationFailure.check("FileManager.replaceItemAt",
                                                       "output=\(output.lastPathComponent)") {
                        try files.replaceItemAt(output, withItemAt: encoded)
                    }
                } else {
                    try AudioOperationFailure.check("FileManager.moveItem",
                                                    "output=\(output.lastPathComponent)") {
                        try files.moveItem(at: encoded, to: output)
                    }
                }
                progress(1)
                return duration
            }
            let reduction = peakLimit / peak * 0.98
            gain *= reduction
            ceiling *= reduction
        }
        throw AudioOperationFailure("AudioDSP AAC true peak verification",
                                    "decoded true peak=\(peak), limit=\(peakLimit), attempts=3")
    }

    private static func renderPCM(
        _ source: AVAudioFile, into output: URL, sound: Sound, target: Int64,
        progress: (Double) -> Void
    ) throws -> Double? {
        let format = source.processingFormat
        let graph = try AudioGraph(format: format, effectSampleRate: sampleRate)
        graph.apply(sound)
        let engine = graph.engine
        let graphParameters = "source=\(format), effects=\(graph.chainFormat), maxFrames=\(block), mode=offline"
        try AudioOperationFailure.check("AVAudioEngine.enableManualRenderingMode", graphParameters) {
            try engine.enableManualRenderingMode(.offline, format: graph.chainFormat, maximumFrameCount: block)
        }
        defer {
            graph.player.stop()
            engine.stop()
            engine.disableManualRenderingMode()
        }
        let outFormat = engine.manualRenderingFormat
        let buffer = try makeBuffer(outFormat, capacity: engine.manualRenderingMaximumFrameCount)
        var settings = outFormat.settings
        settings[AVLinearPCMIsNonInterleaved] = false
        let file = try openWriter(output, settings: settings, processingFormat: outFormat)

        graph.player.scheduleSegment(source, startingFrame: 0, frameCount: AVAudioFrameCount(source.length), at: nil)
        try AudioOperationFailure.check("AVAudioEngine.start", graphParameters) { try engine.start() }
        graph.player.play()
        let edge = max(1, min(target / 2, Int64(outFormat.sampleRate * 0.012)))
        let renderBlock = sound.isModulated ? min(256, Int64(buffer.frameCapacity)) : Int64(buffer.frameCapacity)
        var meter = LoudnessMeter(outFormat)
        var written: Int64 = 0
        var stalls = 0
        while written < target {
            try Task.checkCancellation()
            let requested = AVAudioFrameCount(min(renderBlock, target - written))
            if sound.isModulated { graph.modulate(sound, at: Double(written) / outFormat.sampleRate) }
            let context = { "requested=\(requested), written=\(written)/\(target), format=\(outFormat)" }
            let status = try AudioOperationFailure.check("AVAudioEngine.renderOffline", context()) {
                try engine.renderOffline(requested, to: buffer)
            }
            switch status {
            case .success:
                if buffer.frameLength > 0 {
                    fadeEdges(buffer, at: written, length: target, edge: edge)
                    try meter.add(buffer)
                    try writePCM(buffer, to: file)
                    written += Int64(buffer.frameLength)
                    stalls = 0
                } else {
                    stalls += 1
                }
            case .cannotDoInCurrentContext, .insufficientDataFromInputNode: stalls += 1
            case .error:
                throw AudioOperationFailure("AVAudioEngine.renderOffline", "\(context()), status=error (\(status.rawValue))")
            @unknown default:
                throw AudioOperationFailure("AVAudioEngine.renderOffline", "\(context()), status=\(status.rawValue)")
            }
            guard stalls < 64 else {
                throw AudioOperationFailure("AVAudioEngine.renderOffline",
                                            "\(context()), no frames after \(stalls) calls, status=\(status.rawValue)")
            }
            progress(Double(written) / Double(target))
        }
        return meter.integrated
    }

    private static func encode(
        _ source: AVAudioFile, into output: URL, gain: Float, ceiling: Float,
        progress: (Double) -> Void
    ) throws {
        let format = source.processingFormat
        guard format.channelCount == 2, format.sampleRate == sampleRate else {
            throw AudioOperationFailure("AudioDSP AAC encoding", "expected \(sampleRate) Hz stereo PCM, actual=\(format)")
        }
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: format.sampleRate,
            AVNumberOfChannelsKey: format.channelCount, AVEncoderBitRateKey: 192_000
        ]
        let file = try openWriter(output, settings: settings, processingFormat: format)
        let buffer = try makeBuffer(format, capacity: block)
        guard let samples = buffer.floatChannelData else {
            throw AudioOperationFailure("AVAudioPCMBuffer.floatChannelData", "format=\(format)")
        }
        let knee = ceiling * 0.8
        let range = ceiling - knee
        let length = source.length
        while source.framePosition < length {
            try Task.checkCancellation()
            try readPCM(source, into: buffer, until: length)
            for frame in 0..<Int(buffer.frameLength) {
                let peak = max(abs(samples[0][frame]), abs(samples[1][frame])) * gain
                let excess = peak - knee
                var scale = gain
                if excess > 0 {
                    let limited = knee + range * excess / (excess + range)
                    scale *= limited / peak
                }
                samples[0][frame] *= scale
                samples[1][frame] *= scale
            }
            try writePCM(buffer, to: file)
            progress(Double(source.framePosition) / Double(length))
        }
    }

    private static func openPCM(_ url: URL) throws -> AVAudioFile {
        let file = try AudioOperationFailure.check("AVAudioFile(forReading:commonFormat:interleaved:)",
                                                   "file=\(url.lastPathComponent), Float32, interleaved=false") {
            try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        }
        let format = file.processingFormat
        guard format.commonFormat == .pcmFormatFloat32, !format.isInterleaved || format.channelCount == 1,
              format.sampleRate.isFinite, format.sampleRate > 0, format.channelCount > 0 else {
            throw AudioOperationFailure("AVAudioFile.processingFormat",
                                        "file=\(url.lastPathComponent), disk=\(file.fileFormat), PCM=\(format)")
        }
        return file
    }

    private static func openWriter(_ url: URL, settings: [String: Any],
                                   processingFormat: AVAudioFormat) throws -> AVAudioFile {
        let file = try AudioOperationFailure.check("AVAudioFile(forWriting:settings:commonFormat:interleaved:)",
                                                   "file=\(url.lastPathComponent), settings=\(settings), PCM=\(processingFormat)") {
            try AVAudioFile(forWriting: url, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
        }
        guard file.processingFormat == processingFormat else {
            throw AudioOperationFailure("AVAudioFile.processingFormat",
                                        "file=\(url.lastPathComponent), expected=\(processingFormat), actual=\(file.processingFormat)")
        }
        return file
    }

    static func makeBuffer(_ format: AVAudioFormat, capacity: AVAudioFrameCount) throws -> AVAudioPCMBuffer {
        guard capacity > 0, let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else {
            throw AudioOperationFailure("AVAudioPCMBuffer(pcmFormat:frameCapacity:)",
                                        "format=\(format), capacity=\(capacity)")
        }
        return buffer
    }

    static func readPCM(_ file: AVAudioFile, into buffer: AVAudioPCMBuffer, until length: AVAudioFramePosition,
                        maximumFrames: AVAudioFrameCount = .max) throws {
        let start = file.framePosition
        let frames = min(length - start, Int64(min(maximumFrames, buffer.frameCapacity)))
        guard frames > 0 else {
            throw AudioOperationFailure("AVAudioFile.read(into:frameCount:)",
                                        "file=\(file.url.lastPathComponent), start=\(start)/\(length), requested=\(frames), PCM=\(buffer.format)")
        }
        let count = AVAudioFrameCount(frames)
        try AudioOperationFailure.check("AVAudioFile.read(into:frameCount:)",
                                        "file=\(file.url.lastPathComponent), start=\(start)/\(length), requested=\(count), PCM=\(buffer.format)") {
            try file.read(into: buffer, frameCount: count)
        }
        guard buffer.frameLength > 0 else {
            throw AudioOperationFailure("AVAudioFile.read(into:frameCount:)",
                                        "file=\(file.url.lastPathComponent), zero frames at \(start)/\(length), requested=\(count), PCM=\(buffer.format)")
        }
    }

    static func writePCM(_ buffer: AVAudioPCMBuffer, to file: AVAudioFile) throws {
        try AudioOperationFailure.check("AVAudioFile.write(from:)",
                                        "file=\(file.url.lastPathComponent), frames=\(buffer.frameLength), buffer=\(buffer.format), writer PCM=\(file.processingFormat), disk=\(file.fileFormat)") {
            try file.write(from: buffer)
        }
    }

    private static func measureLoudness(_ file: AVAudioFile) throws -> Double? {
        let length = file.length
        guard length > 0 else {
            throw AudioOperationFailure("AVAudioFile.length", "file=\(file.url.lastPathComponent), frames=\(length)")
        }
        let buffer = try makeBuffer(file.processingFormat, capacity: block)
        var meter = LoudnessMeter(file.processingFormat)
        while file.framePosition < length {
            try Task.checkCancellation()
            try readPCM(file, into: buffer, until: length)
            try meter.add(buffer)
        }
        return meter.integrated
    }

    private struct LoudnessMeter {
        private struct Biquad {
            let b0, b1, b2, a1, a2: Double
            private var z1 = 0.0
            private var z2 = 0.0

            init(_ b0: Double, _ b1: Double, _ b2: Double, _ a0: Double, _ a1: Double, _ a2: Double) {
                self.b0 = b0 / a0
                self.b1 = b1 / a0
                self.b2 = b2 / a0
                self.a1 = a1 / a0
                self.a2 = a2 / a0
            }

            mutating func apply(_ sample: Double) -> Double {
                let value = b0 * sample + z1
                z1 = b1 * sample - a1 * value + z2
                z2 = b2 * sample - a2 * value
                return value
            }
        }

        private struct Channel {
            var shelf: Biquad
            var highPass: Biquad
            let weight: Double

            mutating func energy(_ sample: Float) -> Double {
                let value = highPass.apply(shelf.apply(Double(sample)))
                return weight * value * value
            }
        }

        private let hop: Int
        private var channels: [Channel]
        private var bins = [Double](repeating: 0, count: 4)
        private var slot = 0
        private var framesInHop = 0
        private var filled = 0
        private var blocks: [Double] = []

        init(_ format: AVAudioFormat) {
            let rate = format.sampleRate
            hop = max(1, Int((rate * 0.1).rounded()))
            let shelfAngle = 2 * Double.pi * min(1500, rate * 0.45) / rate
            let c = cos(shelfAngle)
            let a = pow(10.0, 4.0 / 40)
            let k = sqrt(2 * a) * sin(shelfAngle)
            let shelf = Biquad(a * ((a + 1) + (a - 1) * c + k),
                               -2 * a * ((a - 1) + (a + 1) * c),
                               a * ((a + 1) + (a - 1) * c - k),
                               (a + 1) - (a - 1) * c + k,
                               2 * ((a - 1) - (a + 1) * c), (a + 1) - (a - 1) * c - k)
            let angle = 2 * Double.pi * min(38, rate * 0.45) / rate
            let cosAngle = cos(angle)
            let alpha = sin(angle) / 1.0
            let b = (1 + cosAngle) / 2
            let highPass = Biquad(b, -2 * b, b, 1 + alpha, -2 * cosAngle, 1 - alpha)
            let count = Int(format.channelCount)
            let weights: [Double]
            switch count {
            case 4: weights = [1, 1, 1.41, 1.41]
            case 5: weights = [1, 1, 1, 1.41, 1.41]
            case 6: weights = [1, 1, 1, 0, 1.41, 1.41]
            default: weights = Array(repeating: 1, count: count)
            }
            channels = weights.map { Channel(shelf: shelf, highPass: highPass, weight: $0) }
        }

        var integrated: Double? {
            let shortFrames = filled * hop + framesInHop
            let energies = blocks.isEmpty && shortFrames > 0 ? [bins.reduce(0, +) / Double(shortFrames)] : blocks
            let absoluteGate = pow(10.0, (-70.0 + 0.691) / 10)
            let audible = energies.filter { $0 >= absoluteGate }
            guard !audible.isEmpty else { return nil }
            let relativeGate = audible.reduce(0, +) / Double(audible.count) / 10
            let gated = audible.filter { $0 > relativeGate }
            return -0.691 + 10 * log10(gated.reduce(0, +) / Double(gated.count))
        }

        mutating func add(_ buffer: AVAudioPCMBuffer) throws {
            guard let samples = buffer.floatChannelData else {
                throw AudioOperationFailure("AVAudioPCMBuffer.floatChannelData", "format=\(buffer.format)")
            }
            for frame in 0..<Int(buffer.frameLength) {
                var energy = 0.0
                for channel in channels.indices {
                    energy += channels[channel].energy(samples[channel][frame])
                }
                guard energy.isFinite else {
                    throw AudioOperationFailure("AudioDSP loudness measurement", "nonfinite PCM, format=\(buffer.format)")
                }
                bins[slot] += energy
                framesInHop += 1
                if framesInHop == hop {
                    filled = min(bins.count, filled + 1)
                    if filled == bins.count {
                        blocks.append(bins.reduce(0, +) / Double(hop * bins.count))
                    }
                    framesInHop = 0
                    slot = (slot + 1) % bins.count
                    bins[slot] = 0
                }
            }
        }
    }

    private static let truePeakPhases: [[Float]] = {
        let first: [Float] = [0.001708984375, 0.010986328125, -0.0196533203125, 0.033203125,
                              -0.0594482421875, 0.1373291015625, 0.97216796875, -0.102294921875,
                              0.047607421875, -0.026611328125, 0.014892578125, -0.00830078125]
        let second: [Float] = [-0.0291748046875, 0.029296875, -0.0517578125, 0.089111328125,
                               -0.16650390625, 0.465087890625, 0.77978515625, -0.2003173828125,
                               0.1015625, -0.0582275390625, 0.0330810546875, -0.0189208984375]
        return [first, second, Array(second.reversed()), Array(first.reversed())]
    }()

    private static func measureTruePeak(_ file: AVAudioFile) throws -> Float {
        let length = file.length
        let buffer = try makeBuffer(file.processingFormat, capacity: block)
        guard length > 0, let samples = buffer.floatChannelData else {
            throw AudioOperationFailure("AudioDSP true peak measurement", "empty or unreadable AAC")
        }
        let overlap = truePeakPhases[0].count - 1
        let channels = Int(buffer.format.channelCount)
        var history = Array(repeating: [Float](repeating: 0, count: overlap), count: channels)
        var window = [Float](repeating: 0, count: Int(block) + 2 * overlap)
        var filtered = [Float](repeating: 0, count: Int(block) + overlap)
        var peak: Float = 0
        while file.framePosition < length {
            try Task.checkCancellation()
            try readPCM(file, into: buffer, until: length)
            let frames = Int(buffer.frameLength)
            let padding = file.framePosition >= length ? overlap : 0
            for channel in 0..<channels {
                var samplePeak: Float = 0
                vDSP_maxmgv(samples[channel], 1, &samplePeak, vDSP_Length(frames))
                peak = max(peak, samplePeak)
                for i in 0..<overlap { window[i] = history[channel][i] }
                window.withUnsafeMutableBufferPointer { window in
                    window.baseAddress!.advanced(by: overlap).update(from: samples[channel], count: frames)
                }
                for i in 0..<overlap { history[channel][i] = window[frames + i] }
                for i in 0..<padding { window[overlap + frames + i] = 0 }
                for phase in truePeakPhases {
                    let count = vDSP_Length(frames + padding)
                    vDSP_conv(window, 1, phase, 1, &filtered, 1, count, vDSP_Length(phase.count))
                    var phasePeak: Float = 0
                    vDSP_maxmgv(filtered, 1, &phasePeak, count)
                    peak = max(peak, phasePeak)
                }
            }
        }
        guard peak.isFinite else {
            throw AudioOperationFailure("AudioDSP true peak measurement", "nonfinite decoded peak")
        }
        return peak
    }

    private static func fadeEdges(_ buffer: AVAudioPCMBuffer, at written: Int64, length: Int64, edge: Int64) {
        let frames = Int(buffer.frameLength)
        guard written < edge || written + Int64(frames) > length - edge,
              let samples = buffer.floatChannelData else { return }
        for frame in 0..<frames {
            let position = written + Int64(frame)
            let gain = Float(min(edge, position, length - position - 1)) / Float(edge)
            for channel in 0..<Int(buffer.format.channelCount) { samples[channel][frame] *= max(0, gain) }
        }
    }
}
