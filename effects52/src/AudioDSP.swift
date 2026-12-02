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
    private static let peakLimit: Double = pow(10.0, -1.0 / 20)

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
            return try render(pcm, into: output, sound: Sound()) { progress(0.65 + $0 * 0.35) }
        }
        if settings.sound.reversed {
            try MediaIO.reverse(input, to: pcm)
            return try render(pcm, into: output, sound: settings.sound, progress: progress)
        }
        return try render(input, into: output, sound: settings.sound, progress: progress)
    }

    static func render(
        _ input: URL, into output: URL, sound: Sound,
        progress: @Sendable (Double) -> Void = { _ in }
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

        let original = try self.measure(source)
        source.framePosition = 0
        let rendered = try self.renderPCM(source, into: scratch, sound: sound, target: target) {
            progress(0.08 + $0 * 0.62)
        }
        let gain = rendered.rms > 0 ? Float(min(self.maxGain, original.rms / rendered.rms)) : 1
        let pcm = try openPCM(scratch)
        var ceiling = Float(pow(10.0, -2.0 / 20))
        var peak = 0.0
        for attempt in 0..<3 {
            pcm.framePosition = 0
            try self.encode(pcm, into: encoded, gain: gain, ceiling: ceiling) {
                if attempt == 0 { progress(0.70 + $0 * 0.25) }
            }
            peak = Double(try self.measure(openPCM(encoded)).peak)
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
            ceiling *= Float(self.peakLimit / peak) * 0.94
        }
        throw AudioOperationFailure("AudioDSP AAC peak verification",
                                    "decoded peak=\(peak), limit=\(peakLimit), attempts=3")
    }

    private static func renderPCM(
        _ source: AVAudioFile, into output: URL, sound: Sound, target: Int64,
        progress: (Double) -> Void
    ) throws -> Levels {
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
        var levels = Levels()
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
                    try levels.add(buffer)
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
        return levels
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

    private static func measure(_ file: AVAudioFile) throws -> Levels {
        let length = file.length
        guard length > 0 else {
            throw AudioOperationFailure("AVAudioFile.length", "file=\(file.url.lastPathComponent), frames=\(length)")
        }
        let buffer = try makeBuffer(file.processingFormat, capacity: block)
        var levels = Levels()
        while file.framePosition < length {
            try Task.checkCancellation()
            try readPCM(file, into: buffer, until: length)
            try levels.add(buffer)
        }
        return levels
    }

    private struct Levels {
        private var energy = 0.0
        private var count = 0
        private(set) var peak: Float = 0
        var rms: Double { sqrt(energy / Double(max(1, count))) }

        mutating func add(_ buffer: AVAudioPCMBuffer) throws {
            guard let samples = buffer.floatChannelData else {
                throw AudioOperationFailure("AVAudioPCMBuffer.floatChannelData", "format=\(buffer.format)")
            }
            let frames = Int(buffer.frameLength)
            for channel in 0..<Int(buffer.format.channelCount) {
                var squares: Float = 0
                var channelPeak: Float = 0
                vDSP_svesq(samples[channel], 1, &squares, vDSP_Length(frames))
                vDSP_maxmgv(samples[channel], 1, &channelPeak, vDSP_Length(frames))
                guard squares.isFinite, channelPeak.isFinite else {
                    throw AudioOperationFailure("AudioDSP level measurement",
                                                "nonfinite samples, format=\(buffer.format), channel=\(channel), frames=\(frames)")
                }
                energy += Double(squares)
                count += frames
                peak = max(peak, channelPeak)
            }
        }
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
