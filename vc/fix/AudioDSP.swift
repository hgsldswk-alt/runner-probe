import AVFoundation
import AudioToolbox

final class AudioGraph {
    let engine = AVAudioEngine()
    let player = AVAudioPlayerNode()
    private let pitch = AVAudioUnitTimePitch()
    private let distortion = AVAudioUnitDistortion()
    private let room = AVAudioUnitReverb()
    private let delay = AVAudioUnitDelay()
    private let eq = AVAudioUnitEQ(numberOfBands: 2)
    private var applied: Sound?

    // 11-30 实测：AVAudioUnitReverb 不接受单声道（-10868 直接抛异常闪退），App 录音是单声道 → 播放器后加一个混音节点转双声道，后面整条链用双声道
    let adapter = AVAudioMixerNode()
    let chainFormat: AVAudioFormat

    init(format: AVAudioFormat) {
        chainFormat = AVAudioFormat(standardFormatWithSampleRate: format.sampleRate, channels: 2)!
        var descriptor = AudioComponentDescription(
            componentType: kAudioUnitType_Effect, componentSubType: kAudioUnitSubType_PeakLimiter,
            componentManufacturer: kAudioUnitManufacturer_Apple, componentFlags: 0, componentFlagsMask: 0
        )
        var effects: [AVAudioNode] = [pitch, distortion, room, delay, eq]
        if AudioComponentFindNext(nil, &descriptor) != nil {
            effects.append(AVAudioUnitEffect(audioComponentDescription: descriptor))
        }
        engine.attach(player); engine.attach(adapter)
        effects.forEach(engine.attach)
        engine.connect(player, to: adapter, format: format)
        let nodes = [adapter as AVAudioNode] + effects + [engine.mainMixerNode]
        for (source, target) in zip(nodes, nodes.dropFirst()) {
            engine.connect(source, to: target, format: chainFormat)
        }
        eq.bands[0].filterType = .highPass
        eq.bands[1].filterType = .lowPass
        player.volume = 0.82
    }

    func apply(_ sound: Sound) {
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
        eq.bands[0].frequency = sound.low
        eq.bands[0].bypass = sound.low <= 25
        eq.bands[1].frequency = sound.high
        eq.bands[1].bypass = sound.high >= 18_000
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

enum AudioDSP {
    static let sampleRate = 44_100.0
    static let block: AVAudioFrameCount = 4096

    static func render(
        _ input: URL, into output: URL, sound: Sound,
        progress: @Sendable (Double) -> Void = { _ in }
    ) throws -> Double {
        let source = try AVAudioFile(forReading: input)
        let format = source.processingFormat
        guard sound.valid, source.length > 0, source.length <= Int64(UInt32.max) else {
            throw MediaFailure.invalid
        }
        let graph = AudioGraph(format: format)
        graph.apply(sound)
        let engine = graph.engine
        let outFormat = graph.chainFormat
        try engine.enableManualRenderingMode(.offline, format: outFormat, maximumFrameCount: block)
        defer {
            graph.player.stop()
            engine.stop()
            engine.disableManualRenderingMode()
        }
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: format.sampleRate,
            AVNumberOfChannelsKey: outFormat.channelCount,
            AVEncoderBitRateKey: 192_000
        ]
        let file = try AVAudioFile(forWriting: output, settings: settings)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: block) else { throw MediaFailure.invalid }

        try engine.start()
        graph.player.scheduleSegment(source, startingFrame: 0, frameCount: AVAudioFrameCount(source.length), at: nil)
        graph.player.play()
        let target = Int64((Double(source.length) / Double(sound.rate)).rounded())
        let edge = max(1, min(target / 2, Int64(format.sampleRate * 0.012)))
        var written: Int64 = 0
        var stalls = 0
        while written < target {
            try Task.checkCancellation()
            let requested = AVAudioFrameCount(min(Int64(block), target - written))
            let status = try engine.renderOffline(requested, to: buffer)
            switch status {
            case .success:
                if buffer.frameLength > 0 {
                    fadeEdges(buffer, at: written, length: target, edge: edge)
                    try file.write(from: buffer)
                    written += Int64(buffer.frameLength)
                    stalls = 0
                } else {
                    stalls += 1
                }
            case .cannotDoInCurrentContext, .insufficientDataFromInputNode: stalls += 1
            case .error: throw MediaFailure.render
            @unknown default: throw MediaFailure.render
            }
            guard stalls < 64 else { throw MediaFailure.render }
            progress(Double(written) / Double(target))
        }
        return Double(target) / format.sampleRate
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
