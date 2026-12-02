import Accelerate
import AVFoundation
import Foundation

final class VoiceMatch {
    static let sampleRate = 22_050.0
    static let referenceRecordingLimit = 10.0
    static let referenceLimit = 20.0
    static let renderLimit = 300.0
    static let centers: [Float] = [80, 160, 315, 630, 1250, 2500, 5000, 8000]
    private static let size = 1024
    private static let hop = 256
    private static let lifter = 28
    private static let bandSize = 2048
    private let forward: vDSP.DiscreteFourierTransform<Float>
    private let inverse: vDSP.DiscreteFourierTransform<Float>
    private let bandFFT: vDSP.DiscreteFourierTransform<Float>
    private let bandZero = [Float](repeating: 0, count: VoiceMatch.bandSize)
    private let bandWindow: [Float] = {
        var window = [Float](repeating: 0, count: VoiceMatch.bandSize)
        vDSP_hann_window(&window, vDSP_Length(VoiceMatch.bandSize), Int32(vDSP_HANN_NORM))
        return window
    }()
    private let zero = [Float](repeating: 0, count: VoiceMatch.size)
    private let window: [Float] = (0..<VoiceMatch.size).map { index in
        let phase = 2 * Float.pi * Float(index) / Float(VoiceMatch.size)
        return 0.5 - 0.5 * cos(phase)
    }

    init() throws {
        forward = try .init(count: Self.size, direction: .forward, transformType: .complexComplex, ofType: Float.self)
        inverse = try .init(count: Self.size, direction: .inverse, transformType: .complexComplex, ofType: Float.self)
        bandFFT = try .init(count: Self.bandSize, direction: .forward, transformType: .complexComplex, ofType: Float.self)
    }

    static func read(_ url: URL, limit: Double? = nil) throws -> [Float] {
        let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        let format = file.processingFormat
        let length = min(file.length, limit.map { Int64($0 * format.sampleRate) } ?? file.length)
        guard length > 0, let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 8192) else {
            throw MediaFailure.invalid
        }
        let step = format.sampleRate / sampleRate
        let channelCount = Int(format.channelCount)
        var samples: [Float] = []
        samples.reserveCapacity(Int(Double(length) / step))
        var consumed: Int64 = 0
        var next = 0.0
        var previous: Float = 0
        while consumed < length {
            try Task.checkCancellation()
            try file.read(into: buffer, frameCount: AVAudioFrameCount(min(8192, length - consumed)))
            guard buffer.frameLength > 0, let channels = buffer.floatChannelData else { break }
            for frame in 0..<Int(buffer.frameLength) {
                var mixed: Float = 0
                for channel in 0..<channelCount { mixed += channels[channel][frame] }
                mixed /= Float(channelCount)
                let position = Double(consumed + Int64(frame))
                while next <= position {
                    let fraction = Float(position - next)
                    samples.append(mixed + fraction * (previous - mixed))
                    next = Double(samples.count) * step
                }
                previous = mixed
            }
            consumed += Int64(buffer.frameLength)
        }
        guard !samples.isEmpty else { throw MediaFailure.invalid }
        return samples
    }

    func profile(_ samples: [Float]) throws -> VoiceFeatures {
        guard samples.count >= Int(Self.sampleRate), let pitch = try pitch(samples) else { throw VoiceFailure.noVoice }
        return VoiceFeatures(pitch: pitch, syllables: min(12, Self.syllables(samples)),
                             bands: try bands(samples), envelope: try averageEnvelope(samples))
    }

    func transform(_ samples: [Float], toward target: VoiceFeatures, tuning: Settings) throws -> [Float] {
        guard target.valid else { throw MediaFailure.invalid }
        let excerpt = Array(samples.prefix(Int(Self.referenceLimit * Self.sampleRate)))
        let measured = try? profile(excerpt)
        try Task.checkCancellation()
        let source = measured ?? VoiceFeatures(pitch: target.pitch, syllables: 0, bands: target.bands, envelope: target.envelope)
        let values = Self.parameters(source: source, target: target, tuning: tuning)
        let pitched = try render(samples, cents: values.cents, speed: values.speed)
        let base = try warp(pitched, ratio: values.beta)
        let baseBands = try bands(base)
        var gains = Self.tidy(zip(target.bands, baseBands).map { $0 - $1 })
        var output = try render(base, gains: gains)
        var currentBands = try bands(output)
        for _ in 0..<2 {
            let residual = zip(target.bands, currentBands).map { $0 - $1 }
            let next = Self.tidy(zip(gains, residual).map { $0 + 0.6 * $1 })
            let trial = try render(base, gains: next)
            let measured = try bands(trial)
            guard Self.distance(measured, target.bands) < Self.distance(currentBands, target.bands) else { break }
            gains = next
            currentBands = measured
            output = trial
        }
        return output
    }

    static func parameters(source: VoiceFeatures, target: VoiceFeatures, tuning: Settings)
        -> (cents: Float, beta: Float, speed: Float) {
        let cents = min(1200, max(-1200, 1200 * log2(target.pitch / source.pitch) + Float(tuning.semitones * 100)))
        let speed = source.syllables > 0 && target.syllables > 0 ? target.syllables / source.syllables : 1
        let alpha = formantRatio(source.envelope, target.envelope)
        let beta = min(1.35, max(0.75, alpha / pow(2, cents / 1200)))
        return (cents, beta, min(1.35, max(0.75, speed * Float(tuning.speedPercent) / 100)))
    }

    static func tidy(_ gains: [Float]) -> [Float] {
        var values = gains.map { min(6, max(-12, $0)) }
        for index in values.indices.dropFirst() {
            values[index] = min(values[index - 1] + 6, max(values[index - 1] - 6, values[index]))
        }
        for index in values.indices.reversed().dropFirst() {
            values[index] = min(values[index + 1] + 6, max(values[index + 1] - 6, values[index]))
        }
        return values
    }

    static func configure(_ equalizer: AVAudioUnitEQ, gains: [Float]) {
        for (index, band) in equalizer.bands.enumerated() {
            band.filterType = .parametric
            band.frequency = centers[index]
            band.bandwidth = 1
            band.gain = gains[index]
            band.bypass = false
        }
    }

    static func write(_ samples: [Float], to url: URL) throws {
        let format = try audioFormat()
        let buffer = try pcm(samples, format: format)
        let file = try AVAudioFile(forWriting: url, settings: format.settings)
        try file.write(from: buffer)
    }

    private func pitch(_ samples: [Float]) throws -> Float? {
        let n = Self.size, low = Int(ceil(Self.sampleRate / 500)), high = Int(Self.sampleRate / 60)
        let peak = samples.reduce(0) { max($0, abs($1)) }
        guard peak >= 0.004 else { return nil }
        let taper = peak * 0.05
        var values: [Float] = []
        var correlations = [Float](repeating: 0, count: high + 1)
        try samples.withUnsafeBufferPointer { buffer in
            guard let start = buffer.baseAddress else { return }
            for offset in stride(from: 0, to: samples.count - n - high, by: Self.hop) {
                try Task.checkCancellation()
                let frame = start + offset
                var energy: Float = 0
                vDSP_svesq(frame, 1, &energy, vDSP_Length(n))
                guard sqrt(energy / Float(n)) > taper else { continue }
                var best: Float = 0
                for lag in low...high {
                    var product: Float = 0, other: Float = 0
                    vDSP_dotpr(frame, 1, frame + lag, 1, &product, vDSP_Length(n))
                    vDSP_svesq(frame + lag, 1, &other, vDSP_Length(n))
                    correlations[lag] = product / (sqrt(energy * other) + 1e-9)
                    best = max(best, correlations[lag])
                }
                guard best > 0.60, let lag = (low...high).first(where: { lag in
                    let value = correlations[lag]
                    return value >= max(0.60, best * 0.90) && (lag == low || value >= correlations[lag - 1])
                        && (lag == high || value >= correlations[lag + 1])
                }) else { continue }
                values.append(Float(Self.sampleRate) / Float(lag))
            }
        }
        guard values.count >= 8 else { return nil }
        return values.sorted()[values.count / 2]
    }

    private func averageEnvelope(_ samples: [Float]) throws -> [Float] {
        let size = Self.size
        let peak = samples.reduce(0) { max($0, abs($1)) }
        var averaged = [Float](repeating: 0, count: size / 2 + 1)
        var frames: Float = 0
        for offset in stride(from: 0, to: max(0, samples.count - size + 1), by: Self.hop) {
            try Task.checkCancellation()
            let segment = windowed(samples, offset: offset)
            guard sqrt(segment.reduce(0) { $0 + $1 * $1 } / Float(size)) > peak * 0.05 else { continue }
            let shape = envelope(transform(forward, segment, zero))
            for bin in averaged.indices { averaged[bin] += shape[bin] }
            frames += 1
        }
        return averaged.map { $0 / max(1, frames) }
    }

    private func bands(_ samples: [Float]) throws -> [Float] {
        let size = Self.bandSize
        let peak = samples.reduce(0) { max($0, abs($1)) }
        var power = [Float](repeating: 0, count: size / 2 + 1)
        for offset in stride(from: 0, to: max(0, samples.count - size + 1), by: size / 2) {
            try Task.checkCancellation()
            let raw = samples[offset..<(offset + size)]
            guard sqrt(raw.reduce(0) { $0 + $1 * $1 } / Float(size)) > peak * 0.03 else { continue }
            let segment = zip(raw, bandWindow).map { $0 * $1 }
            let frame = transform(bandFFT, segment, bandZero)
            for bin in 1...size / 2 {
                power[bin] += frame.real[bin] * frame.real[bin] + frame.imag[bin] * frame.imag[bin]
            }
        }
        let total = power.reduce(0, +) + 1e-12
        return Self.centers.map { center in
            let bins = Float(size) / Float(Self.sampleRate)
            let low = max(1, Int(center * bins / 1.414))
            let high = min(size / 2, Int(center * bins * 1.414))
            let ratio = (power[low...high].reduce(0, +) + 1e-12) / total
            return max(-160, min(0, 10 * log10(ratio)))
        }
    }

    private func windowed(_ samples: [Float], offset: Int) -> [Float] {
        window.enumerated().map { index, weight in samples[offset + index] * weight }
    }

    private func transform(_ engine: vDSP.DiscreteFourierTransform<Float>, _ input: [Float], _ imaginary: [Float])
        -> (real: [Float], imag: [Float]) {
        var real = imaginary, imag = imaginary
        engine.transform(inputReal: input, inputImaginary: imaginary, outputReal: &real, outputImaginary: &imag)
        return (real, imag)
    }

    private func envelope(_ frame: (real: [Float], imag: [Float])) -> [Float] {
        let logMagnitude = zip(frame.real, frame.imag).map { log(hypot($0, $1) + 1e-6) }
        var cepstrum = transform(inverse, logMagnitude, zero).real.map { $0 / Float(Self.size) }
        for index in Self.lifter..<(Self.size - Self.lifter + 1) { cepstrum[index] = 0 }
        return transform(forward, cepstrum, zero).real
    }

    private static func interpolate(_ bins: [Float], _ position: Float) -> Float {
        let value = min(Float(size / 2), max(0, position))
        let index = Int(value)
        let fraction = value - Float(index)
        return bins[index] + fraction * (bins[min(index + 1, size / 2)] - bins[index])
    }

    private static func formantRatio(_ source: [Float], _ target: [Float]) -> Float {
        let low = Int(200 * Double(size) / sampleRate), high = Int(4000 * Double(size) / sampleRate)
        var best: Float = .greatestFiniteMagnitude
        var ratio: Float = 1
        for value in 70...150 {
            let scale = Float(value) / 100
            let differences = (low...high).map { target[$0] - interpolate(source, Float($0) / scale) }
            let mean = differences.reduce(0, +) / Float(differences.count)
            let error = differences.reduce(0) { $0 + ($1 - mean) * ($1 - mean) }
            if error < best { best = error; ratio = scale }
        }
        return ratio
    }

    private func warp(_ samples: [Float], ratio: Float) throws -> [Float] {
        guard abs(ratio - 1) >= 0.01 else { return samples }
        let size = Self.size
        let padded = Array(repeating: Float.zero, count: size / 2) + samples + Array(repeating: 0, count: size)
        var output = [Float](repeating: 0, count: padded.count)
        var weight = output
        for offset in stride(from: 0, through: padded.count - size, by: Self.hop) {
            try Task.checkCancellation()
            var frame = transform(forward, windowed(padded, offset: offset), zero)
            let shape = envelope(frame)
            for bin in 0...size / 2 {
                let delta = Self.interpolate(shape, Float(bin) / ratio) - shape[bin]
                let gain = exp(min(2, max(-2, delta)))
                frame.real[bin] *= gain
                frame.imag[bin] *= gain
                if bin > 0 && bin < size / 2 {
                    frame.real[size - bin] *= gain
                    frame.imag[size - bin] *= gain
                }
            }
            let block = transform(inverse, frame.real, frame.imag).real
            for index in 0..<size {
                output[offset + index] += block[index] / Float(size) * window[index]
                weight[offset + index] += window[index] * window[index]
            }
        }
        return (size / 2..<(size / 2 + samples.count)).map { output[$0] / max(0.001, weight[$0]) }
    }

    private static func syllables(_ samples: [Float]) -> Float {
        let width = Int(sampleRate * 0.01)
        let levels = stride(from: 0, to: max(0, samples.count - width + 1), by: width).map { start -> Float in
            let power = samples[start..<(start + width)].reduce(0) { $0 + $1 * $1 }
            return 20 * log10(sqrt(power / Float(width)) + 1e-7)
        }
        guard let peak = levels.max(), levels.count > 20 else { return 0 }
        let smooth = levels.indices.map { index -> Float in
            let range = levels[max(0, index - 2)...min(levels.count - 1, index + 2)]
            return range.reduce(0, +) / Float(range.count)
        }
        let voiced = smooth.filter { $0 > peak - 35 }.count
        var count = 0, last = -100
        for index in 7..<(smooth.count - 7)
            where index - last >= 12 && smooth[index] > peak - 25
            && smooth[index] == smooth[(index - 7)...(index + 7)].max() {
            last = index
            count += 1
        }
        return voiced > 0 ? Float(count) / (Float(voiced) * 0.01) : 0
    }

    private static func distance(_ lhs: [Float], _ rhs: [Float]) -> Float {
        zip(lhs, rhs).reduce(0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }
    }

    private static func audioFormat() throws -> AVAudioFormat {
        guard let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1) else { throw MediaFailure.render }
        return format
    }

    private static func pcm(_ samples: [Float], format: AVAudioFormat) throws -> AVAudioPCMBuffer {
        guard !samples.isEmpty, samples.count <= Int(UInt32.max),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count)),
              let channel = buffer.floatChannelData?[0] else { throw MediaFailure.render }
        buffer.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { if let start = $0.baseAddress { channel.update(from: start, count: $0.count) } }
        return buffer
    }

    private func render(_ samples: [Float], cents: Float = 0, speed: Float = 1,
                        gains: [Float]? = nil) throws -> [Float] {
        if cents == 0 && speed == 1 && gains == nil { return samples }
        let engine = AVAudioEngine()
        let player = AVAudioPlayerNode()
        let format = try Self.audioFormat()
        let input = try Self.pcm(samples, format: format)
        engine.attach(player)
        if let gains {
            let equalizer = AVAudioUnitEQ(numberOfBands: Self.centers.count)
            Self.configure(equalizer, gains: gains)
            engine.attach(equalizer)
            engine.connect(player, to: equalizer, format: format)
            engine.connect(equalizer, to: engine.mainMixerNode, format: format)
        } else {
            let pitch = AVAudioUnitTimePitch()
            pitch.pitch = cents
            pitch.rate = speed
            pitch.overlap = 32
            engine.attach(pitch)
            engine.connect(player, to: pitch, format: format)
            engine.connect(pitch, to: engine.mainMixerNode, format: format)
        }
        try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: 4096)
        try engine.start()
        defer { player.stop(); engine.stop() }
        player.scheduleBuffer(input)
        player.play()
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 4096) else { throw MediaFailure.render }
        let duration = max(1, Int((Double(samples.count) / Double(speed)).rounded()))
        var output: [Float] = []
        output.reserveCapacity(duration)
        var stalled = 0
        while output.count < duration {
            try Task.checkCancellation()
            let status = try engine.renderOffline(AVAudioFrameCount(min(4096, duration - output.count)), to: buffer)
            if status == .success, buffer.frameLength > 0, let data = buffer.floatChannelData?[0] {
                output.append(contentsOf: UnsafeBufferPointer(start: data, count: Int(buffer.frameLength)))
                stalled = 0
            } else {
                stalled += 1
                guard status != .error, stalled < 40 else { throw MediaFailure.render }
            }
        }
        return output
    }
}

enum VoiceFailure: LocalizedError {
    case noVoice, invalidPackage, headphones, clipTooLong, liveUnsupported

    var errorDescription: String? {
        switch self {
        case .noVoice: return L.t("voice.noVoice")
        case .invalidPackage: return L.t("voice.invalidFile")
        case .headphones: return L.t("live.headphones")
        case .clipTooLong: return L.t("voice.clipTooLong")
        case .liveUnsupported: return L.t("live.unsupported")
        }
    }
}
