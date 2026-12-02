import Accelerate
import AVFoundation
import CoreML
import Foundation

struct VoiceEmbedding: Codable, Equatable, Sendable {
    static let currentVersion = 1
    static let dimension = 256
    static let spectrumBins = 513
    var version = VoiceEmbedding.currentVersion
    let values: [Float]
    let spectrum: [Float]

    var valid: Bool {
        version == Self.currentVersion && values.count == Self.dimension && values.allSatisfy { $0.isFinite && abs($0) <= 1_000 }
            && values.contains { $0 != 0 }
            && spectrum.count == Self.spectrumBins && spectrum.allSatisfy { (0...1).contains($0) }
            && spectrum.contains { $0 > 0 }
    }
}

final class VoiceEngine: @unchecked Sendable {
    enum Failure: Error { case modelUnavailable, invalidTensor, invalidAudio }

    static let shared = VoiceEngine(bundle: .main)
    static let sampleRate = 22_050.0
    static let windowFrames = 220_500
    private static let fftSize = 1_024
    private static let hop = 256
    private static let bins = VoiceEmbedding.spectrumBins
    private static let timeBins = windowFrames / hop
    private static let outputFrames = timeBins * hop
    private static let step = 775 * hop
    private static let overlap = outputFrames - step
    private static let latentChannels = 192

    private let lock = NSLock()
    private let reference: Model
    private let converter: Model

    convenience init(bundle: Bundle) {
        self.init(reference: bundle.url(forResource: "Reference", withExtension: "mlmodelc"),
                  converter: bundle.url(forResource: "Converter", withExtension: "mlmodelc"))
    }

    init(reference: URL?, converter: URL?) {
        self.reference = Model(url: reference)
        self.converter = Model(url: converter)
    }

    static func read(_ url: URL, limit: Double? = nil) throws -> [Float] {
        let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        let native = file.processingFormat
        let length = min(file.length, limit.map { AVAudioFramePosition($0 * native.sampleRate) } ?? file.length)
        let capacity: AVAudioFrameCount = 8192
        guard length > 0,
              let mono = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1),
              let input = AVAudioPCMBuffer(pcmFormat: native, frameCapacity: capacity) else { throw Failure.invalidAudio }
        let frames = max(1, Int((Double(length) * sampleRate / native.sampleRate).rounded()))
        var samples: [Float] = []
        samples.reserveCapacity(frames)
        if native == mono {
            while file.framePosition < length {
                try Task.checkCancellation()
                let count = AVAudioFrameCount(min(AVAudioFramePosition(capacity), length - file.framePosition))
                try file.read(into: input, frameCount: count)
                guard let data = input.floatChannelData, input.frameLength > 0 else { throw Failure.invalidAudio }
                samples.append(contentsOf: UnsafeBufferPointer(start: data[0], count: Int(input.frameLength)))
            }
            return samples
        }
        guard let converter = AVAudioConverter(from: native, to: mono),
              let output = AVAudioPCMBuffer(pcmFormat: mono, frameCapacity: capacity),
              let data = output.floatChannelData else { throw Failure.invalidAudio }
        converter.sampleRateConverterQuality = AVAudioQuality.max.rawValue
        var stalls = 0
        while samples.count < frames {
            try Task.checkCancellation()
            let position = file.framePosition
            var readError: Error?
            var conversionError: NSError?
            output.frameLength = 0
            let status = converter.convert(to: output, error: &conversionError) { requested, status in
                let remaining = length - file.framePosition
                guard remaining > 0, readError == nil else { status.pointee = .endOfStream; return nil }
                do {
                    let count = AVAudioFrameCount(min(AVAudioFramePosition(min(requested, capacity)), remaining))
                    try file.read(into: input, frameCount: count)
                    guard input.frameLength > 0 else { status.pointee = .endOfStream; return nil }
                    status.pointee = .haveData
                    return input
                } catch {
                    readError = error
                    status.pointee = .endOfStream
                    return nil
                }
            }
            if let error = readError ?? conversionError { throw error }
            guard status != .error else { throw Failure.invalidAudio }
            let count = min(Int(output.frameLength), frames - samples.count)
            samples.append(contentsOf: UnsafeBufferPointer(start: data[0], count: count))
            if status == .endOfStream { break }
            stalls = count == 0 && file.framePosition == position ? stalls + 1 : 0
            guard stalls < 16 else { throw Failure.invalidAudio }
        }
        let tail = max(1, Int(ceil(Double(converter.primeInfo.trailingFrames) * sampleRate / native.sampleRate)))
        guard !samples.isEmpty, frames - samples.count <= tail else { throw Failure.invalidAudio }
        samples.append(contentsOf: repeatElement(0, count: frames - samples.count))
        return samples
    }

    func enroll(_ samples: [Float]) throws -> VoiceEmbedding {
        guard reference.url != nil else { throw Failure.modelUnavailable }
        guard !samples.isEmpty, samples.allSatisfy(\.isFinite) else { throw Failure.invalidAudio }
        let analysis = try Analysis()
        let values = try encode(samples.prefix(Self.windowFrames), using: analysis)
        let embedding = VoiceEmbedding(values: values, spectrum: try analysis.powerSpectrum(samples[...]))
        guard embedding.valid else { throw Failure.invalidAudio }
        return embedding
    }

    func convert(_ samples: [Float], toward target: VoiceEmbedding, sourceReference: [Float]? = nil,
                 progress: (Double) -> Void = { _ in }) throws -> [Float] {
        guard reference.url != nil, converter.url != nil else { throw Failure.modelUnavailable }
        guard target.valid, !samples.isEmpty, samples.allSatisfy(\.isFinite) else { throw Failure.invalidAudio }
        let analysis = try Analysis()
        let source = try encode((sourceReference ?? samples).prefix(Self.windowFrames), using: analysis)
        let sourceTensor = try Self.embeddingTensor(source)
        let targetTensor = try Self.embeddingTensor(target.values)
        let noise = try Self.noiseTensor()
        var result = [Float](repeating: 0, count: samples.count)
        var start = 0
        while start < samples.count {
            try Task.checkCancellation()
            let inputEnd = min(samples.count, start + Self.windowFrames)
            let spectrum = try analysis.spectrogram(samples[start..<inputEnd])
            let inputs = ["spectrogram": spectrum, "noise": noise,
                          "source_embedding": sourceTensor, "target_embedding": targetTensor]
            let chunk = try predict(converter, inputs: inputs, shape: [1, 1, Self.outputFrames], axis: 2)
            let count = min(chunk.count, samples.count - start)
            let blend = start == 0 ? 0 : min(count, Self.overlap)
            for index in 0..<blend {
                let weight = Float(index + 1) / Float(Self.overlap + 1)
                result[start + index] += weight * (chunk[index] - result[start + index])
            }
            result.replaceSubrange((start + blend)..<(start + count), with: chunk[blend..<count])
            progress(0.92 * Double(start + count) / Double(samples.count))
            if inputEnd == samples.count {
                let tail = samples.count - start - count
                if tail > 0 {
                    let last = chunk[count - 1]
                    for index in 0..<tail {
                        result[start + count + index] = last * Float(tail - index - 1) / Float(tail)
                    }
                }
                break
            }
            start += Self.step
        }
        let repaired = try analysis.repair(result, target: target.spectrum)
        let matched = try Self.align(repaired, to: samples)
        progress(1)
        return matched
    }

    func convertOrFallback(
        _ samples: () throws -> [Float], toward target: VoiceEmbedding?,
        progress: (Double) -> Void = { _ in }, fallback: () throws -> [Float]
    ) throws -> (samples: [Float], usedEngine: Bool) {
        if let target, reference.url != nil, converter.url != nil {
            do {
                return (try convert(samples(), toward: target, progress: progress), true)
            } catch {
                try Task.checkCancellation()
                if let cancellation = error as? CancellationError { throw cancellation }
            }
        }
        try Task.checkCancellation()
        return (try fallback(), false)
    }

    private func encode(_ samples: ArraySlice<Float>, using analysis: Analysis) throws -> [Float] {
        let spectrum = try analysis.spectrogram(samples)
        return try predict(reference, inputs: ["spectrogram": spectrum], shape: [1, VoiceEmbedding.dimension, 1], axis: 1)
    }

    private func predict(_ slot: Model, inputs: [String: MLMultiArray], shape: [Int], axis: Int) throws -> [Float] {
        let features = try MLDictionaryFeatureProvider(dictionary: inputs.mapValues { MLFeatureValue(multiArray: $0) })
        lock.lock()
        defer { lock.unlock() }
        try Task.checkCancellation()
        return try slot.perform { model in
            let prediction = try model.prediction(from: features)
            guard let array = prediction.featureValue(for: "output")?.multiArrayValue,
                  array.dataType == .float32, array.shape.map(\.intValue) == shape else { throw Failure.invalidTensor }
            let values = array.dataPointer.assumingMemoryBound(to: Float.self)
            let stride = array.strides[axis].intValue
            let output = (0..<shape[axis]).map { values[$0 * stride] }
            guard output.allSatisfy(\.isFinite) else { throw Failure.invalidTensor }
            return output
        }
    }

    private final class Model {
        let url: URL?
        var model: MLModel?
        var cpuOnly = false
        var unavailable = false

        init(url: URL?) { self.url = url }

        func perform<T>(_ prediction: (MLModel) throws -> T) throws -> T {
            guard let url, !unavailable else { throw Failure.modelUnavailable }
            do {
                return try prediction(load(url))
            } catch {
                try Task.checkCancellation()
                model = nil
                if cpuOnly {
                    throw error
                }
                cpuOnly = true
                return try prediction(load(url))
            }
        }

        private func load(_ url: URL) throws -> MLModel {
            if let model { return model }
            let config = MLModelConfiguration()
            config.computeUnits = cpuOnly ? .cpuOnly : .cpuAndGPU
            do {
                let loaded = try MLModel(contentsOf: url, configuration: config)
                model = loaded
                return loaded
            } catch {
                unavailable = cpuOnly
                throw error
            }
        }
    }

    private static func embeddingTensor(_ embedding: [Float]) throws -> MLMultiArray {
        let tensor = try MLMultiArray(shape: [1, NSNumber(value: VoiceEmbedding.dimension), 1], dataType: .float32)
        let pointer = tensor.dataPointer.assumingMemoryBound(to: Float.self)
        let stride = tensor.strides[1].intValue
        for index in embedding.indices { pointer[index * stride] = embedding[index] }
        return tensor
    }

    private static func noiseTensor() throws -> MLMultiArray {
        let noise = try MLMultiArray(shape: [1, NSNumber(value: latentChannels), NSNumber(value: timeBins)], dataType: .float32)
        let pointer = noise.dataPointer.assumingMemoryBound(to: Float.self)
        let channelStride = noise.strides[1].intValue, timeStride = noise.strides[2].intValue
        for channel in 0..<latentChannels {
            for frame in 0..<timeBins {
                pointer[channel * channelStride + frame * timeStride] = noiseSamples[channel * timeBins + frame]
            }
        }
        return noise
    }

    private static let noiseSamples: [Float] = {
        var generator = MersenneTwister(seed: 5_183)
        var samples = (0..<(latentChannels * timeBins)).map { _ in
            Float(generator.next() & 0x00FF_FFFF) / 16_777_216
        }
        for offset in stride(from: 0, to: samples.count, by: 16) {
            for index in offset..<(offset + 8) {
                let radius = sqrt(-2 * log(1 - samples[index]))
                let angle = Float(2 * Double.pi * Double(samples[index + 8]))
                samples[index] = radius * cos(angle)
                samples[index + 8] = radius * sin(angle)
            }
        }
        return samples
    }()

    private struct MersenneTwister {
        private var words = [UInt32](repeating: 0, count: 624)
        private var cursor = 624

        init(seed: UInt32) {
            words[0] = seed
            for index in 1..<words.count {
                let previous = words[index - 1]
                words[index] = 1_812_433_253 &* (previous ^ (previous >> 30)) &+ UInt32(index)
            }
        }

        mutating func next() -> UInt32 {
            if cursor == words.count {
                for index in words.indices {
                    let joined = (words[index] & 0x8000_0000) | (words[(index + 1) % 624] & 0x7FFF_FFFF)
                    let odd: UInt32 = joined.isMultiple(of: 2) ? 0 : 0x9908_B0DF
                    words[index] = words[(index + 397) % 624] ^ (joined >> 1) ^ odd
                }
                cursor = 0
            }
            var value = words[cursor]
            cursor += 1
            value ^= value >> 11
            value ^= (value << 7) & 0x9D2C_5680
            value ^= (value << 15) & 0xEFC6_0000
            return value ^ (value >> 18)
        }
    }

    private static func align(_ samples: [Float], to source: [Float]) throws -> [Float] {
        let peak = samples.reduce(Float.zero) { max($0, abs($1)) }
        guard peak.isFinite else { throw Failure.invalidAudio }
        guard let desired = try LoudnessMeter.mono(source, rate: sampleRate) else {
            return [Float](repeating: 0, count: samples.count)
        }
        guard let current = try LoudnessMeter.mono(samples, rate: sampleRate), peak > 0 else { throw Failure.invalidAudio }
        let gain = min(0.98 / peak, Float(pow(10, (desired - current) / 20)))
        return vDSP.multiply(gain, samples)
    }

    private final class Analysis {
        private let forward: vDSP.DiscreteFourierTransform<Float>
        private let window: [Float] = (0..<VoiceEngine.fftSize).map {
            0.5 - 0.5 * cos(2 * Float.pi * Float($0) / Float(VoiceEngine.fftSize))
        }
        private let zero = [Float](repeating: 0, count: VoiceEngine.fftSize)
        private var input = [Float](repeating: 0, count: VoiceEngine.fftSize)
        private var real = [Float](repeating: 0, count: VoiceEngine.fftSize)
        private var imaginary = [Float](repeating: 0, count: VoiceEngine.fftSize)

        init() throws {
            forward = try .init(count: fftSize, direction: .forward, transformType: .complexComplex, ofType: Float.self)
        }

        func spectrogram(_ audio: ArraySlice<Float>) throws -> MLMultiArray {
            let output = try MLMultiArray(shape: [1, NSNumber(value: bins), NSNumber(value: timeBins)], dataType: .float32)
            let values = output.dataPointer.assumingMemoryBound(to: Float.self)
            let binStride = output.strides[1].intValue, frameStride = output.strides[2].intValue
            let side = (fftSize - hop) / 2
            for frame in 0..<timeBins {
                if frame.isMultiple(of: 32) { try Task.checkCancellation() }
                for index in 0..<fftSize {
                    var at = frame * hop + index - side
                    if at < 0 { at = -at }
                    if at >= windowFrames { at = 2 * (windowFrames - 1) - at }
                    input[index] = at < audio.count ? audio[audio.startIndex + at] * window[index] : 0
                }
                transform()
                for bin in 0..<bins {
                    let power = real[bin] * real[bin] + imaginary[bin] * imaginary[bin]
                    values[bin * binStride + frame * frameStride] = sqrt(power + 1e-6)
                }
            }
            return output
        }

        func powerSpectrum(_ samples: ArraySlice<Float>) throws -> [Float] {
            let frames = min(fftSize, samples.count)
            guard frames > 0 else { throw Failure.invalidAudio }
            let periodic = frames == fftSize ? window : (0..<frames).map {
                0.5 - 0.5 * cos(2 * Float.pi * Float($0) / Float(frames))
            }
            var power = [Double](repeating: 0, count: bins)
            for offset in stride(from: samples.startIndex, through: samples.endIndex - frames, by: frames - frames / 2) {
                try Task.checkCancellation()
                let frame = samples[offset..<(offset + frames)]
                let mean = frame.reduce(0, +) / Float(frames)
                for index in 0..<frames { input[index] = (frame[offset + index] - mean) * periodic[index] }
                if frames < fftSize { input.replaceSubrange(frames..<fftSize, with: zero[frames...]) }
                transform()
                for bin in power.indices {
                    power[bin] += Double(real[bin] * real[bin] + imaginary[bin] * imaginary[bin])
                }
            }
            power[0] *= 0.5
            power[bins - 1] *= 0.5
            let total = power.reduce(0, +)
            return power.map { Float($0 / max(total, 1e-20)) }
        }

        func repair(_ samples: [Float], target: [Float]) throws -> [Float] {
            let actual = try powerSpectrum(samples[...])
            let hertz = sampleRate / Double(fftSize)
            let middle = (Int(ceil(700 / hertz))...Int(3500 / hertz))
            let high = (Int(ceil(3600 / hertz))...Int(6900 / hertz))
            let actualScale = max(1e-12, middle.reduce(0.0) { $0 + Double(actual[$1]) })
            let targetScale = max(1e-12, middle.reduce(0.0) { $0 + Double(target[$1]) })
            let measured = actual.map { max(1e-12, Double($0) / actualScale) }
            let expected = target.map { max(1e-12, Double($0) / targetScale) }
            let tonal = measured.map { 10 * log10($0) }
            let slopes = tonal.indices.map { bin -> Double in
                let nearby = ((bin - 5)...(bin + 5)).map { tonal.indices.contains($0) ? tonal[$0] : 0 }
                return tonal[bin] - nearby.sorted()[5]
            }
            let excess = zip(measured, expected).map { 10 * log10($0 / $1) }
            var candidates: [Int] = []
            var bin = 1
            while bin < bins - 1 {
                if slopes[bin] >= 8, slopes[bin] > slopes[bin - 1] {
                    var end = bin
                    while end < bins - 1, slopes[end + 1] == slopes[bin] { end += 1 }
                    if end < bins - 1, slopes[end] > slopes[end + 1] { candidates.append((bin + end) / 2) }
                    bin = end
                }
                bin += 1
            }
            var peaks: [Int] = []
            for index in candidates.sorted(by: { (slopes[$0], $0) > (slopes[$1], $1) }) {
                if peaks.allSatisfy({ abs($0 - index) >= 12 }) { peaks.append(index) }
            }
            let highActual = high.reduce(0.0) { $0 + Double(actual[$1]) / actualScale }
            let highTarget = high.reduce(0.0) { $0 + Double(target[$1]) / targetScale }
            let boost = min(1.8, max(0, 2.5 * log10(max(1e-12, highTarget) / max(1e-12, highActual))))
            let notches = peaks.sorted { (excess[$0], -$0) > (excess[$1], -$1) }.prefix(8).compactMap { bin -> (Double, Double)? in
                let frequency = Double(bin) * hertz
                guard frequency > 1800, frequency < 6500, excess[bin] > 7 else { return nil }
                return (frequency, min(1.5, (excess[bin] - 7) / 6))
            }
            let grid = (0...256).map { index -> Double in
                let frequency = Double(index) * sampleRate / 512
                var gain = boost * min(1, max(0, (frequency - 3500) / 1500))
                for (center, depth) in notches {
                    let offset = (frequency - center) / 120
                    gain -= depth * exp(-0.5 * offset * offset)
                }
                return pow(10, min(1.8, max(-2.5, gain)) / 20)
            }
            return try Self.applyFIR(grid, to: samples)
        }

        private func transform() {
            forward.transform(inputReal: input, inputImaginary: zero, outputReal: &real, outputImaginary: &imaginary)
        }

        private static func applyFIR(_ grid: [Double], to samples: [Float]) throws -> [Float] {
            let fft = try vDSP.DiscreteFourierTransform<Double>(count: 512, direction: .inverse,
                                                                transformType: .complexComplex, ofType: Double.self)
            let symmetric = grid + grid[1..<256].reversed()
            let zero = [Double](repeating: 0, count: 512)
            var impulse = zero
            var imaginary = zero
            fft.transform(inputReal: symmetric, inputImaginary: zero, outputReal: &impulse, outputImaginary: &imaginary)
            let half = 64
            let taps = (-half...half).map { offset in
                let hamming = 0.54 + 0.46 * cos(Double.pi * Double(offset) / Double(half))
                return Float(hamming * impulse[(512 + offset) % 512] / 512)
            }
            let margin = [Float](repeating: 0, count: half)
            let padded = margin + samples + margin
            var output = [Float](repeating: 0, count: samples.count)
            try padded.withUnsafeBufferPointer { input in
                try output.withUnsafeMutableBufferPointer { result in
                    guard let source = input.baseAddress, let destination = result.baseAddress else { throw Failure.invalidAudio }
                    for start in stride(from: 0, to: samples.count, by: 8_192) {
                        try Task.checkCancellation()
                        let count = min(8_192, samples.count - start)
                        vDSP_conv(source + start, 1, taps, 1, destination + start, 1,
                                  vDSP_Length(count), vDSP_Length(taps.count))
                    }
                }
            }
            return output
        }
    }
}
