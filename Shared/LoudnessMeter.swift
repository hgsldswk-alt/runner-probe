import AVFoundation
import Foundation

struct LoudnessMeter {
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
        self.init(rate: format.sampleRate, channelCount: Int(format.channelCount))
    }

    init(rate: Double, channelCount: Int) {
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
        let alpha = sin(angle)
        let b = (1 + cosAngle) / 2
        let highPass = Biquad(b, -2 * b, b, 1 + alpha, -2 * cosAngle, 1 - alpha)
        let weights: [Double]
        switch channelCount {
        case 4: weights = [1, 1, 1.41, 1.41]
        case 5: weights = [1, 1, 1, 1.41, 1.41]
        case 6: weights = [1, 1, 1, 0, 1.41, 1.41]
        default: weights = Array(repeating: 1, count: channelCount)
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

    static func mono(_ samples: [Float], rate: Double) throws -> Double? {
        var meter = LoudnessMeter(rate: rate, channelCount: 1)
        for index in samples.indices {
            if index.isMultiple(of: 4096) { try Task.checkCancellation() }
            let energy = meter.channels[0].energy(samples[index])
            try meter.addEnergy(energy)
        }
        return meter.integrated
    }

    mutating func add(_ buffer: AVAudioPCMBuffer) throws {
        guard let samples = buffer.floatChannelData else { throw VoiceEngine.Failure.invalidAudio }
        for frame in 0..<Int(buffer.frameLength) {
            var energy = 0.0
            for channel in channels.indices {
                energy += channels[channel].energy(samples[channel][frame])
            }
            try addEnergy(energy)
        }
    }

    private mutating func addEnergy(_ energy: Double) throws {
        guard energy.isFinite else { throw VoiceEngine.Failure.invalidAudio }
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
