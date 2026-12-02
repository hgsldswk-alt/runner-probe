import AVFoundation
import XCTest
@testable import VoiceChanger

final class AudioDSPTests: XCTestCase {
    func testMono44100RendersEveryEffectInStereoAtExpectedDuration() throws {
        try self.checkRenderedEffects { effect, before, after, duration in
            let expected = before.duration / Double(effect.preset.rate)
            XCTAssertEqual(duration, expected, accuracy: 1 / before.rate, effect.id)
            XCTAssertEqual(after.file.processingFormat.channelCount, 2, effect.id)
            XCTAssertEqual(after.rate, before.rate, effect.id)
            XCTAssertEqual(after.duration, expected, accuracy: 1024 / before.rate, effect.id)
        }
    }

    func testRenderedEffectsMatchSourceRMSAndPeakCeiling() throws {
        try self.checkRenderedEffects { effect, before, after, _ in
            let original = try before.levels()
            let output = try after.levels()
            XCTAssertLessThanOrEqual(abs(output.rmsDB - original.rmsDB), 2, effect.id)
            XCTAssertLessThanOrEqual(output.peakDB, -1, effect.id)
        }
    }

    func testMediaIOReversePreservesMonoAndStereoFrames() throws {
        let folder = try self.makeFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        let frames = AudioDSP.block + 137
        let channelCounts: [AVAudioChannelCount] = [1, 2]
        for channels in channelCounts {
            let source = folder.appendingPathComponent("reverse-source-\(channels).caf")
            let output = folder.appendingPathComponent("reverse-output-\(channels).caf")
            let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 44_100, channels: channels))
            let input = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames))
            let samples = try XCTUnwrap(input.floatChannelData)
            input.frameLength = frames
            for channel in 0..<Int(channels) {
                for frame in 0..<Int(frames) {
                    samples[channel][frame] = Float(frame + 1) / Float(frames) * (channel == 0 ? 0.5 : -0.25)
                }
            }
            do {
                let file = try AVAudioFile(forWriting: source, settings: format.settings)
                try file.write(from: input)
            }
            try MediaIO.reverse(source, to: output)

            let file = try AVAudioFile(forReading: output)
            XCTAssertEqual(file.length, Int64(frames))
            XCTAssertEqual(file.processingFormat.sampleRate, format.sampleRate)
            XCTAssertEqual(file.processingFormat.channelCount, channels)
            let reversed = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: frames))
            try file.read(into: reversed)
            XCTAssertEqual(reversed.frameLength, frames)
            let reversedSamples = try XCTUnwrap(reversed.floatChannelData)
            for channel in 0..<min(Int(channels), Int(file.processingFormat.channelCount)) {
                let actual = Array(UnsafeBufferPointer(start: reversedSamples[channel], count: Int(reversed.frameLength)))
                let expected = UnsafeBufferPointer(start: samples[channel], count: Int(frames)).reversed()
                XCTAssertEqual(actual, Array(expected))
            }
        }
    }

    private func checkRenderedEffects(
        _ check: (Effect, EffectAudio.Signal, EffectAudio.Signal, Double) throws -> Void
    ) throws {
        let folder = try self.makeFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        let source = folder.appendingPathComponent("mono.caf")
        let reversed = folder.appendingPathComponent("reversed.caf")
        // Keep energy in the range shared by the narrow-band presets and add a short loud syllable.
        try EffectAudio.write(source, seconds: 3,
                              frequency: { 970 + 170 * sin(2 * .pi * 2.7 * $0) },
                              gain: { time in
                                  if (1.3...1.38).contains(time) { return 1.6 }
                                  let syllable = sin(2 * .pi * 2.2 * time)
                                  return 0.15 + 0.2 * syllable * syllable
                              },
                              noise: 0.005)
        try MediaIO.reverse(source, to: reversed)
        let before = try EffectAudio.Signal(source)
        XCTAssertEqual(before.file.processingFormat.channelCount, 1)
        XCTAssertEqual(before.rate, 44_100)
        for effect in Effect.allCases {
            let output = folder.appendingPathComponent(effect.id).appendingPathExtension("m4a")
            let sound = effect.preset
            do {
                let duration = try AudioDSP.render(sound.reversed ? reversed : source, into: output, sound: sound)
                try check(effect, before, EffectAudio.Signal(output), duration)
            } catch {
                XCTFail("\(effect.id): \(error)")
            }
        }
    }

    private func makeFolder() throws -> URL {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        return folder
    }
}
