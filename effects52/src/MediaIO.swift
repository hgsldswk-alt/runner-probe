import AVFoundation
import CoreVideo
import Foundation
import UniformTypeIdentifiers

enum MediaFailure: LocalizedError {
    case permission, unsupported, invalid, noAudio, noVideo, limit(Int), space, render, photos
    var errorDescription: String? {
        switch self {
        case .permission: return L.t("error.permission")
        case .unsupported: return L.t("error.unsupported")
        case .invalid: return L.t("error.invalid")
        case .noAudio: return L.t("error.noAudio")
        case .noVideo: return L.t("error.noVideo")
        case .limit(let minutes): return L.f("error.limit", minutes)
        case .space: return L.t("error.space")
        case .render: return L.t("error.render")
        case .photos: return L.t("error.photos")
        }
    }
}

struct MediaInfo: Sendable {
    let duration: Double
    let wave: [Double]
}

enum MediaIO {
    static let recordingLimit: Double = 30 * 60
    static let audioLimit: Double = 60 * 60
    static let videoLimit: Double = 10 * 60
    static let audioTypes: [UTType] = [.audio, .mp3, .wav, .aiff, .mpeg4Audio]
    static let videoTypes: [UTType] = [.movie, .mpeg4Movie, .quickTimeMovie]

    static func space(at url: URL, required: Int64) throws {
        let values = try? url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        if let capacity = values?.volumeAvailableCapacityForImportantUsage, capacity < required {
            throw MediaFailure.space
        }
    }

    static func importAudio(_ url: URL, to destination: URL, limit: Double = audioLimit,
                            progress: @Sendable (Double) -> Void) throws -> MediaInfo {
        let access = url.startAccessingSecurityScopedResource()
        defer { if access { url.stopAccessingSecurityScopedResource() } }
        let file: AVAudioFile
        do { file = try AVAudioFile(forReading: url) }
        catch {
            if let type = UTType(filenameExtension: url.pathExtension),
               !type.conforms(to: .audio) { throw MediaFailure.unsupported }
            throw MediaFailure.invalid
        }
        let duration = Double(file.length) / file.processingFormat.sampleRate
        try checkDuration(duration, limit: limit)
        let channels = min(2, file.processingFormat.channelCount)
        try space(at: destination.deletingLastPathComponent(), required: Int64(duration * 44_100 * Double(channels) * 4) + 8_000_000)
        let format = try pcm(channels)
        var settings = format.settings
        settings[AVLinearPCMIsNonInterleaved] = false
        try autoreleasepool {
            let output = try AudioOperationFailure.check("AVAudioFile(forWriting:settings:commonFormat:interleaved:)",
                                                         "import destination=\(destination.lastPathComponent), settings=\(settings), PCM=\(format)") {
                try AVAudioFile(forWriting: destination, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
            }
            try append(file, to: output, progress: progress)
        }
        return try inspect(destination)
    }

    static func importVideo(_ url: URL, picture: URL, audio: URL, scratch: URL,
                            progress: @escaping @Sendable (Double) -> Void) async throws -> MediaInfo {
        let access = url.startAccessingSecurityScopedResource()
        defer { if access { url.stopAccessingSecurityScopedResource() } }
        let asset = AVURLAsset(url: url)
        let duration = try await asset.load(.duration)
        try checkDuration(duration.seconds, limit: videoLimit)
        guard try await asset.loadTracks(withMediaType: .video).first != nil else { throw MediaFailure.noVideo }
        guard try await asset.loadTracks(withMediaType: .audio).first != nil else { throw MediaFailure.noAudio }
        let sourceSize = (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        try space(at: picture.deletingLastPathComponent(), required: Int64(sourceSize) + Int64(duration.seconds * 400_000) + 8_000_000)
        try copy(url, to: picture) { progress($0 * 0.35) }
        try await export(asset, preset: AVAssetExportPresetAppleM4A, output: scratch, type: .m4a) {
            progress(0.35 + $0 * 0.3)
        }
        let normalized = try importAudio(scratch, to: audio, limit: videoLimit + 1) {
            progress(0.65 + $0 * 0.35)
        }
        return MediaInfo(duration: duration.seconds, wave: normalized.wave)
    }

    private static func copy(_ source: URL, to destination: URL, progress: (Double) -> Void) throws {
        let expected = (try? source.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 1
        guard FileManager.default.createFile(atPath: destination.path, contents: nil) else { throw MediaFailure.space }
        let input = try FileHandle(forReadingFrom: source)
        defer { try? input.close() }
        let output = try FileHandle(forWritingTo: destination)
        defer { try? output.close() }
        var copied = 0
        while let bytes = try input.read(upToCount: 1_048_576), !bytes.isEmpty {
            try Task.checkCancellation()
            try output.write(contentsOf: bytes)
            copied += bytes.count
            progress(min(1, Double(copied) / Double(max(1, expected))))
        }
    }

    static func join(_ inputs: [URL], to destination: URL, progress: @Sendable (Double) -> Void) throws -> MediaInfo {
        guard inputs.count >= 2 else { throw MediaFailure.invalid }
        let files = try inputs.map { try AVAudioFile(forReading: $0) }
        let duration = files.reduce(0.0) { $0 + Double($1.length) / $1.processingFormat.sampleRate }
        try checkDuration(duration, limit: audioLimit)
        let channels = files.map(\.processingFormat.channelCount).max() ?? 1
        try space(at: destination.deletingLastPathComponent(), required: Int64(duration * 44_100 * Double(channels) * 4) + 8_000_000)
        let output = try AVAudioFile(forWriting: destination, settings: pcm(channels).settings)
        for (index, file) in files.enumerated() {
            try append(file, to: output) { progress((Double(index) + $0) / Double(files.count)) }
        }
        return try inspect(destination)
    }

    private static func append(_ file: AVAudioFile, to output: AVAudioFile,
                               progress: @Sendable (Double) -> Void) throws {
        let sourceFormat = file.processingFormat
        let targetFormat = output.processingFormat
        let length = file.length
        let input = try AudioDSP.makeBuffer(sourceFormat, capacity: AudioDSP.block)
        if sourceFormat == targetFormat {
            while file.framePosition < length {
                try Task.checkCancellation()
                try AudioDSP.readPCM(file, into: input, until: length)
                try AudioDSP.writePCM(input, to: output)
                progress(Double(file.framePosition) / Double(length))
            }
            return
        }
        guard let converter = AVAudioConverter(from: sourceFormat, to: targetFormat) else {
            throw AudioOperationFailure("AVAudioConverter(from:to:)", "source=\(sourceFormat), destination=\(targetFormat)")
        }
        let converted = try AudioDSP.makeBuffer(targetFormat, capacity: AudioDSP.block)
        var stalls = 0
        while true {
            try Task.checkCancellation()
            let start = file.framePosition
            var readFailure: Error?
            var conversionFailure: NSError?
            converted.frameLength = 0
            let status = converter.convert(to: converted, error: &conversionFailure) { requested, inputStatus in
                let remaining = length - file.framePosition
                guard readFailure == nil, remaining > 0 else {
                    inputStatus.pointee = .endOfStream
                    return nil
                }
                guard requested > 0 else {
                    inputStatus.pointee = .noDataNow
                    return nil
                }
                do {
                    try AudioDSP.readPCM(file, into: input, until: length, maximumFrames: requested)
                    inputStatus.pointee = .haveData
                    return input
                } catch {
                    readFailure = error
                    inputStatus.pointee = .endOfStream
                    return nil
                }
            }
            if let readFailure { throw readFailure }
            if status == .error || conversionFailure != nil {
                throw AudioOperationFailure("AVAudioConverter.convert(to:error:withInputFrom:)",
                                            "source=\(sourceFormat), destination=\(targetFormat), frame=\(start)/\(length), status=\(status.rawValue)",
                                            underlying: conversionFailure)
            }
            if converted.frameLength > 0 { try AudioDSP.writePCM(converted, to: output) }
            progress(Double(file.framePosition) / Double(max(1, length)))
            if status == .endOfStream { break }
            stalls = converted.frameLength == 0 && start == file.framePosition ? stalls + 1 : 0
            guard stalls < 64 else {
                throw AudioOperationFailure("AVAudioConverter.convert(to:error:withInputFrom:)",
                                            "no progress after \(stalls) calls, source=\(sourceFormat), destination=\(targetFormat), frame=\(start)/\(length), status=\(status.rawValue)")
            }
        }
    }

    static func reverse(_ input: URL, to destination: URL) throws {
        let file = try AVAudioFile(forReading: input)
        let format = file.processingFormat
        try space(at: destination.deletingLastPathComponent(), required: file.length * Int64(format.channelCount) * 4 + 1_000_000)
        let output = try AVAudioFile(forWriting: destination, settings: format.settings)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AudioDSP.block) else { throw MediaFailure.invalid }
        var end = file.length
        while end > 0 {
            try Task.checkCancellation()
            try reverseBlock(file, into: buffer, end: &end)
            try output.write(from: buffer)
        }
    }

    static func reverseBlock(_ file: AVAudioFile, into buffer: AVAudioPCMBuffer, end: inout AVAudioFramePosition) throws {
        let count = min(Int64(buffer.frameCapacity), end)
        end -= count
        file.framePosition = end
        try file.read(into: buffer, frameCount: AVAudioFrameCount(count))
        guard buffer.frameLength == AVAudioFrameCount(count), let samples = buffer.floatChannelData else {
            throw MediaFailure.invalid
        }
        let length = Int(buffer.frameLength)
        for channel in 0..<Int(buffer.format.channelCount) {
            let data = UnsafeMutableBufferPointer(start: samples[channel], count: length)
            for index in 0..<(length / 2) { data.swapAt(index, length - index - 1) }
        }
    }

    static func inspect(_ url: URL, limit: Double? = nil) throws -> MediaInfo {
        let file = try AudioOperationFailure.check("AVAudioFile(forReading:)", "inspect file=\(url.lastPathComponent)") {
            try AVAudioFile(forReading: url)
        }
        let length = min(file.length, limit.map { Int64($0 * file.processingFormat.sampleRate) } ?? file.length)
        guard length > 0 else {
            throw MediaFailure.invalid
        }
        let buffer = try AudioDSP.makeBuffer(file.processingFormat, capacity: 384)
        let bins = min(43, Int(length))
        var values: [Double] = []
        for index in 0..<bins {
            try Task.checkCancellation()
            let position = length * Int64(index) / Int64(bins)
            let frames = AVAudioFrameCount(min(length - position, Int64(buffer.frameCapacity)))
            file.framePosition = position
            try AudioOperationFailure.check("AVAudioFile.read(into:frameCount:)",
                                            "inspect file=\(url.lastPathComponent), frame=\(position)/\(length), requested=\(frames), PCM=\(buffer.format)") {
                try file.read(into: buffer, frameCount: frames)
            }
            if let samples = buffer.floatChannelData, buffer.frameLength > 0 {
                let length = Int(buffer.frameLength)
                let peak = (0..<length).map { abs(Double(samples[0][$0])) }.max() ?? 0
                values.append(min(1, max(0.08, peak * 1.6)))
            }
        }
        return MediaInfo(duration: Double(length) / file.processingFormat.sampleRate, wave: values)
    }

    static func checkDuration(_ duration: Double, limit: Double) throws {
        guard duration.isFinite, duration > 0 else { throw MediaFailure.invalid }
        guard duration <= limit else { throw MediaFailure.limit(Int(limit / 60)) }
    }

    static func pcm(_ channels: AVAudioChannelCount) throws -> AVAudioFormat {
        guard let format = AVAudioFormat(standardFormatWithSampleRate: AudioDSP.sampleRate, channels: channels) else {
            throw MediaFailure.unsupported
        }
        return format
    }

    static func exportVideo(source: URL, audio: URL, card: URL?, output: URL,
                            progress: @escaping @Sendable (Double) -> Void) async throws -> Double {
        let picture = AVURLAsset(url: source), changed = AVURLAsset(url: audio)
        let duration = try await picture.load(.duration)
        guard let original = try await picture.loadTracks(withMediaType: .video).first,
              let replacement = try await changed.loadTracks(withMediaType: .audio).first else {
            throw MediaFailure.invalid
        }
        let mix = AVMutableComposition()
        guard let video = mix.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid),
              let sound = mix.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid) else {
            throw MediaFailure.render
        }
        let originalRange = try await original.load(.timeRange)
        try video.insertTimeRange(originalRange, of: original, at: originalRange.start)
        let transform = try await original.load(.preferredTransform)
        let soundRange = try await replacement.load(.timeRange)
        let fit = CMTimeMinimum(duration, soundRange.duration)
        try sound.insertTimeRange(CMTimeRange(start: soundRange.start, duration: fit), of: replacement, at: .zero)
        if fit < duration { sound.insertEmptyTimeRange(CMTimeRange(start: fit, end: duration)) }

        let naturalSize = try await original.load(.naturalSize)
        let bounds = CGRect(origin: .zero, size: naturalSize).applying(transform).standardized
        guard bounds.width.isFinite, bounds.height.isFinite, bounds.width > 0, bounds.height > 0 else {
            throw MediaFailure.invalid
        }
        let scale = min(1, 1920 / max(bounds.width, bounds.height), 1080 / min(bounds.width, bounds.height))
        func even(_ value: CGFloat) -> CGFloat { max(2, (value * scale / 2).rounded(.down) * 2) }
        let size = CGSize(width: even(bounds.width), height: even(bounds.height))
        let videoComposition = AVMutableVideoComposition()
        videoComposition.renderSize = size
        let minFrame = try await original.load(.minFrameDuration)
        videoComposition.frameDuration = minFrame.isValid && minFrame.seconds > 0
            ? minFrame : CMTime(value: 1, timescale: 30)

        let layer = AVMutableVideoCompositionLayerInstruction(assetTrack: video)
        let mapping = transform.concatenating(CGAffineTransform(translationX: -bounds.minX, y: -bounds.minY))
            .concatenating(CGAffineTransform(scaleX: size.width / bounds.width, y: size.height / bounds.height))
        layer.setTransform(mapping, at: .zero)
        let originalInstruction = AVMutableVideoCompositionInstruction()
        originalInstruction.timeRange = CMTimeRange(start: .zero, duration: duration)
        originalInstruction.layerInstructions = [layer]
        var instructions = [originalInstruction]
        var total = duration
        if let card {
            let cardAsset = AVURLAsset(url: card)
            if let cardSource = try await cardAsset.loadTracks(withMediaType: .video).first,
               let cardTrack = mix.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid) {
                let range = try await cardSource.load(.timeRange)
                try cardTrack.insertTimeRange(range, of: cardSource, at: duration)
                let cardSize = try await cardSource.load(.naturalSize)
                let ratio = min(size.width / cardSize.width, size.height / cardSize.height)
                let cardTransform = CGAffineTransform(scaleX: ratio, y: ratio).concatenating(CGAffineTransform(
                    translationX: (size.width - cardSize.width * ratio) / 2, y: (size.height - cardSize.height * ratio) / 2
                ))
                let cardLayer = AVMutableVideoCompositionLayerInstruction(assetTrack: cardTrack)
                cardLayer.setTransform(cardTransform, at: duration)
                let instruction = AVMutableVideoCompositionInstruction()
                instruction.backgroundColor = CGColor(red: 0.88, green: 0.97, blue: 0.92, alpha: 1)
                instruction.timeRange = CMTimeRange(start: duration, duration: range.duration)
                instruction.layerInstructions = [cardLayer]
                instructions.append(instruction)
                total = duration + range.duration
            } else { throw MediaFailure.render }
        }
        videoComposition.instructions = instructions
        try await export(mix, preset: AVAssetExportPreset1920x1080,
                         output: output, type: .mp4, videoComposition: videoComposition, progress: progress)
        return total.seconds
    }

    static func muxShareVideo(_ picture: URL, audio: URL, into output: URL, duration: Double) async throws {
        let mix = AVMutableComposition()
        for (url, type) in [(picture, AVMediaType.video), (audio, .audio)] {
            let asset = AVURLAsset(url: url)
            guard let source = try await asset.loadTracks(withMediaType: type).first,
                  let target = mix.addMutableTrack(withMediaType: type, preferredTrackID: kCMPersistentTrackID_Invalid)
            else { throw MediaFailure.render }
            let range = try await source.load(.timeRange)
            let time = CMTimeMinimum(range.duration, CMTime(seconds: duration, preferredTimescale: 60_000))
            try target.insertTimeRange(CMTimeRange(start: range.start, duration: time), of: source, at: .zero)
        }
        try await export(mix, preset: AVAssetExportPresetPassthrough, output: output, type: .mp4, progress: { _ in })
    }

    static func extractShareAudio(_ asset: AVAsset, into output: URL, duration: Double) async throws {
        let mix = AVMutableComposition()
        guard let source = try await asset.loadTracks(withMediaType: .audio).first,
              let target = mix.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid)
        else { throw MediaFailure.noAudio }
        let range = try await source.load(.timeRange)
        let length = CMTimeMinimum(range.duration, CMTime(seconds: duration, preferredTimescale: 60_000))
        try target.insertTimeRange(CMTimeRange(start: range.start, duration: length), of: source, at: .zero)
        try await export(mix, preset: AVAssetExportPresetAppleM4A, output: output, type: .m4a, progress: { _ in })
    }

    private static func export(_ asset: AVAsset, preset: String, output: URL, type: AVFileType,
                               videoComposition: AVVideoComposition? = nil,
                               progress: @escaping @Sendable (Double) -> Void) async throws {
        guard let session = AVAssetExportSession(asset: asset, presetName: preset),
              session.supportedFileTypes.contains(type) else { throw MediaFailure.unsupported }
        session.outputURL = output
        session.outputFileType = type
        session.shouldOptimizeForNetworkUse = true
        session.videoComposition = videoComposition
        try Task.checkCancellation()
        let monitor = Task {
            while !Task.isCancelled {
                progress(Double(session.progress))
                try? await Task.sleep(for: .milliseconds(150))
            }
        }
        defer { monitor.cancel() }
        try await withTaskCancellationHandler {
            try Task.checkCancellation()
            await session.export()
        } onCancel: {
            session.cancelExport()
        }
        try Task.checkCancellation()
        guard session.status == .completed else { throw session.error ?? MediaFailure.render }
        progress(1)
    }

    static func validate(_ output: URL, expected: Double, video: Bool) async throws -> Double {
        let asset = AVURLAsset(url: output)
        let duration = try await asset.load(.duration).seconds
        let data = try await asset.load(.isPlayable)
        guard data, duration.isFinite, duration > 0, abs(duration - expected) < 0.20,
              try await asset.loadTracks(withMediaType: .audio).first != nil else { throw MediaFailure.render }
        if video {
            guard let track = try await asset.loadTracks(withMediaType: .video).first,
                  let format = try await track.load(.formatDescriptions).first,
                  CMFormatDescriptionGetMediaSubType(format) == kCMVideoCodecType_H264 else {
                throw MediaFailure.render
            }
        } else {
            let file = try AVAudioFile(forReading: output)
            guard let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 128) else {
                throw MediaFailure.render
            }
            try file.read(into: buffer)
            guard buffer.frameLength > 0 else { throw MediaFailure.render }
        }
        return duration
    }
}
