// 变声器实测：用 App 自己的 Shared/Effects.swift + VoiceChanger/AudioDSP.swift，对 in/ 下每段语音跑全部音效（倒放另走 MediaIO，不在这里）。
// 输出：report.csv（每条 时长/峰值/爆音比例/响度/耗时）、每段语音一张声谱总览 spec_<样本>.png、试听用 m4a。
import Foundation
import AVFoundation
import Accelerate
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

enum L { static func t(_ k: String) -> String { k } }
enum MediaFailure: Error { case invalid, render }

let inDir = CommandLine.arguments[1], outDir = CommandLine.arguments[2]
try? FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)

func readMono(_ url: URL) throws -> (samples: [Float], rate: Double) {
    let f = try AVAudioFile(forReading: url)
    let fmt = f.processingFormat
    let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(f.length))!
    try f.read(into: buf)
    let n = Int(buf.frameLength), ch = Int(fmt.channelCount)
    var out = [Float](repeating: 0, count: n)
    for c in 0..<ch { let p = buf.floatChannelData![c]; for i in 0..<n { out[i] += p[i] / Float(ch) } }
    return (out, fmt.sampleRate)
}

func writeWav(_ s: [Float], rate: Double, to url: URL) throws {
    let fmt = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1)!
    let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(s.count))!
    buf.frameLength = AVAudioFrameCount(s.count)
    for i in 0..<s.count { buf.floatChannelData![0][i] = s[i] }
    let f = try AVAudioFile(forWriting: url, settings: fmt.settings)
    try f.write(from: buf)
}

func db(_ x: Float) -> Float { 20 * log10(max(x, 1e-9)) }

// 声谱条：宽 W、高 H（0–8kHz 线性），返回灰度强度 0..1
let W = 520, H = 56
func spectro(_ s: [Float], rate: Double) -> [[Float]] {
    let n = 1024, log2n = vDSP_Length(10)
    let setup = vDSP_create_fftsetup(log2n, FFTRadix(kFFTRadix2))!
    defer { vDSP_destroy_fftsetup(setup) }
    var win = [Float](repeating: 0, count: n); vDSP_hann_window(&win, vDSP_Length(n), Int32(vDSP_HANN_NORM))
    let maxBin = Int(8000.0 / rate * Double(n))
    var cols: [[Float]] = []
    let hop = max(1, (s.count - n) / W)
    var pos = 0
    while cols.count < W && pos + n <= s.count {
        var frame = Array(s[pos..<pos + n]); vDSP_vmul(frame, 1, win, 1, &frame, 1, vDSP_Length(n))
        var re = [Float](repeating: 0, count: n / 2), im = [Float](repeating: 0, count: n / 2)
        var mags = [Float](repeating: 0, count: n / 2)
        re.withUnsafeMutableBufferPointer { rp in im.withUnsafeMutableBufferPointer { ip in
            var sc = DSPSplitComplex(realp: rp.baseAddress!, imagp: ip.baseAddress!)
            frame.withUnsafeBufferPointer { fp in fp.baseAddress!.withMemoryRebound(to: DSPComplex.self, capacity: n / 2) { vDSP_ctoz($0, 2, &sc, 1, vDSP_Length(n / 2)) } }
            vDSP_fft_zrip(setup, &sc, 1, log2n, FFTDirection(FFT_FORWARD))
            vDSP_zvabs(&sc, 1, &mags, 1, vDSP_Length(n / 2))
        } }
        var col = [Float](repeating: 0, count: H)
        for y in 0..<H {
            let b0 = y * maxBin / H, b1 = max(b0 + 1, (y + 1) * maxBin / H)
            let m = mags[b0..<min(b1, mags.count)].max() ?? 0
            col[y] = min(1, max(0, (db(m) + 10) / 70))
        }
        cols.append(col); pos += hop
    }
    return cols
}

func savePNG(_ rows: [(String, [[Float]])], to path: String) {
    let labelW = 0, rowH = H + 4
    let w = W + labelW, h = rowH * rows.count
    let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                        space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1)); ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
    for (r, (_, cols)) in rows.enumerated() {
        let top = h - (r + 1) * rowH
        for (x, col) in cols.enumerated() {
            for (y, v) in col.enumerated() {
                // 冷→热配色
                ctx.setFillColor(CGColor(red: CGFloat(min(1, v * 1.6)), green: CGFloat(max(0, v * 1.4 - 0.4)), blue: CGFloat(max(0, 0.5 - v) + v * v * 0.6), alpha: 1))
                ctx.fill(CGRect(x: labelW + x, y: top + y, width: 1, height: 1))
            }
        }
    }
    let img = ctx.makeImage()!
    let dst = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL, UTType.png.identifier as CFString, 1, nil)!
    CGImageDestinationAddImage(dst, img, nil); CGImageDestinationFinalize(dst)
}

// 由基础语音派生两段难样本：贴近满幅（测爆音）、加底噪（测噪声被放大）
var inputs = (try FileManager.default.contentsOfDirectory(atPath: inDir)).filter { $0.hasSuffix(".wav") }.sorted()
if let first = inputs.first {
    let (s, r) = try readMono(URL(fileURLWithPath: inDir + "/" + first))
    let peak = s.map { abs($0) }.max() ?? 1
    try writeWav(s.map { $0 / peak * 0.99 }, rate: r, to: URL(fileURLWithPath: inDir + "/z_loud.wav"))
    var g = SystemRandomNumberGenerator()
    try writeWav(s.map { $0 + Float.random(in: -0.03...0.03, using: &g) }, rate: r, to: URL(fileURLWithPath: inDir + "/z_noisy.wav"))
    inputs += ["z_loud.wav", "z_noisy.wav"]
}

var csv = "sample,effect,expected_s,actual_s,peak_db,clip_pct,rms_db,in_rms_db,ms\n"
for f in inputs {
    let name = (f as NSString).deletingPathExtension
    let inURL = URL(fileURLWithPath: inDir + "/" + f)
    let (src, rate) = try readMono(inURL)
    let inRms = db(sqrt(src.reduce(0) { $0 + $1 * $1 } / Float(max(1, src.count))))
    var rows: [(String, [[Float]])] = [("原声", spectro(src, rate: rate))]
    for e in Effect.allCases where e != .reverse {
        let out = URL(fileURLWithPath: outDir + "/\(name)_\(e.rawValue).m4a")
        try? FileManager.default.removeItem(at: out)
        let t0 = Date()
        do {
            let expected = try AudioDSP.render(inURL, into: out, sound: e.preset)
            let ms = Int(Date().timeIntervalSince(t0) * 1000)
            let (o, r2) = try readMono(out)
            let peak = o.map { abs($0) }.max() ?? 0
            let clip = Float(o.filter { abs($0) >= 0.99 }.count) / Float(max(1, o.count)) * 100
            let rms = db(sqrt(o.reduce(0) { $0 + $1 * $1 } / Float(max(1, o.count))))
            let nan = o.contains { $0.isNaN }
            csv += "\(name),\(e.rawValue),\(String(format: "%.2f", expected)),\(String(format: "%.2f", Double(o.count) / r2)),\(String(format: "%.1f", db(peak))),\(String(format: "%.3f", clip)),\(String(format: "%.1f", rms)),\(String(format: "%.1f", inRms)),\(ms)\(nan ? ",NaN" : "")\n"
            rows.append((e.rawValue, spectro(o, rate: r2)))
        } catch {
            csv += "\(name),\(e.rawValue),ERROR \(error)\n"
            rows.append((e.rawValue, []))
        }
    }
    savePNG(rows, to: outDir + "/spec_\(name).png")
    print("完成", name)
}
try csv.write(toFile: outDir + "/report.csv", atomically: true, encoding: .utf8)
print("VC_DONE")
