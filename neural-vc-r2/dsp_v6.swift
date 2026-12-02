import AVFoundation
import Accelerate
import Foundation
let sr = 22050.0

func median(_ v: [Float]) -> Float {
    guard !v.isEmpty else { return 0 }
    let s = v.sorted()
    return s[s.count / 2]
}

// 自相关测音高（只取有声帧），返回中位数 Hz
func pitchHz(_ x: [Float]) -> Float {
    let n = 1024, hop = 256
    let minLag = Int(sr / 500), maxLag = Int(sr / 60)
    let peak = x.map(abs).max() ?? 1
    var found: [Float] = []
    var i = 0
    while i + n + maxLag < x.count {
        let frame = Array(x[i..<(i + n + maxLag)])
        var energy: Float = 0
        for k in 0..<n { energy += frame[k] * frame[k] }
        if sqrt(energy / Float(n)) > peak * 0.05 {
            var best: Float = 0, bestLag = 0
            for lag in minLag...maxLag {
                var c: Float = 0, e2: Float = 0
                for k in 0..<n { c += frame[k] * frame[k + lag]; e2 += frame[k + lag] * frame[k + lag] }
                let r = c / (sqrt(energy * e2) + 1e-9)
                if r > best { best = r; bestLag = lag }
            }
            if best > 0.6, bestLag > 0 { found.append(Float(sr) / Float(bestLag)) }
        }
        i += hop
    }
    return median(found)
}

let centers: [Float] = [80, 160, 315, 630, 1250, 2500, 5000, 8000]

// 长时平均频谱：每段能量占总能量的 dB（和音量无关，只看音色）
func timbre(_ x: [Float]) -> [Float] {
    let n = 2048
    let log2n = vDSP_Length(11)
    guard let setup = vDSP_create_fftsetup(log2n, FFTRadix(kFFTRadix2)) else { return [] }
    defer { vDSP_destroy_fftsetup(setup) }
    var win = [Float](repeating: 0, count: n)
    vDSP_hann_window(&win, vDSP_Length(n), Int32(vDSP_HANN_NORM))
    var acc = [Float](repeating: 0, count: n / 2)
    let peak = x.map(abs).max() ?? 1
    var i = 0
    while i + n <= x.count {
        let raw = Array(x[i..<(i + n)])
        let rms = sqrt(raw.reduce(0) { $0 + $1 * $1 } / Float(n))
        if rms > peak * 0.03 {
            let seg = zip(raw, win).map { $0 * $1 }
            var real = [Float](repeating: 0, count: n / 2)
            var imag = [Float](repeating: 0, count: n / 2)
            var mag = [Float](repeating: 0, count: n / 2)
            real.withUnsafeMutableBufferPointer { rp in
                imag.withUnsafeMutableBufferPointer { ip in
                    var split = DSPSplitComplex(realp: rp.baseAddress!, imagp: ip.baseAddress!)
                    seg.withUnsafeBufferPointer { sp in
                        sp.baseAddress!.withMemoryRebound(to: DSPComplex.self, capacity: n / 2) {
                            vDSP_ctoz($0, 2, &split, 1, vDSP_Length(n / 2))
                        }
                    }
                    vDSP_fft_zrip(setup, &split, 1, log2n, FFTDirection(FFT_FORWARD))
                    vDSP_zvmags(&split, 1, &mag, 1, vDSP_Length(n / 2))
                }
            }
            acc = zip(acc, mag).map { $0 + $1 }
        }
        i += n / 2
    }
    let total = acc.reduce(0, +) + 1e-12
    return centers.map { c in
        let lo = max(1, Int(c / 1.414 / Float(sr) * Float(n)))
        let hi = min(n / 2 - 1, Int(c * 1.414 / Float(sr) * Float(n)))
        var e: Float = 1e-12
        if hi >= lo { for k in lo...hi { e += acc[k] } }
        return 10 * log10(e / total)
    }
}

// 12-02 第四轮（用户「感觉不太像啊生出来的」，定位改「模仿声音风格」）：共振峰和音高分开调 + 语速对齐
let fftN = 1024, fftHop = 256, lifter = 28
let dftF = try! vDSP.DiscreteFourierTransform(count: fftN, direction: .forward, transformType: .complexComplex, ofType: Float.self)
let dftI = try! vDSP.DiscreteFourierTransform(count: fftN, direction: .inverse, transformType: .complexComplex, ofType: Float.self)
let hann: [Float] = (0..<fftN).map { (k: Int) -> Float in
    let phase: Float = 2 * Float.pi * Float(k) / Float(fftN)
    return 0.5 - 0.5 * cos(phase)
}
let zerosN = [Float](repeating: 0, count: fftN)

// 12-02：macOS 26 SDK 的 vDSP.DiscreteFourierTransform 只有传输出数组的写法
func dft(_ t: vDSP.DiscreteFourierTransform<Float>, _ r: [Float], _ i: [Float]) -> (real: [Float], imaginary: [Float]) {
    var outR = [Float](repeating: 0, count: fftN)
    var outI = [Float](repeating: 0, count: fftN)
    t.transform(inputReal: r, inputImaginary: i, outputReal: &outR, outputImaginary: &outI)
    return (real: outR, imaginary: outI)
}

func logMag(_ re: [Float], _ im: [Float]) -> [Float] {
    var out = [Float](repeating: 0, count: fftN)
    for k in 0..<fftN {
        let p: Float = re[k] * re[k] + im[k] * im[k]
        out[k] = log(sqrt(p) + 1e-6)
    }
    return out
}

// 对数幅度 → 倒谱只留前 lifter 项 → 平滑包络（共振峰形状，去掉谐波细节）
func envelope(_ lm: [Float]) -> [Float] {
    let c = dft(dftI, lm, zerosN)
    var re = c.real.map { $0 / Float(fftN) }
    for k in lifter..<(fftN - lifter + 1) { re[k] = 0 }
    return dft(dftF, re, zerosN).real
}

func interp(_ v: [Float], _ p: Float, limit: Int) -> Float {
    let q = max(0, min(Float(limit), p))
    let i = Int(q)
    if i >= limit { return v[limit] }
    let f = q - Float(i)
    return v[i] * (1 - f) + v[i + 1] * f
}

func avgEnvelope(_ x: [Float]) -> [Float] {
    let peak = x.map(abs).max() ?? 1
    var acc = [Float](repeating: 0, count: fftN / 2 + 1)
    var cnt: Float = 0
    var i = 0
    while i + fftN <= x.count {
        let seg = (0..<fftN).map { x[i + $0] * hann[$0] }
        let rms = sqrt(seg.reduce(0) { $0 + $1 * $1 } / Float(fftN))
        if rms > peak * 0.05 {
            let s = dft(dftF, seg, zerosN)
            let e = envelope(logMag(s.real, s.imaginary))
            for k in 0...(fftN / 2) { acc[k] += e[k] }
            cnt += 1
        }
        i += fftHop
    }
    return acc.map { $0 / max(1, cnt) }
}

// 目标包络 ≈ 自己包络沿频率拉伸 α 倍：在 200–4000 Hz 找去均值后差最小的 α
func formantRatio(_ me: [Float], _ them: [Float]) -> Float {
    let lo = Int(200 / Float(sr) * Float(fftN)), hi = Int(4000 / Float(sr) * Float(fftN))
    var best: Float = 1, bestErr = Float.greatestFiniteMagnitude
    var a: Float = 0.7
    while a <= 1.5 {
        var d: [Float] = []
        for k in lo...hi { d.append(them[k] - interp(me, Float(k) / a, limit: fftN / 2)) }
        let m = d.reduce(0, +) / Float(d.count)
        let err = d.reduce(0) { $0 + ($1 - m) * ($1 - m) }
        if err < bestErr { bestErr = err; best = a }
        a += 0.01
    }
    return best
}

// 每帧把包络按 β 搬家、谐波不动 = 共振峰变、音高不变；单点增益限 ±17 dB 防噪声被放大
func formantWarp(_ x: [Float], beta: Float) -> [Float] {
    if abs(beta - 1) < 0.01 { return x }
    var out = [Float](repeating: 0, count: x.count + fftN)
    var norm = out
    var i = 0
    while i + fftN <= x.count {
        let seg = (0..<fftN).map { x[i + $0] * hann[$0] }
        let s = dft(dftF, seg, zerosN)
        let e = envelope(logMag(s.real, s.imaginary))
        var re = s.real, im = s.imaginary
        for k in 0...(fftN / 2) {
            let g = exp(max(-2, min(2, interp(e, Float(k) / beta, limit: fftN / 2) - e[k])))
            re[k] *= g; im[k] *= g
            if k > 0 && k < fftN / 2 { re[fftN - k] *= g; im[fftN - k] *= g }
        }
        let y = dft(dftI, re, im).real
        for k in 0..<fftN {
            out[i + k] += y[k] / Float(fftN) * hann[k]
            norm[i + k] += hann[k] * hann[k]
        }
        i += fftHop
    }
    return (0..<x.count).map { norm[$0] > 1e-3 ? out[$0] / norm[$0] : 0 }
}

// 语速：10 ms 能量包络里每秒有几个音节峰（只算有声时间）
func syllableRate(_ x: [Float]) -> Float {
    let w = Int(sr * 0.01)
    var db: [Float] = []
    var i = 0
    while i + w <= x.count {
        let r = sqrt(x[i..<(i + w)].reduce(0) { $0 + $1 * $1 } / Float(w))
        db.append(20 * log10(r + 1e-7))
        i += w
    }
    guard let top = db.max(), db.count > 20 else { return 0 }
    let sm: [Float] = (0..<db.count).map { j in
        let a = max(0, j - 2), b = min(db.count - 1, j + 2)
        return db[a...b].reduce(0, +) / Float(b - a + 1)
    }
    let voiced = sm.filter { $0 > top - 35 }.count
    var peaks = 0, last = -100
    for j in 7..<(sm.count - 7) where sm[j] > top - 25 && j - last >= 12 && sm[j] == sm[(j - 7)...(j + 7)].max()! {
        peaks += 1
        last = j
    }
    return voiced > 0 ? Float(peaks) / (Float(voiced) * 0.01) : 0
}

func render(_ x: [Float], cents: Float, gains: [Float], rate: Float = 1, lowpass: Float = 0) throws -> [Float] {
    let engine = AVAudioEngine()
    let fmt = AVAudioFormat(standardFormatWithSampleRate: sr, channels: 1)!
    let player = AVAudioPlayerNode()
    let tp = AVAudioUnitTimePitch()
    tp.pitch = cents
    tp.rate = rate
    tp.overlap = 32  // 12-02 用户「声音感觉有点不够干净」：默认 8 大幅移调有金属颤音，调到最高 32 更顺
    let eq = AVAudioUnitEQ(numberOfBands: centers.count + 2)
    for (i, b) in eq.bands.enumerated() {
        if i >= centers.count {  // v5：目标声音频带窄（发闷/像电话）时，两级低通把高频真切掉，而不是 EQ 只压 12 dB
            b.filterType = .lowPass
            b.frequency = lowpass > 0 ? lowpass : 10000
            b.bypass = lowpass <= 0
            continue
        }
        b.filterType = .parametric
        b.frequency = centers[i]
        b.bandwidth = 1.0
        b.gain = gains[i]
        b.bypass = false
    }
    [player, tp, eq].forEach { engine.attach($0) }
    engine.connect(player, to: tp, format: fmt)
    engine.connect(tp, to: eq, format: fmt)
    engine.connect(eq, to: engine.mainMixerNode, format: fmt)
    try engine.enableManualRenderingMode(.offline, format: fmt, maximumFrameCount: 4096)
    try engine.start()
    let input = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(x.count))!
    input.frameLength = AVAudioFrameCount(x.count)
    x.withUnsafeBufferPointer { input.floatChannelData![0].update(from: $0.baseAddress!, count: x.count) }
    player.scheduleBuffer(input, completionHandler: nil)
    player.play()
    let output = AVAudioPCMBuffer(pcmFormat: engine.manualRenderingFormat, frameCapacity: 4096)!
    var out: [Float] = []
    let total = Int(Float(x.count) / rate) + Int(sr / 2)
    while out.count < total {
        let st = try engine.renderOffline(AVAudioFrameCount(min(4096, total - out.count)), to: output)
        if st == .success {
            out += Array(UnsafeBufferPointer(start: output.floatChannelData![0], count: Int(output.frameLength)))
        } else if st == .error { break }
    }
    engine.stop()
    return out
}

func distance(_ a: [Float], _ b: [Float]) -> Float {
    var squared: Float = 0
    for (left, right) in zip(a, b) {
        let delta = left - right
        squared += delta * delta
    }
    return sqrt(squared / Float(max(1, a.count)))
}

func readFixture(_ name: String) throws -> [Float] {
    let file = try AVAudioFile(forReading: URL(fileURLWithPath: name), commonFormat: .pcmFormatFloat32, interleaved: false)
    guard file.processingFormat.sampleRate == sr, file.processingFormat.channelCount == 1,
          let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)) else {
        throw CocoaError(.fileReadCorruptFile)
    }
    try file.read(into: buffer)
    guard let channel = buffer.floatChannelData?[0], buffer.frameLength > 0 else {
        throw CocoaError(.fileReadCorruptFile)
    }
    return Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
}

func writeFloatFixture(_ audio: [Float], to path: String) throws {
    let format = AVAudioFormat(standardFormatWithSampleRate: sr, channels: 1)!
    let file = try AVAudioFile(forWriting: URL(fileURLWithPath: path), settings: format.settings)
    let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(audio.count))!
    buffer.frameLength = AVAudioFrameCount(audio.count)
    audio.withUnsafeBufferPointer {
        buffer.floatChannelData![0].update(from: $0.baseAddress!, count: audio.count)
    }
    try file.write(from: buffer)
}

let me = try readFixture(CommandLine.arguments[1])
let them = try readFixture(CommandLine.arguments[2])
let started = ProcessInfo.processInfo.systemUptime
let f0s = pitchHz(me)
let envS = avgEnvelope(me)
let rateS = syllableRate(me)
let (converted, lowpass) = try convertV6()
let seconds = ProcessInfo.processInfo.systemUptime - started
try writeFloatFixture(converted, to: CommandLine.arguments[3])
print("\(seconds) \(lowpass)")

func convertV6() throws -> ([Float], Float) {
    let f0t = pitchHz(them), tt = timbre(them)
    let cents: Float = (f0s > 0 && f0t > 0) ? max(-1200, min(1200, 1200 * log2(f0t / f0s))) : 0
    let rateT = syllableRate(them)
    let speed: Float = (rateS > 0 && rateT > 0) ? max(0.75, min(1.35, rateT / rateS)) : 1
    let alpha = formantRatio(envS, avgEnvelope(them))
    let moved = pow(2, cents / 1200)  // TimePitch 移调时共振峰也跟着移了这么多倍
    let beta = max(0.75, min(1.35, alpha / moved))
    let base = formantWarp(try render(me, cents: cents, gains: [Float](repeating: 0, count: centers.count), rate: speed), beta: beta)
    let tsh = timbre(base)
    // 12-02 第三轮：增益上限 +6（+12 会把杂音齿音一起放大），相邻段差 ≤6 dB 防刺耳，再按实测残差多调 2 轮防调过头
    func tidy(_ g: [Float]) -> [Float] {
        var v = g.map { max(-12, min(6, $0)) }
        for i in 1..<v.count { v[i] = max(v[i - 1] - 6, min(v[i - 1] + 6, v[i])) }
        for i in stride(from: v.count - 2, through: 0, by: -1) { v[i] = max(v[i + 1] - 6, min(v[i + 1] + 6, v[i])) }
        return v
    }
    var gains = tidy(zip(tt, tsh).map { $0 - $1 })
    // v5：v4 报告里 Grandpa/Grandma/Shelley 高两段都顶到 -12 下限＝目标频带窄，补低通
    // v6：v5 按规则挑 4000/6500，Samantha→Grandpa 挑错；改成 不切/6500/4000/3000 都试，留音色最近的
    var lp: Float = 0
    var out = try render(base, cents: 0, gains: gains, lowpass: 0)
    for cut in [Float(6500), 4000, 3000] {
        let trial = try render(base, cents: 0, gains: gains, lowpass: cut)
        if distance(timbre(trial), tt) < distance(timbre(out), tt) { lp = cut; out = trial }
    }
    for _ in 0..<2 {
        let now = timbre(out)
        let next = tidy(zip(gains, zip(tt, now).map { $0 - $1 }).map { $0 + 0.6 * $1 })
        let trial = try render(base, cents: 0, gains: next, lowpass: lp)
        if distance(timbre(trial), tt) < distance(now, tt) { gains = next; out = trial } else { break }
    }
    return (out, lp)
}
