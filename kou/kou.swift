// 抠图样张：对 in/ 下每张图用苹果 Vision 两种方式抠人像，出 红底/白底/背景虚化 三种合成图到 out/。
// A = VNGenerateForegroundInstanceMaskRequest（相册「长按抠主体」同款），B = VNGeneratePersonSegmentationRequest .accurate（人像分割）
import Foundation
import Vision
import CoreImage

let ctx = CIContext()
let cs = CGColorSpace(name: CGColorSpace.sRGB)!
let inDir = CommandLine.arguments[1], outDir = CommandLine.arguments[2]
try? FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)

// 11-30：PNG 原尺寸结果包 36MB，本机下载反复断 → 缩到长边 800 存 JPG（约 4MB）
func save(_ img: CIImage, _ name: String) {
    let s = min(1.0, 800.0 / max(img.extent.width, img.extent.height))
    let small = img.transformed(by: CGAffineTransform(scaleX: s, y: s))
    do { try ctx.writeJPEGRepresentation(of: small, to: URL(fileURLWithPath: outDir + "/" + name + ".png"), colorSpace: cs, options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.85]) }
    catch { print("保存失败", name, error) }
}

func emit(_ src: CIImage, _ maskIn: CIImage, _ name: String) {
    let ext = src.extent
    let mask = maskIn.transformed(by: CGAffineTransform(scaleX: ext.width / maskIn.extent.width, y: ext.height / maskIn.extent.height))
    let red = CIImage(color: CIColor(red: 0.85, green: 0.1, blue: 0.1)).cropped(to: ext)
    let white = CIImage(color: CIColor(red: 1, green: 1, blue: 1)).cropped(to: ext)
    let blurred = src.clampedToExtent().applyingGaussianBlur(sigma: 16).cropped(to: ext)
    // 11-30：直接模糊原图，人像像素会渗进背景，头发外圈出亮光晕 → 遮罩加权模糊：先把人像挖掉（遮罩略放大 6px）只模糊背景，再除以模糊后的权重
    let grown = mask.applyingFilter("CIMorphologyMaximum", parameters: ["inputRadius": 6]).cropped(to: ext)
    let inv = grown.applyingFilter("CIColorInvert").cropped(to: ext)
    let black = CIImage(color: CIColor(red: 0, green: 0, blue: 0)).cropped(to: ext)
    let bgOnly = black.applyingFilter("CIBlendWithMask", parameters: [kCIInputBackgroundImageKey: src, kCIInputMaskImageKey: grown]).cropped(to: ext)
    let num = bgOnly.clampedToExtent().applyingGaussianBlur(sigma: 16).cropped(to: ext)
    let den = inv.clampedToExtent().applyingGaussianBlur(sigma: 16).cropped(to: ext)
    let cleanBlur = den.applyingFilter("CIDivideBlendMode", parameters: [kCIInputBackgroundImageKey: num]).cropped(to: ext)
    for (bg, tag) in [(red, "red"), (white, "white"), (blurred, "blur"), (cleanBlur, "blur2")] {
        let o = src.applyingFilter("CIBlendWithMask", parameters: [kCIInputBackgroundImageKey: bg, kCIInputMaskImageKey: mask])
        save(o.cropped(to: ext), name + "_" + tag)
    }
    // 11-30 用户放大卷发：「这不是很干净的感觉啊」——外圈发白＝遮罩虚边里混着原背景色。
    // C 版：①收紧边缘 a'=clamp((a-0.3)/0.55)；②去背景色 F=(I-(1-a')·Bg)/a'，Bg 取挖掉人像后就近的背景色（遮罩加权小半径模糊）
    let num8 = bgOnly.clampedToExtent().applyingGaussianBlur(sigma: 6).cropped(to: ext)
    let den8 = inv.clampedToExtent().applyingGaussianBlur(sigma: 6).cropped(to: ext)
    let localBg = den8.applyingFilter("CIDivideBlendMode", parameters: [kCIInputBackgroundImageKey: num8]).cropped(to: ext)
    let k = CIColorKernel(source: """
    kernel vec4 decon(__sample i, __sample bg, __sample m, __sample nb) {
        float a = clamp((m.r - 0.3) / 0.55, 0.0, 1.0);
        vec3 f = i.rgb;
        if (a > 0.05 && a < 0.98) { f = clamp((i.rgb - (1.0 - a) * bg.rgb) / a, 0.0, 1.0); }
        return vec4(mix(nb.rgb, f, a), 1.0);
    }
    """)!
    for (bg, tag) in [(red, "Cred"), (white, "Cwhite"), (cleanBlur, "Cblur")] {
        if let o = k.apply(extent: ext, arguments: [src, localBg, mask, bg]) { save(o, name + "_" + tag) }
    }
}

let files = (try FileManager.default.contentsOfDirectory(atPath: inDir)).filter { $0.hasSuffix(".png") || $0.hasSuffix(".jpg") }.sorted()
for f in files {
    guard let src = CIImage(contentsOf: URL(fileURLWithPath: inDir + "/" + f)) else { print("读不了", f); continue }
    let name = (f as NSString).deletingPathExtension
    let handler = VNImageRequestHandler(ciImage: src)
    let ra = VNGenerateForegroundInstanceMaskRequest()
    do {
        try handler.perform([ra])
        if let obs = ra.results?.first {
            let buf = try obs.generateScaledMaskForImage(forInstances: obs.allInstances, from: handler)
            emit(src, CIImage(cvPixelBuffer: buf), name + "_A")
            print("A 完成", f, "主体数", obs.allInstances.count)
        } else { print("A 没找到主体", f) }
    } catch { print("A 出错", f, error) }
    let rb = VNGeneratePersonSegmentationRequest()
    rb.qualityLevel = .accurate
    rb.outputPixelFormat = kCVPixelFormatType_OneComponent8
    do {
        try handler.perform([rb])
        if let pb = rb.results?.first?.pixelBuffer {
            emit(src, CIImage(cvPixelBuffer: pb), name + "_B")
            print("B 完成", f)
        } else { print("B 没结果", f) }
    } catch { print("B 出错", f, error) }
}
print("KOU_DONE")
