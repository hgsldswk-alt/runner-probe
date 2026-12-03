// 效果云测驱动（背景虚化·示例蒙版）：在 GitHub 苹果电脑上用真 Vision 给内置示例图出灰度蒙版 PNG（和原图同尺寸）。
// 用法：eff <样本目录> <输出目录>；人像用 App 的 Blurrer.personMask，认不出人（宠物）就用前景实例分割。
// 输出 <样本>-mask.png（白＝主体）和 <样本>-check.png（主体叠红底，方便看边缘）。12-03 加：模拟器认不出人像，商店截图第 2–4 屏要用这两张蒙版。
import CoreImage
import Foundation
import ImageIO
import UniformTypeIdentifiers
import Vision

let args = CommandLine.arguments
let inDir = URL(fileURLWithPath: args[1]), outDir = URL(fileURLWithPath: args[2])
try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

func save(_ image: CIImage, _ name: String) {
    do {
        let cg = try Imaging.render(image, rect: nil)
        let url = outDir.appendingPathComponent(name + ".png")
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else { return }
        CGImageDestinationAddImage(dest, cg, nil)
        CGImageDestinationFinalize(dest)
        print("完成 保存", name)
    } catch { print("出错 保存", name, error) }
}

func foregroundMask(_ image: CIImage) throws -> CIImage? {
    let request = VNGenerateForegroundInstanceMaskRequest()
    let handler = VNImageRequestHandler(ciImage: image)
    try handler.perform([request])
    guard let result = request.results?.first else { return nil }
    let buffer = try result.generateScaledMaskForImage(forInstances: result.allInstances, from: handler)
    return Blurrer.fit(CIImage(cvPixelBuffer: buffer), to: image.extent)
}

let red = CIImage(color: CIColor(red: 0.85, green: 0.1, blue: 0.1))
let files = ((try? FileManager.default.contentsOfDirectory(atPath: inDir.path)) ?? []).filter { $0.hasSuffix(".png") || $0.hasSuffix(".jpg") }.sorted()
for f in files {
    let name = (f as NSString).deletingPathExtension
    do {
        let data = try Data(contentsOf: inDir.appendingPathComponent(f))
        let input = try PhotoInput(data: data)
        var mask = try Blurrer.personMask(for: input.image)
        var kind = "人像"
        // 宠物图人像分割会误选沙发（12-03 实测），文件名带 Pet 一律走前景实例分割
        if (name.contains("Pet") || Blurrer.coverage(mask) < 0.012), let fg = try foregroundMask(input.image) {
            mask = fg
            kind = "前景实例"
        }
        print("完成 分割", f, kind, "占比", String(format: "%.3f", Blurrer.coverage(mask)), "尺寸", input.width, "x", input.height)
        let gray = mask.applyingFilter("CIColorMatrix", parameters: [
            "inputRVector": CIVector(x: 1, y: 0, z: 0, w: 0), "inputGVector": CIVector(x: 1, y: 0, z: 0, w: 0),
            "inputBVector": CIVector(x: 1, y: 0, z: 0, w: 0), "inputAVector": CIVector(x: 0, y: 0, z: 0, w: 0),
            "inputBiasVector": CIVector(x: 0, y: 0, z: 0, w: 1)]).cropped(to: input.image.extent)
        save(gray, name + "-mask")
        let check = input.image.applyingFilter("CIBlendWithMask", parameters: [
            kCIInputBackgroundImageKey: red.cropped(to: input.image.extent), kCIInputMaskImageKey: gray])
        save(check, name + "-check")
    } catch { print("出错", f, error) }
}
