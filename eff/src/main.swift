// 效果云测驱动（背景虚化）：在 GitHub 苹果电脑（macOS，真 Vision）上跑 App 的 Core.swift 原样代码。
// 用法：eff <样本目录> <输出目录>
// 每张样本 × 模式输出：<样本>-<模式>.png（长边 720 整图）、<样本>-<模式>-hair.png（头顶发丝处 100% 原尺寸裁切），
// 外加 <样本>-orig-hair.png 做对照；剪影叠在红底上看边缘。
import CoreImage
import Foundation
import ImageIO
import UniformTypeIdentifiers

let args = CommandLine.arguments
let inDir = URL(fileURLWithPath: args[1]), outDir = URL(fileURLWithPath: args[2])
try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

func save(_ image: CIImage, _ name: String, rect: CGRect? = nil) {
    do {
        let cg = try Imaging.render(image, rect: rect)
        let url = outDir.appendingPathComponent(name + ".png")
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else { return }
        CGImageDestinationAddImage(dest, cg, nil)
        CGImageDestinationFinalize(dest)
    } catch { print("出错 保存", name, error) }
}

/// 遮罩最上方 15% 高度那一带的人像边缘（头发）：取 400×400 原尺寸裁切
func hairRect(_ mask: CIImage, extent: CGRect) -> CGRect {
    let small = Imaging.scaled(mask, longest: 200)
    let w = Int(small.extent.width), h = Int(small.extent.height)
    var px = [UInt8](repeating: 0, count: w * h * 4)
    Imaging.context.render(small, toBitmap: &px, rowBytes: w * 4, bounds: small.extent, format: .RGBA8, colorSpace: nil)
    var top = h, minX = w, maxX = 0
    for y in 0..<h { for x in 0..<w where px[(y * w + x) * 4] > 128 { top = min(top, y); minX = min(minX, x); maxX = max(maxX, x) } }
    let sx = extent.width / CGFloat(w), sy = extent.height / CGFloat(h)
    let cx = (CGFloat(minX + maxX) / 2) * sx, ty = CGFloat(top) * sy
    let side = min(400, extent.width, extent.height)
    // CI 坐标 y 向上：位图第 top 行 → y = 高 - ty；让裁切框上沿高出头顶 15%
    let maxY = min(extent.maxY, extent.height - ty + side * 0.15)
    return CGRect(x: max(0, min(cx - side / 2, extent.width - side)), y: max(0, maxY - side), width: side, height: side)
}

let red = CIImage(color: CIColor(red: 0.85, green: 0.1, blue: 0.1))
let files = ((try? FileManager.default.contentsOfDirectory(atPath: inDir.path)) ?? []).filter { $0.hasSuffix(".png") || $0.hasSuffix(".jpg") }.sorted()
for f in files {
    let name = (f as NSString).deletingPathExtension
    do {
        let data = try Data(contentsOf: inDir.appendingPathComponent(f))
        let input = try PhotoInput(data: data)
        let mask = try Blurrer.personMask(for: input.image)
        let cover = Blurrer.coverage(mask)
        print("完成 分割", f, "人像占比", String(format: "%.3f", cover), "尺寸", input.width, "x", input.height)
        guard cover > 0.012 else { print("没认出人", f); continue }
        let hair = hairRect(mask, extent: input.image.extent)
        save(Imaging.scaled(input.image, longest: 720), name + "-orig")
        save(input.image, name + "-orig-hair", rect: hair)
        let cases: [(String, Look)] = [
            ("blur", Look(mode: .blur, strength: 0.55, swatch: 0)),
            ("mono", Look(mode: .mono, strength: 0.3, swatch: 0)),
            ("silhouette", Look(mode: .silhouette, strength: 0.55, swatch: 1)),
            ("heart", Look(mode: .bokeh, strength: 0.55, swatch: BokehShape.heart.rawValue)),
            ("star", Look(mode: .bokeh, strength: 0.55, swatch: BokehShape.star.rawValue)),
        ]
        for (tag, look) in cases {
            var output = try Blurrer.apply(image: input.image, mask: mask, look: look)
            if look.mode == .silhouette { output = output.composited(over: red.cropped(to: output.extent)) }
            save(Imaging.scaled(output, longest: 720), name + "-" + tag)
            save(output, name + "-" + tag + "-hair", rect: hair)
        }
        print("完成", f)
    } catch { print("出错", f, error) }
}
print("EFF_DONE")
