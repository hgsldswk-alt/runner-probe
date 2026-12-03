import CoreGraphics
import CoreImage
import CoreImage.CIFilterBuiltins
import CryptoKit
import Foundation
import ImageIO
import UniformTypeIdentifiers
import Vision

enum L {
    static func t(_ key: String) -> String { NSLocalizedString(key, comment: "") }
    static func f(_ key: String, _ args: CVarArg...) -> String {
        String(format: Self.t(key), locale: Locale.current, arguments: args)
    }
}

enum BlurIssue: String, LocalizedError {
    case unreadable, tooLarge, render, save, code, denied
    var errorDescription: String? { L.t("issue." + self.rawValue) }
}

enum Mode: String, Codable, CaseIterable, Identifiable {
    case blur, bokeh, mono, color, silhouette
    var id: String { self.rawValue }
    var premium: Bool { self != .blur }
    var title: String { L.t("mode." + self.rawValue) }
    var icon: String {
        switch self {
        case .blur: return "camera.aperture"
        case .bokeh: return "circle.hexagongrid"
        case .mono: return "circle.lefthalf.filled"
        case .color: return "paintpalette"
        case .silhouette: return "person.fill"
        }
    }
}

enum Feature: String, Codable, CaseIterable {
    case bokeh, mono, color, silhouette, fullSize, refine, batch
}

struct Swatch: Codable, Hashable {
    var r: Double, g: Double, b: Double
    static let palette: [Swatch] = [
        .init(r: 1, g: 1, b: 1), .init(r: 0.07, g: 0.07, b: 0.08), .init(r: 1, g: 0.95, b: 0.69),
        .init(r: 0.88, g: 0.62, b: 0.24), .init(r: 0.20, g: 0.36, b: 0.40), .init(r: 0.86, g: 0.90, b: 0.95),
    ]
    var ci: CIColor { CIColor(red: self.r, green: self.g, blue: self.b) }
}

enum BokehShape: Int, CaseIterable, Identifiable {
    case circle, heart, star, hexagon
    var id: Int { self.rawValue }
    private var name: String { ["circle", "heart", "star", "hexagon"][self.rawValue] }
    var icon: String { self.name + ".fill" }
    var title: String { L.t("shape." + self.name) }

    func path(radius r: CGFloat) -> CGPath {
        let path = CGMutablePath()
        switch self {
        case .circle:
            path.addEllipse(in: CGRect(x: -r, y: -r, width: 2 * r, height: 2 * r))
        case .hexagon:
            for index in 0..<6 {
                let angle = CGFloat(index) * .pi / 3 + .pi / 6
                let point = CGPoint(x: r * cos(angle), y: r * sin(angle))
                index == 0 ? path.move(to: point) : path.addLine(to: point)
            }
            path.closeSubpath()
        case .star:
            for index in 0..<10 {
                let angle = CGFloat(index) * .pi / 5 + .pi / 2
                let radius = index.isMultiple(of: 2) ? r : r * 0.47
                let point = CGPoint(x: radius * cos(angle), y: radius * sin(angle))
                index == 0 ? path.move(to: point) : path.addLine(to: point)
            }
            path.closeSubpath()
        case .heart:
            path.move(to: CGPoint(x: 0, y: -r))
            path.addCurve(to: CGPoint(x: -r, y: 0.3 * r), control1: CGPoint(x: -0.55 * r, y: -0.55 * r),
                          control2: CGPoint(x: -r, y: -0.2 * r))
            path.addArc(center: CGPoint(x: -0.5 * r, y: 0.3 * r), radius: 0.5 * r, startAngle: .pi, endAngle: 0, clockwise: true)
            path.addArc(center: CGPoint(x: 0.5 * r, y: 0.3 * r), radius: 0.5 * r, startAngle: .pi, endAngle: 0, clockwise: true)
            path.addCurve(to: CGPoint(x: 0, y: -r), control1: CGPoint(x: r, y: -0.2 * r),
                          control2: CGPoint(x: 0.55 * r, y: -0.55 * r))
            path.closeSubpath()
        }
        return path
    }
}

struct Look: Codable, Equatable {
    var mode: Mode = .blur
    var strength: Double = 0.55
    var swatch = 0
    var focus: CGPoint? = nil

    var features: Set<Feature> {
        switch self.mode {
        case .blur: return []
        case .bokeh: return [.bokeh]
        case .mono: return [.mono]
        case .color: return [.color]
        case .silhouette: return [.silhouette]
        }
    }
}

enum PresetCode {
    static let prefix = "BLURBG1:"

    static func make(_ look: Look) -> String {
        Self.prefix + "\(look.mode.rawValue)-\(Int((look.strength * 100).rounded()))-\(look.swatch)"
    }

    static func parse(_ text: String) -> Look? {
        guard let start = text.range(of: Self.prefix) else { return nil }
        let body = text[start.upperBound...].prefix { !$0.isWhitespace }
        let parts = body.split(separator: "-")
        guard parts.count == 3, let mode = Mode(rawValue: String(parts[0])),
              let strength = Int(parts[1]), (0...100).contains(strength),
              let swatch = Int(parts[2]), Swatch.palette.indices.contains(swatch) else { return nil }
        return Look(mode: mode, strength: Double(strength) / 100, swatch: swatch)
    }
}

enum Imaging {
    static let sRGB = CGColorSpace(name: CGColorSpace.sRGB)!
    static let context = CIContext(options: [.cacheIntermediates: false])

    static func render(_ image: CIImage, rect: CGRect? = nil) throws -> CGImage {
        guard let rendered = Self.context.createCGImage(image, from: rect ?? image.extent, format: .RGBA8,
                                                        colorSpace: Self.sRGB) else { throw BlurIssue.render }
        return rendered
    }

    static func scaled(_ image: CIImage, longest: CGFloat) -> CIImage {
        let extent = image.extent
        let scale = min(1, longest / max(extent.width, extent.height))
        guard scale < 1 else { return image }
        return image.applyingFilter("CILanczosScaleTransform", parameters: [kCIInputScaleKey: scale])
            .cropped(to: CGRect(x: 0, y: 0, width: (extent.width * scale).rounded(),
                                height: (extent.height * scale).rounded()))
    }

    static func thumbnail(_ image: CIImage, longest: CGFloat) throws -> CGImage {
        try Self.render(Self.scaled(image, longest: longest))
    }
}

struct PhotoInput {
    let image: CIImage
    var key = ""
    var width: Int { Int(self.image.extent.width) }
    var height: Int { Int(self.image.extent.height) }

    init(data: Data) throws {
        guard data.count <= 120_000_000 else { throw BlurIssue.tooLarge }
        self.key = SHA256.hash(data: data).prefix(8).map { String(format: "%02x", $0) }.joined()
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let width = properties[kCGImagePropertyPixelWidth] as? Int,
              let height = properties[kCGImagePropertyPixelHeight] as? Int,
              width > 0, height > 0 else { throw BlurIssue.unreadable }
        guard Double(width) * Double(height) <= 64_000_000 else { throw BlurIssue.tooLarge }
        guard let oriented = CIImage(data: data, options: [.applyOrientationProperty: true]) else {
            throw BlurIssue.unreadable
        }
        let normalized = oriented.transformed(by: CGAffineTransform(translationX: -oriented.extent.minX,
                                                                     y: -oriented.extent.minY))
        self.image = normalized.composited(over: CIImage(color: .white).cropped(to: normalized.extent))
            .cropped(to: normalized.extent)
    }

    init(image: CIImage) { self.image = image }
}

enum Blurrer {
    static let freeLongest: CGFloat = 2048
    static let previewLongest: CGFloat = 1280

    private static let kernel: Result<CIColorKernel, Error> = Result {
        guard let url = Bundle.main.url(forResource: "default", withExtension: "metallib") else {
            throw BlurIssue.render
        }
        return try CIColorKernel(functionName: "blurDecontaminate", fromMetalLibraryData: Data(contentsOf: url))
    }

    static func personMask(for image: CIImage) throws -> CIImage {
        let request = VNGeneratePersonSegmentationRequest()
        request.qualityLevel = .accurate
        request.outputPixelFormat = kCVPixelFormatType_OneComponent8
        try VNImageRequestHandler(ciImage: image).perform([request])
        guard let pixels = request.results?.first?.pixelBuffer else { throw BlurIssue.render }
        return Self.fit(CIImage(cvPixelBuffer: pixels), to: image.extent)
    }

    static func fit(_ mask: CIImage, to extent: CGRect) -> CIImage {
        mask.transformed(by: CGAffineTransform(scaleX: extent.width / mask.extent.width,
                                               y: extent.height / mask.extent.height))
            .transformed(by: CGAffineTransform(translationX: extent.minX, y: extent.minY))
            .cropped(to: extent)
    }

    static func coverage(_ mask: CIImage) -> Double {
        let average = mask.applyingFilter("CIAreaAverage", parameters: [kCIInputExtentKey: CIVector(cgRect: mask.extent)])
        var pixel = [UInt8](repeating: 0, count: 4)
        Imaging.context.render(average, toBitmap: &pixel, rowBytes: 4, bounds: CGRect(x: 0, y: 0, width: 1, height: 1),
                               format: .RGBA8, colorSpace: nil)
        return Double(pixel[0]) / 255
    }

    static func depthMask(data: Data, extent: CGRect) -> CIImage? {
        guard let raw = CIImage(data: data, options: [.auxiliaryDisparity: true, .applyOrientationProperty: true]) else {
            return nil
        }
        let disparity = raw.transformed(by: CGAffineTransform(translationX: -raw.extent.minX, y: -raw.extent.minY))
        let range = disparity.applyingFilter("CIAreaMinMax", parameters: [kCIInputExtentKey: CIVector(cgRect: disparity.extent)])
        var pixels = [Float](repeating: 0, count: 8)
        Imaging.context.render(range, toBitmap: &pixels, rowBytes: 32, bounds: CGRect(x: 0, y: 0, width: 2, height: 1),
                               format: .RGBAf, colorSpace: nil)
        let low = CGFloat(pixels[0]), high = CGFloat(pixels[4])
        guard high - low > 0.05 else { return nil }
        let k = 1 / (high - low)
        let normalized = disparity.applyingFilter("CIColorMatrix", parameters: [
            "inputRVector": CIVector(x: k, y: 0, z: 0, w: 0), "inputGVector": CIVector(x: k, y: 0, z: 0, w: 0),
            "inputBVector": CIVector(x: k, y: 0, z: 0, w: 0), "inputAVector": CIVector(x: 0, y: 0, z: 0, w: 0),
            "inputBiasVector": CIVector(x: -low * k, y: -low * k, z: -low * k, w: 1),
        ])
        let side = Double(min(disparity.extent.width, disparity.extent.height))
        let near = normalized.applyingFilter("CIColorThreshold", parameters: ["inputThreshold": 0.55])
            .clampedToExtent().applyingGaussianBlur(sigma: side * 0.015).cropped(to: disparity.extent)
        let mask = Self.fit(near, to: extent)
        let share = Self.coverage(mask)
        return share > 0.05 && share < 0.8 ? mask : nil
    }

    static func focusMask(extent: CGRect, focus: CGPoint) -> CIImage {
        let side = min(extent.width, extent.height)
        let center = CIVector(x: extent.minX + focus.x * extent.width, y: extent.maxY - focus.y * extent.height)
        return CIFilter(name: "CIRadialGradient", parameters: [
            "inputCenter": center, "inputRadius0": side * 0.20, "inputRadius1": side * 0.34,
            "inputColor0": CIColor.white, "inputColor1": CIColor.black,
        ])!.outputImage!.cropped(to: extent)
    }

    static func sigma(_ strength: Double, extent: CGRect) -> Double {
        strength * 0.03 * Double(max(extent.width, extent.height))
    }

    static func cleanBackground(image: CIImage, mask: CIImage, sigma: Double, bokeh: Bool) -> CIImage {
        let extent = image.extent
        let grow = max(2, 6 * max(extent.width, extent.height) / 1200)
        let grown = mask.applyingFilter("CIMorphologyMaximum", parameters: [kCIInputRadiusKey: grow]).cropped(to: extent)
        let weight = grown.applyingFilter("CIColorInvert").cropped(to: extent)
        let black = CIImage(color: .black).cropped(to: extent)
        let bgOnly = black.applyingFilter("CIBlendWithMask", parameters: [
            kCIInputBackgroundImageKey: image, kCIInputMaskImageKey: grown,
        ]).cropped(to: extent)
        func blur(_ input: CIImage) -> CIImage {
            let clamped = input.clampedToExtent()
            if bokeh {
                return clamped.applyingFilter("CIBokehBlur", parameters: [
                    kCIInputRadiusKey: min(sigma * 1.6, 500), "inputRingAmount": 0.25,
                    "inputRingSize": 0.12, "inputSoftness": 0.6,
                ]).cropped(to: extent)
            }
            return clamped.applyingGaussianBlur(sigma: sigma).cropped(to: extent)
        }
        let numerator = blur(bgOnly)
        let denominator = blur(weight).applyingFilter("CIColorClamp", parameters: [
            "inputMinComponents": CIVector(x: 0.002, y: 0.002, z: 0.002, w: 0),
        ]).cropped(to: extent)
        let divided = denominator.applyingFilter("CIDivideBlendMode", parameters: [
            kCIInputBackgroundImageKey: numerator,
        ]).cropped(to: extent)
        return divided.applyingFilter("CIColorClamp").cropped(to: extent)
    }

    static func apply(image: CIImage, mask: CIImage, look: Look) throws -> CIImage {
        let extent = image.extent
        guard look.strength > 0.001 || look.mode != .blur else { return image }
        switch look.mode {
        case .blur, .bokeh:
            let sigma = Self.sigma(look.strength, extent: extent)
            let shape = BokehShape(rawValue: look.swatch) ?? .circle
            var background = Self.cleanBackground(image: image, mask: mask, sigma: sigma,
                                                  bokeh: look.mode == .bokeh && shape == .circle)
            if look.mode == .bokeh, shape != .circle {
                background = try Self.shapedBokeh(image: image, mask: mask, background: background, shape: shape, sigma: sigma)
            }
            if look.mode == .blur {
                let light = Self.cleanBackground(image: image, mask: mask, sigma: sigma * 0.45, bokeh: false)
                let near = mask.clampedToExtent()
                    .applyingGaussianBlur(sigma: 0.06 * Double(max(extent.width, extent.height))).cropped(to: extent)
                background = light.applyingFilter("CIBlendWithMask", parameters: [
                    kCIInputBackgroundImageKey: background, kCIInputMaskImageKey: near,
                ]).cropped(to: extent)
            }
            return image.applyingFilter("CIBlendWithMask", parameters: [
                kCIInputBackgroundImageKey: background, kCIInputMaskImageKey: mask,
            ]).cropped(to: extent)
        case .mono, .color:
            let estimate = Self.cleanBackground(image: image, mask: mask, sigma: 6 * Double(max(extent.width, extent.height)) / 1200,
                                                bokeh: false)
            let fill: CIImage
            if look.mode == .mono {
                let gray = image.applyingFilter("CIPhotoEffectMono")
                fill = look.strength > 0.001
                    ? Self.cleanBackground(image: gray, mask: mask, sigma: Self.sigma(look.strength, extent: extent), bokeh: false)
                    : gray.cropped(to: extent)
            } else {
                fill = CIImage(color: Swatch.palette[look.swatch].ci).cropped(to: extent)
            }
            guard let output = try Self.kernel.get().apply(extent: extent, arguments: [image, estimate, mask, fill]) else {
                throw BlurIssue.render
            }
            return output
        case .silhouette:
            let color = CIImage(color: Swatch.palette[look.swatch == 0 ? 1 : look.swatch].ci).cropped(to: extent)
            let clear = CIImage(color: .clear).cropped(to: extent)
            return color.applyingFilter("CIBlendWithAlphaMask", parameters: [
                kCIInputBackgroundImageKey: clear, kCIInputMaskImageKey: Self.alpha(mask),
            ]).cropped(to: extent)
        }
    }

    static func shapedBokeh(image: CIImage, mask: CIImage, background: CIImage, shape: BokehShape,
                            sigma: Double) throws -> CIImage {
        let extent = image.extent
        let long = max(extent.width, extent.height)
        let grown = mask.applyingFilter("CIMorphologyMaximum", parameters: [kCIInputRadiusKey: max(2, 10 * long / 1200)])
            .cropped(to: extent)
        let bgOnly = CIImage(color: .black).cropped(to: extent).applyingFilter("CIBlendWithMask", parameters: [
            kCIInputBackgroundImageKey: image, kCIInputMaskImageKey: grown,
        ]).cropped(to: extent)
        let small = Imaging.scaled(bgOnly, longest: 56)
        let gw = Int(small.extent.width), gh = Int(small.extent.height)
        guard gw > 1, gh > 1 else { return background }
        var pixels = [UInt8](repeating: 0, count: gw * gh * 4)
        Imaging.context.render(small, toBitmap: &pixels, rowBytes: gw * 4, bounds: small.extent,
                               format: .RGBA8, colorSpace: Imaging.sRGB)
        let smallMask = Imaging.scaled(grown, longest: 56)
        var maskPixels = [UInt8](repeating: 0, count: gw * gh * 4)
        Imaging.context.render(smallMask, toBitmap: &maskPixels, rowBytes: gw * 4, bounds: smallMask.extent,
                               format: .RGBA8, colorSpace: nil)
        var lums = [Double](repeating: 0, count: gw * gh)
        for index in 0..<(gw * gh) {
            let red: Double = Double(pixels[index * 4]), green: Double = Double(pixels[index * 4 + 1])
            let blue: Double = Double(pixels[index * 4 + 2])
            lums[index] = (0.299 * red + 0.587 * green + 0.114 * blue) / 255.0
        }
        func near(_ x: Int, _ y: Int, radius: Int, _ body: (Int) -> Bool) -> Bool {
            for dy in -radius...radius {
                for dx in -radius...radius {
                    let nx = x + dx, ny = y + dy
                    guard nx >= 0, ny >= 0, nx < gw, ny < gh else { continue }
                    if body(ny * gw + nx) { return true }
                }
            }
            return false
        }
        var spots: [(x: Int, y: Int, lum: Double)] = []
        for y in 1..<(gh - 1) {
            for x in 1..<(gw - 1) {
                let index = y * gw + x
                let lum = lums[index]
                guard lum >= 0.42, !near(x, y, radius: 2, { maskPixels[$0 * 4] > 25 }) else { continue }
                var total = 0.0, count = 0.0
                for dy in -3...3 {
                    for dx in -3...3 {
                        let nx = x + dx, ny = y + dy
                        guard nx >= 0, ny >= 0, nx < gw, ny < gh, maskPixels[(ny * gw + nx) * 4] <= 25 else { continue }
                        total += lums[ny * gw + nx]
                        count += 1
                    }
                }
                let local = count > 0 ? total / count : lum
                guard lum - local >= 0.07, !near(x, y, radius: 1, { lums[$0] > lum }) else { continue }
                spots.append((x, y, lum))
            }
        }
        let threshold = 0.42
        let chosen = spots.sorted { $0.lum > $1.lum }.prefix(90)
        guard !chosen.isEmpty else { return background }

        let scale = min(1, 1600 / long)
        let cw = Int((extent.width * scale).rounded()), ch = Int((extent.height * scale).rounded())
        guard let context = CGContext(data: nil, width: cw, height: ch, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: Imaging.sRGB, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else {
            throw BlurIssue.render
        }
        let base = min(max(CGFloat(sigma) * scale * 0.9, CGFloat(cw) * 0.014), CGFloat(cw) * 0.06)
        for spot in chosen.reversed() {
            let i = (spot.y * gw + spot.x) * 4
            let strength = CGFloat((spot.lum - threshold) / max(0.001, 1 - threshold))
            let radius = base * (0.75 + 0.5 * strength)
            let jx = CGFloat((spot.x * 37 + spot.y * 17) % 11) / 11 - 0.5
            let jy = CGFloat((spot.x * 13 + spot.y * 29) % 11) / 11 - 0.5
            let center = CGPoint(x: (CGFloat(spot.x) + 0.5 + jx * 0.8) / CGFloat(gw) * CGFloat(cw),
                                 y: CGFloat(ch) - (CGFloat(spot.y) + 0.5 + jy * 0.8) / CGFloat(gh) * CGFloat(ch))
            let r = CGFloat(pixels[i]) / 255, g = CGFloat(pixels[i + 1]) / 255, b = CGFloat(pixels[i + 2]) / 255
            let alpha = 0.26 + 0.34 * strength
            context.saveGState()
            context.translateBy(x: center.x, y: center.y)
            context.addPath(shape.path(radius: radius))
            context.setFillColor(red: r, green: g, blue: b, alpha: alpha)
            context.fillPath()
            context.addPath(shape.path(radius: radius))
            context.setStrokeColor(red: min(1, r + 0.15), green: min(1, g + 0.15), blue: min(1, b + 0.15),
                                   alpha: min(1, alpha + 0.2))
            context.setLineWidth(max(1, radius * 0.09))
            context.strokePath()
            context.restoreGState()
        }
        guard let rendered = context.makeImage() else { throw BlurIssue.render }
        let sprites = CIImage(cgImage: rendered)
            .transformed(by: CGAffineTransform(scaleX: extent.width / CGFloat(cw), y: extent.height / CGFloat(ch)))
            .clampedToExtent()
            .applyingGaussianBlur(sigma: Double(base / scale) * 0.05)
            .cropped(to: extent)
        return sprites.applyingFilter("CIScreenBlendMode", parameters: [kCIInputBackgroundImageKey: background])
            .cropped(to: extent)
    }

    private static func alpha(_ mask: CIImage) -> CIImage {
        mask.applyingFilter("CIColorMatrix", parameters: [
            "inputRVector": CIVector(x: 0, y: 0, z: 0, w: 0), "inputGVector": CIVector(x: 0, y: 0, z: 0, w: 0),
            "inputBVector": CIVector(x: 0, y: 0, z: 0, w: 0), "inputAVector": CIVector(x: 1, y: 0, z: 0, w: 0),
        ])
    }

    static func export(image: CIImage, mask: CIImage, look: Look, fullSize: Bool) throws -> (Data, UTType, Int, Int) {
        let source = fullSize ? image : Imaging.scaled(image, longest: Self.freeLongest)
        let fitted = source.extent == image.extent ? mask : Self.fit(mask, to: source.extent)
        let output = try Self.apply(image: source, mask: fitted, look: look)
        let rendered = try Imaging.render(output)
        let data = NSMutableData()
        let type: UTType = look.mode == .silhouette ? .png : .jpeg
        guard let destination = CGImageDestinationCreateWithData(data, type.identifier as CFString, 1, nil) else {
            throw BlurIssue.save
        }
        let options: [CFString: Any] = type == .jpeg ? [kCGImageDestinationLossyCompressionQuality: 0.92] : [:]
        CGImageDestinationAddImage(destination, rendered, options as CFDictionary)
        guard CGImageDestinationFinalize(destination) else { throw BlurIssue.save }
        return (data as Data, type, rendered.width, rendered.height)
    }
}

struct Stroke: Codable, Equatable {
    var points: [CGPoint]
    var radius: CGFloat
    var add: Bool
}

enum Refine {
    static func apply(mask: CIImage, strokes: [Stroke]) -> CIImage {
        guard !strokes.isEmpty else { return mask }
        let extent = mask.extent
        var result = mask
        if let add = Self.layer(strokes.filter(\.add), extent: extent) {
            result = add.applyingFilter("CIMaximumCompositing", parameters: [kCIInputBackgroundImageKey: result])
                .cropped(to: extent)
        }
        if let remove = Self.layer(strokes.filter { !$0.add }, extent: extent) {
            let keep = remove.applyingFilter("CIColorInvert").cropped(to: extent)
            result = keep.applyingFilter("CIMultiplyCompositing", parameters: [kCIInputBackgroundImageKey: result])
                .cropped(to: extent)
        }
        return result
    }

    private static func layer(_ strokes: [Stroke], extent: CGRect) -> CIImage? {
        guard !strokes.isEmpty, extent.width > 0, extent.height > 0 else { return nil }
        let scale = min(1, 1024 / max(extent.width, extent.height))
        let width = max(1, Int((extent.width * scale).rounded()))
        let height = max(1, Int((extent.height * scale).rounded()))
        guard let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width,
                                      space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)
        else { return nil }
        context.setFillColor(gray: 0, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        context.setStrokeColor(gray: 1, alpha: 1)
        context.setFillColor(gray: 1, alpha: 1)
        context.setLineCap(.round)
        context.setLineJoin(.round)
        let side = CGFloat(min(width, height))
        for stroke in strokes {
            let points = stroke.points.map { CGPoint(x: $0.x * CGFloat(width), y: (1 - $0.y) * CGFloat(height)) }
            let radius = max(1, stroke.radius * side)
            if points.count == 1, let point = points.first {
                context.fillEllipse(in: CGRect(x: point.x - radius, y: point.y - radius, width: radius * 2, height: radius * 2))
            } else if let first = points.first {
                context.setLineWidth(radius * 2)
                context.beginPath()
                context.move(to: first)
                for point in points.dropFirst() { context.addLine(to: point) }
                context.strokePath()
            }
        }
        guard let image = context.makeImage() else { return nil }
        let feather = max(0.5, (strokes.map(\.radius).max() ?? 0.02) * side / 3)
        let drawn = CIImage(cgImage: image).clampedToExtent().applyingGaussianBlur(sigma: feather)
            .cropped(to: CGRect(x: 0, y: 0, width: width, height: height))
        return drawn.transformed(by: CGAffineTransform(scaleX: extent.width / CGFloat(width), y: extent.height / CGFloat(height)))
            .transformed(by: CGAffineTransform(translationX: extent.minX, y: extent.minY))
            .cropped(to: extent)
    }
}
