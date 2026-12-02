// PDF inspector for FM442 A1 (development only, not submitted).
// poppler (pdfinfo/pdftotext) is not installed, so this uses macOS PDFKit.
//
// Usage: swift dev/pdfinfo.swift file.pdf [--text] [--png OUTDIR]
//   prints page count, page sizes, document metadata and the ink margins (cm) of each page;
//   --text prints the text of each page; --png writes one PNG per page for visual checks.
import Foundation
import PDFKit
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import AppKit

let args = CommandLine.arguments
guard args.count >= 2 else { print("usage: swift pdfinfo.swift file.pdf [--text] [--png OUTDIR]"); exit(2) }
guard let doc = PDFDocument(url: URL(fileURLWithPath: args[1])) else { print("cannot open \(args[1])"); exit(1) }
let wantText = args.contains("--text")
let wantFonts = args.contains("--fonts")
var fontSizes: [String: Int] = [:]
var pngDir: String? = nil
if let i = args.firstIndex(of: "--png"), i + 1 < args.count { pngDir = args[i + 1] }

print("pages: \(doc.pageCount)")
if let attrs = doc.documentAttributes {
    for key in attrs.keys.map({ "\($0)" }).sorted() {
        let value = attrs.first(where: { "\($0.key)" == key })!.value
        print("meta \(key): \(value)")
    }
}

let scale: CGFloat = 2
let ptPerCm: CGFloat = 72 / 2.54
for i in 0..<doc.pageCount {
    guard let page = doc.page(at: i) else { continue }
    let box = page.bounds(for: .mediaBox)
    print("page \(i + 1): \(String(format: "%.2f", box.width)) x \(String(format: "%.2f", box.height)) pt (A4 = 595.28 x 841.89)")

    let w = Int(box.width * scale), h = Int(box.height * scale)
    guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                              space: CGColorSpaceCreateDeviceRGB(),
                              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { continue }
    ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
    ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
    ctx.scaleBy(x: scale, y: scale)
    page.draw(with: .mediaBox, to: ctx)
    guard let data = ctx.data else { continue }
    let px = data.bindMemory(to: UInt8.self, capacity: w * h * 4)

    var minX = w, maxX = -1, minY = h, maxY = -1
    for y in 0..<h {
        for x in 0..<w {
            let o = (y * w + x) * 4
            if px[o] < 250 || px[o + 1] < 250 || px[o + 2] < 250 {
                if x < minX { minX = x }
                if x > maxX { maxX = x }
                if y < minY { minY = y }
                if y > maxY { maxY = y }
            }
        }
    }
    if maxX >= 0 {
        let left = CGFloat(minX) / scale / ptPerCm
        let right = CGFloat(w - 1 - maxX) / scale / ptPerCm
        let top = CGFloat(minY) / scale / ptPerCm
        let bottom = CGFloat(h - 1 - maxY) / scale / ptPerCm
        print(String(format: "  ink margins cm: left %.2f  right %.2f  top %.2f  bottom %.2f  (need >= 2.54)", left, right, top, bottom))
    } else {
        print("  page is blank")
    }

    if let dir = pngDir, let image = ctx.makeImage() {
        try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        let out = URL(fileURLWithPath: dir).appendingPathComponent("page\(i + 1).png")
        if let dest = CGImageDestinationCreateWithURL(out as CFURL, UTType.png.identifier as CFString, 1, nil) {
            CGImageDestinationAddImage(dest, image, nil)
            CGImageDestinationFinalize(dest)
            print("  wrote \(out.lastPathComponent)")
        }
    }
    if wantFonts, let attr = page.attributedString {
        attr.enumerateAttribute(.font, in: NSRange(location: 0, length: attr.length)) { value, range, _ in
            if let f = value as? NSFont { fontSizes[String(format: "%.1f pt %@", f.pointSize, f.familyName ?? "?"), default: 0] += range.length }
        }
    }
    if wantText { print("--- text, page \(i + 1) ---"); print(page.string ?? "") }
}

if wantFonts { print("font sizes (characters):"); for (k, n) in fontSizes.sorted(by: { $0.value > $1.value }) { print("  \(k): \(n)") } }
