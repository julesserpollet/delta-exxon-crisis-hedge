// Second margin check for FM442 A1 (development only, NOT submitted): the extent of every text line of the page
// (body text, tables, figure labels), read from the PDF's own geometry instead of from pixels.
// Lines inside the running header and footer bands (closer than BAND_CM to the top or bottom edge) are reported separately.
// Usage: swift dev/textbounds.swift file.pdf
import Foundation
import PDFKit

guard CommandLine.arguments.count >= 2, let doc = PDFDocument(url: URL(fileURLWithPath: CommandLine.arguments[1])) else { print("usage: swift textbounds.swift file.pdf"); exit(2) }
let cm = 72.0 / 2.54, BAND_CM = 2.3, MIN_CM = 2.54
var ok = true
for i in 0..<doc.pageCount {
    guard let page = doc.page(at: i) else { continue }
    let box = page.bounds(for: .mediaBox)
    guard let all = page.selection(for: box) else { continue }
    var left = Double.infinity, right = Double.infinity, top = Double.infinity, bottom = Double.infinity
    var headerLines = 0, footerLines = 0, bodyLines = 0
    for line in all.selectionsByLine() {
        let r = line.bounds(for: page)
        if r.width < 1 || r.height < 1 { continue }
        let fromTop = (box.height - r.maxY) / cm, fromBottom = r.minY / cm
        if fromTop < BAND_CM { headerLines += 1; continue }
        if fromBottom < BAND_CM { footerLines += 1; continue }
        bodyLines += 1
        left = min(left, r.minX / cm); right = min(right, (box.width - r.maxX) / cm)
        top = min(top, fromTop); bottom = min(bottom, fromBottom)
    }
    let pageOK = min(left, right, top, bottom) >= MIN_CM
    ok = ok && pageOK
    print(String(format: "page %d: text lines from the edges (cm)  left %.2f  right %.2f  top %.2f  bottom %.2f  -> %@  (%d body lines; %d header and %d footer lines excluded)",
                 i + 1, left, right, top, bottom, pageOK ? "OK" : "TOO CLOSE", bodyLines, headerLines, footerLines))
}
exit(ok ? 0 : 1)
