// Run from metal-bsr-prototype with xcrun swift results/m5-pro-amg-arnoldi/plot.swift [directory].
import AppKit

let folder = URL(fileURLWithPath: CommandLine.arguments.dropFirst().first ??
                 "results/m5-pro-amg-arnoldi", isDirectory: true)
let lines = try String(contentsOf: folder.appendingPathComponent("comparison.csv"), encoding: .utf8)
    .split(whereSeparator: { $0.isNewline })
    .map { $0.split(separator: ",", omittingEmptySubsequences: false).map(String.init) }
let columns = ["L", "pion_MeV", "width", "mode", "seconds_per_rhs", "gflops"]
precondition(!lines.isEmpty && columns.allSatisfy(lines[0].contains), "Expected AMG comparison.csv")
let rows = lines.dropFirst().map { Dictionary(uniqueKeysWithValues: zip(lines[0], $0)) }
let widths = [[1, 2, 4, 8, 16], [1, 2, 4, 6, 8], [1, 2, 4]]
let modes = ["baseline", "two", "one"]
let legends = ["Original mixed AMG", "Adaptive  ·  two passes", "Adaptive  ·  one pass"]

struct Axis {
    let low, high, step: Double
    let ticks: Int
    init(_ values: [Double], rate: Bool) {
        let lo = min(values.min()!, rate ? 1 : Double.infinity)
        let hi = max(values.max()!, rate ? 1 : 0)
        let span = max(hi - lo, hi * 0.05)
        let scale = pow(10.0, floor(log10(span / 5)))
        let unit = rate ? (span <= 0.7 ? 0.1 : (span <= 1.5 ? 0.2 : 0.5)) :
            [1, 2, 2.5, 3, 4, 5, 6, 8, 10].first { $0 * scale >= span / 5 }! * scale
        let bottom = max(0, floor((lo - span * 0.06) / unit))
        let top = ceil((hi + span * 0.06) / unit)
        low = bottom * unit
        high = top * unit
        step = unit
        ticks = Int(top - bottom)
    }
}

let width = 1440, height = 1040
let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: width * 2, pixelsHigh: height * 2,
    bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
    bytesPerRow: 0, bitsPerPixel: 0)!
let context = NSGraphicsContext(bitmapImageRep: bitmap)!
NSGraphicsContext.current = context
let g = context.cgContext
g.scaleBy(x: 2, y: 2)
let ink = 0x14293c, muted = 0x455f75, grid = 0xdce4eb
let palette = [0x57697a, 0x1761bf, 0xb3440d]
let dashes: [[CGFloat]] = [[4, 5], [13, 5], []]

func color(_ value: Int) -> NSColor {
    NSColor(srgbRed: CGFloat((value >> 16) & 255) / 255, green: CGFloat((value >> 8) & 255) / 255,
            blue: CGFloat(value & 255) / 255, alpha: 1)
}
func point(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: x, y: CGFloat(height) - y) }
func label(_ text: String, _ x: CGFloat, _ y: CGFloat, _ size: CGFloat, _ tint: Int = ink,
           _ bold: Bool = false, _ align: CGFloat = 0) {
    let attrs: [NSAttributedString.Key: Any] = [
        .font: NSFont.monospacedDigitSystemFont(ofSize: size, weight: bold ? .semibold : .regular),
        .foregroundColor: color(tint)]
    let dim = (text as NSString).size(withAttributes: attrs)
    (text as NSString).draw(at: point(x - align * dim.width, y + dim.height / 2), withAttributes: attrs)
}
func line(_ a: CGPoint, _ b: CGPoint, _ tint: Int, _ thickness: CGFloat = 1, _ dash: [CGFloat] = []) {
    g.saveGState()
    g.setStrokeColor(color(tint).cgColor)
    g.setLineWidth(thickness)
    g.setLineDash(phase: 0, lengths: dash)
    g.addLines(between: [a, b])
    g.strokePath()
    g.restoreGState()
}
func marker(_ p: CGPoint, _ m: Int) {
    g.setStrokeColor(color(palette[m]).cgColor)
    g.setFillColor(NSColor.white.cgColor)
    g.setLineWidth(2.8)
    let r = CGRect(x: p.x - 4.6, y: p.y - 4.6, width: 9.2, height: 9.2)
    switch m {
    case 0: g.addEllipse(in: r)
    case 1: g.addRect(r)
    default:
        g.addLines(between: [CGPoint(x: p.x, y: p.y + 6.1),
                             CGPoint(x: p.x - 5.5, y: p.y - 4.4),
                             CGPoint(x: p.x + 5.5, y: p.y - 4.4)])
        g.closePath()
    }
    g.drawPath(using: .fillStroke)
}

g.setFillColor(NSColor.white.cgColor)
g.fill(CGRect(x: 0, y: 0, width: width, height: height))
label("AMG batch scaling on Apple M5 Pro", 44, 45, 35, ink, true)
label("Full-system solves   ·   FP64 residual target 10⁻¹²   ·   Setup excluded", 45, 88, 21, muted)
for m in modes.indices {
    let x: CGFloat = 46 + 463 * CGFloat(m)
    line(point(x, 139), point(x + 58, 139), palette[m], 3, dashes[m])
    marker(point(x + 29, 139), m)
    label(legends[m], x + 73, 139, 22, palette[m], true)
}
line(point(44, 176), point(1396, 176), grid, 1.5)

func positive(_ text: String?) -> Double? {
    guard let x = Double(text ?? ""), x.isFinite && x > 0 else { return nil }
    return x
}
let rateAxis = Axis(rows.compactMap { positive($0["gflops"]).map { $0 / 1000 } }, rate: true)
var missing = false
for (i, lattice) in ["20", "24", "32"].enumerated() {
    let data = rows.filter { $0["L"] == lattice }
    let masses = Set(data.compactMap { $0["pion_MeV"] })
    precondition(masses.count == 1, "Expected a single pion mass for each lattice")
    let left = 115 + CGFloat(i) * 462, plotWidth: CGFloat = 335, h: CGFloat = 220
    let dx = plotWidth / CGFloat(widths[i].count - 1)
    let center = left + plotWidth / 2
    label(lattice + "³×256", center - 9, 215, 26, ink, true, 1)
    label(masses.first! + " MeV", center + 9, 215, 23, muted)
    let timeAxis = Axis(data.compactMap { positive($0["seconds_per_rhs"]) }, rate: false)
    for rate in [false, true] {
        let y: CGFloat = rate ? 623 : 293
        let axis = rate ? rateAxis : timeAxis
        let format = rate || axis.step != axis.step.rounded() ? "%.1f" : "%.0f"
        label(rate ? "Nominal TFLOP/s" : "Seconds per RHS", left - 16, y - 34, 19, ink, true)
        for tick in 0...axis.ticks {
            let v = axis.low + Double(tick) * axis.step
            let yy = y + h * (1 - CGFloat(tick) / CGFloat(axis.ticks))
            let target = rate && abs(v - 1) < 1e-6
            line(point(left - 19, yy), point(left + plotWidth + 19, yy),
                 target ? 0x879bae : grid, 1, target ? [5, 4] : [])
            label(String(format: format, v), left - 30, yy, 17, muted, target, 1)
        }
        for (j, batch) in widths[i].enumerated() {
            label(String(batch), left + CGFloat(j) * dx, y + h + 25, 18, muted, false, 0.5)
        }
        // Dodge markers within each categorical batch and layer all markers over all lines.
        var marks: [(CGPoint, Int)] = []
        for (m, mode) in modes.enumerated() {
            var previous: CGPoint?
            for (j, batch) in widths[i].enumerated() {
                let matches = data.filter { $0["mode"] == mode && $0["width"] == String(batch) }
                precondition(matches.count <= 1, "Expected one aggregate per lattice, mode and batch")
                let x = left + dx * CGFloat(j) + 13 * CGFloat(m - 1)
                guard let value = positive(matches.first?[rate ? "gflops" : "seconds_per_rhs"]) else {
                    missing = true
                    previous = nil
                    label("×", x, y + h + 7, 16, palette[m], true, 0.5)
                    continue
                }
                let v = rate ? value / 1000 : value
                let p = point(x, y + h * CGFloat((axis.high - v) / (axis.high - axis.low)))
                if let last = previous { line(last, p, palette[m], 3, dashes[m]) }
                marks.append((p, m))
                previous = p
            }
        }
        for (p, m) in marks { marker(p, m) }
    }
    label("RHS per batch", center, 905, 19, muted, true, 0.5)
}
line(point(44, 936), point(1396, 936), grid, 1.5)
label("Both adaptive modes use four-way dot products. Passes refer to fine-grid orthogonalization. At 32³, batch 4 uses restart 3.",
      45, 964, 17, muted)
label("Time scales vary by lattice. Batch sizes are equally spaced, with symbols offset within each group." +
      (missing ? "   × indicates a missing measurement." : ""), 45, 999, 17, muted)
try bitmap.representation(using: .png, properties: [:])!.write(to: folder.appendingPathComponent("comparison.png"))
