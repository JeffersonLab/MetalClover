// Run from metal-bsr-prototype with xcrun swift results/m5-pro-amg-smoother/plot.swift [directory].
import AppKit

let folder = URL(fileURLWithPath: CommandLine.arguments.dropFirst().first ??
                 "results/m5-pro-amg-smoother", isDirectory: true)
let lines = try String(contentsOf: folder.appendingPathComponent("comparison.csv"), encoding: .utf8)
    .split(whereSeparator: { $0.isNewline })
    .map { $0.split(separator: ",", omittingEmptySubsequences: false).map(String.init) }
let columns = ["L", "pion_MeV", "width", "mode", "seconds_per_rhs", "gflops"]
precondition(!lines.isEmpty && columns.allSatisfy(lines[0].contains), "Expected AMG comparison.csv")
let rows = lines.dropFirst().map { Dictionary(uniqueKeysWithValues: zip(lines[0], $0)) }
let widths = [[1, 2, 4, 8, 16], [1, 2, 4, 6, 8], [1, 2, 4]]
let coarse = rows.contains { $0["mode"] == "both" }
let modes = coarse ? ["simple", "both"] : ["one", "simple"]
let legends = coarse ? ["Fine only", "Fine and first coarse grid"] : ["Original fine smoother", "Simplified fine smoother"]

struct Axis {
    let low, high, step: Double
    let ticks: Int
    let format: String
    init(_ values: [Double], rate: Bool) {
        precondition(!values.isEmpty, "Expected at least one positive result")
        let lo = min(values.min()!, rate ? 1 : Double.infinity)
        let hi = max(values.max()!, rate ? 1 : 0)
        let span = max(hi - lo, hi * 0.05)
        let scale = pow(10.0, floor(log10(span / 5)))
        let units = rate ? [1.0, 2, 2.5, 5, 10] : [1.0, 2, 2.5, 3, 4, 5, 6, 8, 10]
        let unit = units.first { $0 * scale >= span / 5 }! * scale
        var decimals = rate ? 1 : 0
        while decimals < 5 {
            let scaled = unit * pow(10.0, Double(decimals))
            if abs(scaled - scaled.rounded()) < 1e-8 { break }
            decimals += 1
        }
        format = "%.\(decimals)f"
        let bottom = max(0, floor((lo - span * 0.06) / unit))
        let top = ceil((hi + span * 0.06) / unit)
        low = bottom * unit
        high = top * unit
        step = unit
        ticks = Int(top - bottom)
    }
}

let width = 1440, height = 1090
let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: width * 2, pixelsHigh: height * 2,
    bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
    bytesPerRow: 0, bitsPerPixel: 0)!
let context = NSGraphicsContext(bitmapImageRep: bitmap)!
NSGraphicsContext.current = context
let g = context.cgContext
g.scaleBy(x: 2, y: 2)
let ink = 0x14293c, muted = 0x455f75, grid = 0xdce4eb
let palette = [0x53677c, 0x006ca5]
let dashes: [[CGFloat]] = [[8, 5], []]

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
    let radius: CGFloat = m == 0 ? 7.5 : 4.5
    let r = CGRect(x: p.x - radius, y: p.y - radius, width: 2 * radius, height: 2 * radius)
    g.setLineWidth(m == 0 ? 2.5 : 1.5)
    if m == 0 {
        g.addEllipse(in: r)
    } else {
        g.setFillColor(color(palette[m]).cgColor)
        g.setStrokeColor(NSColor.white.cgColor)
        g.addRect(r)
    }
    g.drawPath(using: .fillStroke)
}

g.setFillColor(NSColor.white.cgColor)
g.fill(CGRect(x: 0, y: 0, width: width, height: height))
label("Single-pass AMG on Apple M5 Pro", 44, 45, 35, ink, true)
let study = coarse ? "Simplified smoothing" : "Fine-grid smoother comparison"
label(study + "   ·   FP64 residual target 10⁻¹²   ·   Setup excluded", 45, 88, 21, muted)
for m in modes.indices {
    let x: CGFloat = 46 + 465 * CGFloat(m)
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
        let y: CGFloat = rate ? 673 : 293
        let axis = rate ? rateAxis : timeAxis
        label(rate ? "Nominal TFLOP/s" : "Seconds per RHS", left - 16, y - 34, 19, ink, true)
        for tick in 0...axis.ticks {
            let v = axis.low + Double(tick) * axis.step
            let yy = y + h * (1 - CGFloat(tick) / CGFloat(axis.ticks))
            let target = rate && abs(v - 1) < 1e-6
            line(point(left - 19, yy), point(left + plotWidth + 19, yy),
                 target ? 0x879bae : grid, 1, target ? [5, 4] : [])
            label(String(format: axis.format, v), left - 30, yy, 17, muted, target, 1)
        }
        if !rate { label("Saved", left - 36, y + h + 60, 16, muted, true, 1) }
        for (j, batch) in widths[i].enumerated() {
            let x = left + CGFloat(j) * dx
            label(String(batch), x, y + h + 25, 18, muted, false, 0.5)
            if !rate {
                let group = data.filter { $0["width"] == String(batch) }
                func seconds(_ m: String) -> Double? {
                    positive(group.first { $0["mode"] == m }?["seconds_per_rhs"])
                }
                if let base = seconds(modes[0]), let tested = seconds(modes[1]) {
                    let pct = 100 * (1 - tested / base)
                    let text = abs(pct) < 0.05 ? "0.0%" : String(format: "%.1f%%", pct)
                    label(text, x, y + h + 60, 17, pct < -0.05 ? 0xa64613 : palette[1], true, 0.5)
                }
            }
        }
        // A filled square inside an open circle makes coincident measurements visible.
        var marks: [(CGPoint, Int)] = []
        for (m, mode) in modes.enumerated() {
            var previous: CGPoint?
            for (j, batch) in widths[i].enumerated() {
                let matches = data.filter { $0["mode"] == mode && $0["width"] == String(batch) }
                precondition(matches.count <= 1, "Expected one aggregate per lattice, mode and batch")
                let x = left + dx * CGFloat(j)
                guard let value = positive(matches.first?[rate ? "gflops" : "seconds_per_rhs"]) else {
                    missing = true
                    previous = nil
                    label("×", x + 16 * (CGFloat(m) - 0.5), y + h + 7, 16, palette[m], true, 0.5)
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
    label("RHS per batch", center, 955, 19, muted, true, 0.5)
}
line(point(44, 986), point(1396, 986), grid, 1.5)
let note = coarse
    ? "Time saved is relative to fine-only simplification. Negative values mean slower solves. Nominal rates exclude the skipped blocks."
    : "Time saved is relative to the original smoother. Nominal rates account for the lower operation count of the simplified smoother."
label(note,
      45, 1014, 17, muted)
label("Time scales vary by lattice. Batch sizes are equally spaced. At 32³, batch 4 uses restart 3." +
      (missing ? "   × indicates a missing measurement." : ""), 45, 1049, 17, muted)
try bitmap.representation(using: .png, properties: [:])!.write(to: folder.appendingPathComponent("comparison.png"))
