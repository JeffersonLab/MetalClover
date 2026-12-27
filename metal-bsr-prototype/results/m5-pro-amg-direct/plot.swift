// Run from metal-bsr-prototype with xcrun swift results/m5-pro-amg-direct/plot.swift [directory].
import AppKit

let folder = URL(fileURLWithPath: CommandLine.arguments.dropFirst().first ??
                 "results/m5-pro-amg-direct", isDirectory: true)
let lines = try String(contentsOf: folder.appendingPathComponent("comparison.csv"), encoding: .utf8)
    .split(whereSeparator: { $0.isNewline })
    .map { $0.split(separator: ",", omittingEmptySubsequences: false).map(String.init) }
let rows = lines.dropFirst().map { Dictionary(uniqueKeysWithValues: zip(lines[0], $0)) }
let width = 1120, height = 694
let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: width * 2, pixelsHigh: height * 2,
    bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
    bytesPerRow: 0, bitsPerPixel: 0)!
let context = NSGraphicsContext(bitmapImageRep: bitmap)!
NSGraphicsContext.current = context
let g = context.cgContext
g.scaleBy(x: 2, y: 2)
let ink = 0x14293c, muted = 0x455f75, grid = 0xdce4eb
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
let palette = [0x385bb4, 0x007d67]
let variants = rows.filter { $0["mode"] != "bicg" }
let values = variants.flatMap { row in ["saved1_pct", "saved2_pct"].map { Double(row[$0]!)! } }
let lo = min(0, floor((values.min()! - 0.05)/2)*2), hi = ceil((values.max()! + 0.05)/2)*2
let start = 264.0, end = 832.0
func position(_ v: Double) -> CGFloat { start + (end-start)*(v-lo)/(hi-lo) }
func dot(_ x: CGFloat, _ y: CGFloat, _ tint: Int) {
    let p = point(x,y)
    g.setFillColor(color(tint).cgColor)
    g.setStrokeColor(NSColor.white.cgColor)
    g.setLineWidth(1.4)
    g.addEllipse(in: CGRect(x: p.x-6.4, y: p.y-6.4, width: 12.8, height: 12.8))
    g.drawPath(using: .fillStroke)
}
g.setFillColor(NSColor.white.cgColor)
g.fill(CGRect(x: 0, y: 0, width: width, height: height))
label("AMG solve time saved with a direct bottom solve", 38, 40, 29, ink, true)
label("Apple M5 Pro     /     Relative to bottom BiCGStab     /     Reused hierarchy and factors", 40, 78, 18, muted)
line(point(40,108), point(1080,108), grid, 1.5)
label("Lattice", 40, 136, 16, muted, true)
label("RHS", 186, 136, 16, muted, true, 0.5)
for tick in stride(from: lo, through: hi, by: 2) {
    let x = position(tick)
    label(String(format: "%.0f%%", tick), x, 136, 16, muted, true, 0.5)
    line(point(x,159),point(x,587), tick == 0 ? muted : grid, tick == 0 ? 1.4 : 1)
}
for (i, field) in [(20,391,8),(24,280,6),(32,236,2)].enumerated() {
    let base = 159.0 + Double(i)*144
    if i > 0 { line(point(40,base-2),point(1080,base-2),grid) }
    label("\(field.0)³ × 256", 40, base+55, 20, ink, true)
    label("\(field.1) MeV", 40, base+83, 17, muted)
    for (j, w) in [1,field.2].enumerated() {
        let y = base + 34 + Double(j)*72
        label(String(w),186,y,20,ink,true,0.5)
        for (m, name) in ["cr32","cr16"].enumerated() {
            let a = variants.first { $0["L"] == String(field.0) && $0["width"] == String(w) && $0["mode"] == name }!
            let v = Double(a["saved_pct"]!)!, p = position(v), q = y + (m == 0 ? -11.0 : 11.0)
            let tint = palette[m], x = 933.0 + Double(m)*104
            let ends = ["saved1_pct","saved2_pct"].map { position(Double(a[$0]!)!) }
            line(point(ends[0],q),point(ends[1],q),tint,2.4)
            for e in ends { line(point(e,q-4),point(e,q+4),tint,1.6) }
            dot(p,q,tint)
            if i == 0 && j == 0 { label(m == 0 ? "FP32" : "FP16",x,136,17,tint,true,0.5) }
            label(String(format: "%.1f%%",v),x,y,20,tint,true,0.5)
        }
    }
}
line(point(40,595),point(1080,595),grid,1.5)
label("Dots show the saving from mean solve times. The lines span two comparisons in opposite run orders.",40,626,17,muted)
label("FP32 and FP16 refer to factor storage. Both use FP32 arithmetic and the same full FP64 residual test.",40,657,17,muted)
try bitmap.representation(using: .png, properties: [:])!.write(to: folder.appendingPathComponent("comparison.png"))
