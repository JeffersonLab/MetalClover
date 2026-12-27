// Run with xcrun swift results/m5-pro-amg-860/plot.swift [directory] [--paired].
import AppKit

let folder = URL(fileURLWithPath: CommandLine.arguments.dropFirst().first ??
                 "results/m5-pro-amg-860", isDirectory: true)
let width = 1160, height = 745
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
let data = [("1000b","Dense Z4"), ("1020b","Sources at 3 and 35"),
            ("1040a","Sources at 86 and 118"), ("1080a","Sources at 252 and 28")]
let teal = 0x007866, rust = 0xae421c
g.setFillColor(NSColor.white.cgColor)
g.fill(CGRect(x: 0, y: 0, width: width, height: height))
if CommandLine.arguments.contains("--paired") {
    // The input tables have numeric columns and plain identifiers without embedded commas.
    func rows(_ name: String) throws -> [[String: String]] {
        let url = folder.appendingPathComponent(name + ".csv")
        let lines = try String(contentsOf: url, encoding: .utf8).split(whereSeparator: { $0.isNewline })
        let keys = lines.first!.components(separatedBy: ",")
        return lines.dropFirst().map { Dictionary(uniqueKeysWithValues: zip(keys, $0.components(separatedBy: ","))) }
    }
    let fields = try rows("five").first!["fields"]!.components(separatedBy: " ")
    precondition(fields.count == 5)
    let table = try rows("comparison").filter { fields.contains($0["cfg"]!) && $0["mode"] != "cr32" }
    let traces = try fields.map { cfg in
        try rows(cfg + "/tile.actual").map { Double($0["max_relative"]!)! * 1e4 }
    }
    func dot(_ x: Double, _ y: Double, _ radius: Double, _ tint: Int) {
        let p = point(x,y)
        g.setFillColor(color(tint).cgColor)
        g.fillEllipse(in: CGRect(x:p.x-radius,y:p.y-radius,width:2*radius,height:2*radius))
    }
    label("AMG on five 236 MeV configurations", 38, 42, 30, ink, true)
    label("Apple M5 Pro    /    32³ × 256    /    Two physical sources per batch", 39, 82, 17, muted)
    dot(788,81,6,rust)
    label("BiCGStab", 805, 82, 17, rust, true)
    dot(942,81,6,teal)
    label("FP16 direct", 959, 82, 17, teal, true)
    line(point(38,111),point(1122,111),grid,1.5)
    label("Field",38,141,18,ink,true)
    label("Source times",38,167,15,muted)
    label("Seconds per RHS",180,141,18,ink,true)
    label("Nominal GFLOP/s",500,141,18,ink,true)
    label("FP16 bottom residual",820,141,18,ink,true)
    let lo = floor(traces.map { $0.min()! }.min()!), hi = ceil(traces.map { $0.max()! }.max()!)
    label(String(format:"%.0f to %.0f × 10⁻⁴",lo,hi),820,167,15,muted)
    label("Peak",1120,167,15,muted,false,1)
    func samples(_ r: [String:String], _ rate: Bool) -> [Double] {
        let work = Double(r["gflops"]!)! * Double(r["s_per_rhs"]!)!
        return ["first","second","third"].map { key in
            let t = Double(r[key]!)!
            return rate ? work/t : t
        }
    }
    for rate in [false,true] {
        let left = rate ? 500.0 : 180.0, step = rate ? 50.0 : 5.0
        let all = table.flatMap { samples($0,rate) }
        let low = floor(all.min()!/step)*step, high = ceil(all.max()!/step)*step
        func pos(_ v: Double) -> Double { left + 211*(v-low)/(high-low) }
        for v in [low,(low+high)/2,high] {
            label(String(format:"%g",v),pos(v),168,14,muted,false,0.5)
            line(point(pos(v),185),point(pos(v),625),grid)
        }
        for (i,cfg) in fields.enumerated() {
            for row in table where row["cfg"] == cfg {
                let direct = row["mode"] == "cr16", tint = direct ? teal : rust
                let y = 229.0+88*Double(i)+(direct ? 14 : -14)
                let v = samples(row,rate), center = Double(row[rate ? "gflops" : "s_per_rhs"]!)!
                line(point(pos(v.min()!),y),point(pos(v.max()!),y),tint,2)
                for x in v { dot(pos(x),y,2.5,tint) }
                dot(pos(center),y,7,0xffffff)
                dot(pos(center),y,5.5,tint)
                label(String(format:rate ? "%.0f" : "%.2f",center),left+278,y,17,tint,true,1)
            }
        }
    }
    for (i, cfg) in fields.enumerated() {
        let y = 229.0+88*Double(i)
        let row = table.first { $0["cfg"] == cfg }!
        label(cfg,38,y-13,21,ink,true)
        label(row["t0"]! + ", " + row["t1"]!,38,y+14,16,muted)
        line(point(38,y+44),point(1122,y+44),grid)
        let trace = traces[i]
        func x(_ j:Int) -> Double { 820 + Double(j)*228/Double(trace.count-1) }
        func sy(_ v:Double) -> Double { y+30-60*(v-lo)/(hi-lo) }
        g.setStrokeColor(color(teal).cgColor)
        g.setLineWidth(0.85)
        g.addLines(between: trace.indices.map { point(x($0),sy(trace[$0])) })
        g.strokePath()
        let peak = trace.max()!
        dot(x(trace.firstIndex(of:peak)!),sy(peak),3.7,ink)
        label(String(format:"%.2f",peak),1120,y,17,ink,true,1)
    }
    label("Lines span three timed rounds. Large dots show mean time and total nominal work divided by total time.",38,664,17,muted)
    label("Traces show the worse of two residuals at every coarsest solve in one untimed replay per field.",38,700,17,muted)
    try bitmap.representation(using: .png, properties: [:])!.write(to: folder.appendingPathComponent("five.png"))
    exit(0)
}
label("Accuracy of every FP16 direct bottom correction", 40, 40, 30, ink, true)
label("32³ × 256   /   236 MeV   /   Worst relative residual of the two RHS at each application, in units of 10⁻⁴", 41, 79, 18, muted)
line(point(40,109), point(1120,109), grid, 1.5)
var count = 0
for (i, row) in data.enumerated() {
    let file = folder.appendingPathComponent(row.0 + "/tile.actual.csv")
    let records = try String(contentsOf: file, encoding: .utf8).split(whereSeparator: { $0.isNewline }).dropFirst()
    let v = records.map { Double($0.split(separator: ",")[1])! * 1e4 }
    precondition(!v.isEmpty && v.allSatisfy { $0 >= 3.5 && $0 <= 7.5 })
    count += v.count
    let left = 87.0 + Double(i%2) * 564, top = 177.0 + Double(i/2) * 260
    let right = left + 459, bottom = top+153
    let maxVal = v.max()!, maxIndex = v.firstIndex(of:maxVal)!
    func x(_ j:Int) -> Double { left + (right-left)*Double(j)/Double(v.count-1) }
    func y(_ a:Double) -> Double { bottom-(a-3.5)/4*(bottom-top) }
    label(row.0, left-35, top-37, 21, ink, true)
    label(row.1, left+45, top-36, 16, muted)
    label(String(format:"Max %.2f",maxVal), right,top-37,17,rust,true,1)
    for tick in 4...7 {
        let pos = y(Double(tick))
        line(point(left,pos),point(right,pos),grid)
        label(String(tick),left-14,pos,15,muted,false,1)
    }
    line(point(left,top),point(left,bottom),grid)
    line(point(left,bottom),point(right,bottom),grid)
    for j in [0, (v.count/2)-1, v.count-1] {
        label(String(j+1), x(j), bottom+19,15,muted,false,0.5)
    }
    g.saveGState()
    g.setStrokeColor(color(teal).withAlphaComponent(0.80).cgColor)
    g.setLineWidth(0.92)
    g.addLines(between: v.indices.map { point(x($0), y(v[$0])) })
    g.strokePath()
    g.restoreGState()
    let p = point(x(maxIndex),y(maxVal))
    g.setFillColor(color(rust).cgColor)
    g.fillEllipse(in: CGRect(x:p.x-4.5,y:p.y-4.5,width:9,height:9))
}
line(point(40,647),point(1120,647),grid,1.5)
label("Horizontal axes count bottom applications within one replay. Orange dots mark the maximum for each field.",40,678,17,muted)
label("All \(count) checks use FP64 against the packed coarsest operator. Chroma independently checked the full solutions.",40,709,17,muted)
try bitmap.representation(using: .png, properties: [:])!.write(to: folder.appendingPathComponent("stability.png"))
