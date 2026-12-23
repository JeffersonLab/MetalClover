import AppKit

// Usage from metal-bsr-prototype: xcrun swift results/m5-pro-bicg-batch/plot.swift
let directory = CommandLine.arguments.dropFirst().first ?? "results/m5-pro-bicg-batch"
let data = try String(contentsOfFile: directory + "/comparison.csv", encoding: .utf8)
  .split(separator: "\n").map { $0.split(separator: ",").map(String.init) }
let rows = data.dropFirst().map { Dictionary(uniqueKeysWithValues: zip(data[0], $0)) }
let width = 1280, height = 918, scale = 2
let image = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: width*scale, pixelsHigh: height*scale,
                            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true,
                            isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
let context = NSGraphicsContext(bitmapImageRep: image)!
NSGraphicsContext.current = context
context.cgContext.scaleBy(x: CGFloat(scale), y: CGFloat(scale))

let ink = 0x10283b, muted = 0x435c6f, line = 0xd6e0e6, cobalt = 0x375bb2, green = 0x007864
func color(_ hex: Int) -> NSColor {
    NSColor(srgbRed: CGFloat(hex >> 16)/255, green: CGFloat((hex >> 8) & 255)/255,
            blue: CGFloat(hex & 255)/255, alpha: 1)
}
func bar(_ x: CGFloat, _ y: CGFloat, _ w: CGFloat, _ h: CGFloat, _ hex: Int) {
    color(hex).setFill()
    NSRect(x: x, y: CGFloat(height)-y-h, width: w, height: h).fill()
}
func label(_ s: String, _ x: CGFloat, _ y: CGFloat, _ size: CGFloat, _ hex: Int,
           _ bold: Bool = false, _ center: Bool = false) {
    let attrs: [NSAttributedString.Key:Any] = [
        .font: NSFont.systemFont(ofSize:size, weight:bold ? .semibold : .regular),
        .foregroundColor: color(hex)]
    let sz = (s as NSString).size(withAttributes: attrs)
    (s as NSString).draw(at: NSPoint(x: x - (center ? sz.width/2 : 0),
                                     y: CGFloat(height)-y-sz.height/2), withAttributes: attrs)
}
bar(0,0,CGFloat(width),CGFloat(height),0xffffff)
label("BiCGStab and AMG on Apple M5 Pro",34,42,32,ink,true)
label("Matched Z₄ sources    /    FP64 target 10⁻¹²    /    Setup excluded",35,83,18,muted)
bar(930,38,24,14,cobalt)
label("BiCGStab",966,45,20,cobalt,true)
bar(1112,38,24,14,green)
label("AMG",1149,45,20,green,true)
bar(34,113,1212,1,line)
label("Lattice",34,147,18,muted,true)
label("Batch",211,147,18,muted,true,true)
label("Seconds per RHS",285,147,19,ink,true)
label("Nominal operator GFLOP/s",730,147,19,ink,true)
label("AMG speedup",1176,147,18,muted,true,true)
let maxRate = rows.flatMap { r in ["bicg","amg"].map { CGFloat(Double(r[$0+"_gflops"]!)!) } }.max()!
var y: CGFloat = 181
for size in ["20","24","32"] {
    let group = rows.filter { $0["lattice"]!.hasPrefix(size+"x") }
    let maxTime = group.map { CGFloat(Double($0["bicg_s_per_rhs"]!)!) }.max()!
    bar(34,y,1212,1.5,line)
    label(size+"³×256",34,y+31,22,ink,true)
    label(group[0]["pion_MeV"]!+" MeV",34,y+59,18,muted)
    for r in group {
        label(r["batch_width"]!,211,y+34,21,ink,true,true)
        for (k,method) in ["bicg","amg"].enumerated() {
            let cy = y + 21 + CGFloat(k)*25
            let t = Double(r[method+"_s_per_rhs"]!)!
            let g = Double(r[method+"_gflops"]!)!
            let a = CGFloat(t)*306/maxTime, b = CGFloat(g)*275/maxRate
            let c = k == 0 ? cobalt : green
            bar(285,cy-7,a,14,c)
            label(String(format:"%.2f",t),295+a,cy,17,c,true)
            bar(730,cy-7,b,14,c)
            label(String(format:"%.1f",g),740+b,cy,17,c,true)
        }
        label(String(format:"%.2f×",Double(r["amg_solve_speedup"]!)!),1176,y+34,21,ink,true,true)
        y += 68
    }
    y += 8
}
bar(34,y,1212,1.5,line)
label("Time bars scale within each lattice. Rate bars share one scale across all lattices and include inactive lanes.",34,y+33,17,muted)
label("AMG speedup is BiCGStab time divided by AMG time at the same resident batch width.",34,y+61,17,muted)
try image.representation(using: .png, properties: [:])!
  .write(to: URL(fileURLWithPath: directory + "/comparison.png"))
