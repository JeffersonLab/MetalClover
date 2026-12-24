import AppKit
// xcrun swift results/m5-pro-bicg-half/plot.swift [directory]
let dir = CommandLine.arguments.dropFirst().first ?? "results/m5-pro-bicg-half"
typealias Row = [String:String]
func load(_ file: String) throws -> [Row] {
    let lines = try String(contentsOfFile: dir + "/" + file, encoding: .utf8)
        .split(separator: "\n").map { $0.split(separator: ",", omittingEmptySubsequences: false).map(String.init) }
    return lines.dropFirst().map { Dictionary(uniqueKeysWithValues: zip(lines[0], $0)) }
}
let store = try load("comparison.csv"), math = try load("math12.comparison.csv")
let W = 1440, H = 1000
let image = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: W*2, pixelsHigh: H*2,
    bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
    bytesPerRow: 0, bitsPerPixel: 0)!
let context = NSGraphicsContext(bitmapImageRep: image)!
NSGraphicsContext.current = context
let g = context.cgContext
g.scaleBy(x: 2, y: 2)
let ink = 0x16293e, muted = 0x495f72, faint = 0xd5dfe6
let palette = [0x2159b6, 0xb74614, 0x007765]
func color(_ v: Int) -> NSColor {
    NSColor(srgbRed: CGFloat((v>>16)&255)/255, green: CGFloat((v>>8)&255)/255, blue: CGFloat(v&255)/255, alpha: 1)
}
func point(_ x: CGFloat,_ y: CGFloat) -> CGPoint { CGPoint(x:x,y:CGFloat(H)-y) }
func label(_ s:String, _ x:CGFloat, _ y:CGFloat, _ size:CGFloat, _ tint:Int = ink,
           _ bold:Bool = false, _ align:CGFloat = 0) {
    let attr: [NSAttributedString.Key:Any] = [
        .font: NSFont.monospacedDigitSystemFont(ofSize:size,weight:bold ? .semibold : .regular),
        .foregroundColor:color(tint)]
    let dims = (s as NSString).size(withAttributes:attr)
    (s as NSString).draw(at:point(x-align*dims.width,y+dims.height/2),withAttributes:attr)
}
func line(_ pts:[CGPoint],_ tint:Int, _ width:CGFloat=1,_ dash:[CGFloat]=[]) {
    g.saveGState()
    g.setStrokeColor(color(tint).cgColor)
    g.setLineWidth(width)
    g.setLineJoin(.round)
    g.setLineDash(phase:0,lengths:dash)
    g.addLines(between:pts)
    g.strokePath()
    g.restoreGState()
}
func symbol(_ p:CGPoint,_ k:Int) {
    g.setStrokeColor(color(palette[k]).cgColor)
    g.setFillColor(NSColor.white.cgColor)
    g.setLineWidth(3)
    let rect = CGRect(x:p.x-5.5,y:p.y-5.5,width:11,height:11)
    if k == 0 { g.addEllipse(in:rect) }
    if k == 1 { g.addLines(between:[CGPoint(x:p.x,y:p.y+7),CGPoint(x:p.x-6,y:p.y-5),CGPoint(x:p.x+6,y:p.y-5)]); g.closePath() }
    if k == 2 { g.addRect(rect) }
    g.drawPath(using:.fillStroke)
}
g.setFillColor(NSColor.white.cgColor)
g.fill(CGRect(x:0,y:0,width:W,height:H))
label("Half precision and gauge reconstruction on Apple M5 Pro",44,47,34,ink,true)
label("Full-system solves  •  Chroma FP64 target 10⁻¹²  •  Setup excluded",45,87,20,muted)
for (k,title) in ["BiCGStab  /  FP16 storage", "BiCGStab  /  FP16 products", "AMG  /  mixed precision"].enumerated() {
    let x:CGFloat = [47, 485, 969][k]
    let pts = [point(x,138),point(x+51,138)]
    line(pts,palette[k],3,k == 1 ? [8,5] : [])
    symbol(point(x+25,138),k)
    label(title,x+67,138,21,palette[k],true)
}
line([point(44,176),point(1396,176)],faint)
let ratePeak = (store + math).flatMap { r in ["bicg_gflops","amg_gflops"].map { Double(r[$0]!)! } }.max()!
let rateMax = max(1.5,ceil(ratePeak/500)*0.5)
let rateSteps = Int(rateMax*2)
for (i,size) in ["20","24","32"].enumerated() {
    let a = store.filter { $0["lattice"]!.hasPrefix(size+"x") }
    let b = a.map { row in
        math.first { $0["lattice"] == row["lattice"] && $0["batch_width"] == row["batch_width"] } ?? [:]
    }
    let left:CGFloat = 110+CGFloat(i)*462, dx:CGFloat = 347/CGFloat(a.count-1)
    label(size+"³×256",left+64,214,26,ink,true)
    label(a[0]["pion_MeV"]!+" MeV",left+187,214,22,muted)
    for j in 0...1 {
        let y:CGFloat = j==0 ? 290 : 614
        label(j==0 ? "Seconds per RHS" : "Nominal TFLOP/s",left-4,y-34,18,ink,true)
        let h:CGFloat = 217
        let steps = j==0 ? 4 : rateSteps
        let series:[[Double]] = [a,b,a].enumerated().map { k,rows in
            let key = (k==2 ? "amg" : "bicg") + (j==0 ? "_s_per_rhs" : "_gflops")
            return rows.map { Double($0[key] ?? "") .map { $0 / (j==0 ? 1 : 1000) } ?? -1 }
        }
        let unit = [5.0,10.0,50.0][i]
        let top = j==0 ? ceil(series.flatMap{$0}.max()!*1.07/(4*unit))*4*unit : rateMax
        for tick in 0...steps {
            let v=top*Double(tick)/Double(steps), yy=y+h-h*CGFloat(tick)/CGFloat(steps)
            let target = j==1 && tick==2
            line([point(left-5,yy),point(left+352,yy)],target ? 0x8596a4 : faint,1,target ? [4,4] : [])
            label(String(format:j==0 ? "%.0f" : "%.1f",v),left-15,yy,17,muted,target,1)
        }
        for (k,values) in series.enumerated() {
            var last: CGPoint?
            let pts: [CGPoint] = values.enumerated().compactMap { t,v in
                guard v >= 0 else { last = nil; return nil }
                let p = point(left+dx*CGFloat(t),y+h*(1-CGFloat(v/top)))
                if let prev = last { line([prev,p],palette[k],3,k == 1 ? [8,5] : []) }
                last = p
                return p
            }
            for p in pts { symbol(p,k) }
        }
        for (t,r) in a.enumerated() { label(r["batch_width"]!,left+dx*CGFloat(t),y+h+23,17,muted,false,0.5) }
        for t in b.indices where b[t].isEmpty {
            label("×",left+dx*CGFloat(t)+17,y+h+23,19,palette[1],true,0.5)
        }
    }
    label("Resident RHS",left+173,888,18,muted,true,0.5)
}
line([point(44,914),point(1396,914)],faint)
label("× indicates FP16 product breakdown. Time axes vary by lattice. Rates include inactive lanes. Batch labels are equally spaced.",45,940,17,muted)
label("20³ BiCGStab storage times are medians of three runs. At 32³ and four RHS, AMG uses a shorter restart and releases scalar buffers.",45,972,17,muted)
try image.representation(using:.png,properties:[:])!.write(to:URL(fileURLWithPath:dir+"/comparison.png"))
