// Test helper (macOS). Without a file: a drifting scan of the simulated room. With a file: repairs a stored scan.
//   repair                      tests, prints numbers
//   repair IMAGES.rsf OUT       writes OUT_before.ply, OUT_after.ply and OUT.csv (positions before and after)
import Foundation
import simd

func cloud(_ store: FrameStore, _ poses: [simd_float4x4]?) -> [CloudPoint] {
    let map = VoxelMap(size: 0.01)
    for i in store.entries.indices { var f = store.frame(i); if let poses { f.pose = poses[i] }; map.add(f) }
    return map.points()
}

func test(_ name: String, drifting: Bool) {
    var random = SystemRandomNumberGenerator()
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).rsf"), store = FrameStore(url: url)
    defer { store.delete() }
    let n = 450
    let jump = SimulatedRoom.drift(0.75) * SimulatedRoom.drift(0.7499).inverse
    for i in 0..<n {
        let t = Float(i) / Float(n), pose = SimulatedRoom.pose(t)
        var f = SimulatedRoom.frame(pose: pose, noise: 0.005, random: &random)
        if drifting { f.pose = SimulatedRoom.drift(t) * pose }
        store.add(f, time: 0.1 * Double(i), piece: drifting && t >= 0.75 ? 1 : 0, jump: drifting && t >= 0.75 ? jump : matrix_identity_float4x4)
    }
    store.close()
    let start = Date()
    guard let (poses, report) = Repair.run(store) else { print(name, "failed"); return }
    let seconds = Date().timeIntervalSince(start)
    func errors(_ c: [CloudPoint]) -> (Float, Double) {
        let e = c.map { SimulatedRoom.error($0.position) }.sorted()
        return (1000 * e[e.count / 2], Double(e.filter { $0 < 0.02 }.count) / Double(e.count))
    }
    let before = errors(cloud(store, nil)), after = errors(cloud(store, poses))
    let off = (poses ?? store.entries.map(\.pose)).enumerated().map { i, p in simd_length(p.columns.3 - SimulatedRoom.pose(Float(i) / Float(n)).columns.3) }.max()!
    print(name, "applied", report.applied, "before_mm", before.0, "within2cm", before.1, "after_mm", after.0, "within2cm", after.1,
          "worst_position_mm", 1000 * off, "own_before_mm", 1000 * report.before, "own_after_mm", 1000 * report.after, "seconds", seconds)
}

if CommandLine.arguments.count > 2 {
    let store = try FrameStore(reading: URL(fileURLWithPath: CommandLine.arguments[1])), out = CommandLine.arguments[2]
    var t = Date()
    guard let (poses, report) = Repair.run(store) else { fatalError("nothing to repair") }
    print(report, "seconds", Date().timeIntervalSince(t)); t = Date()
    try PLY.data(cloud(store, nil)).write(to: URL(fileURLWithPath: out + "_before.ply"))
    print("one cloud", Date().timeIntervalSince(t))
    if let poses { try PLY.data(cloud(store, poses)).write(to: URL(fileURLWithPath: out + "_after.ply")) }
    let lines = store.entries.enumerated().map { i, e in
        let a = e.pose.columns.3, b = (poses?[i] ?? e.pose).columns.3
        return "\(e.time),\(a.x),\(a.y),\(a.z),\(b.x),\(b.y),\(b.z)"
    }
    try (["time_s,x,y,z,x2,y2,z2"] + lines).joined(separator: "\n").write(toFile: out + ".csv", atomically: true, encoding: .utf8)
} else {
    test("drift", drifting: true)
    test("steady", drifting: false)
}
