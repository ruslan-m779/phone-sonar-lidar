// Step 9: is it enough to tilt the iPad at elbow height, or must it move up and down? Simulated room.
// swiftc -O -D DEBUG -o /tmp/tilt ipad/RoomScanner/{DepthFrame,VoxelMap,PLY,SimulatedRoom}.swift analysis/09_tilt_or_lift/main.swift && /tmp/tilt
import Foundation
import simd
var random = SystemRandomNumberGenerator()
typealias R = SimulatedRoom
// All faces of room and furniture in 5 cm squares, without those that touch the floor or a wall.
var truth: [(String, SIMD3<Float>)] = []
func faces(_ name: String, _ lo: SIMD3<Float>, _ hi: SIMD3<Float>, room: Bool) {
    for axis in 0..<3 { for end in 0..<2 {
        let x = end == 0 ? lo[axis] : hi[axis]
        if !room && (abs(x - R.low[axis]) < 0.01 || abs(x - R.high[axis]) < 0.01) { continue }
        let (a, b) = ((axis + 1) % 3, (axis + 2) % 3)
        var s = lo[a] + 0.025
        while s < hi[a] { var t = lo[b] + 0.025; while t < hi[b] {
            var p = SIMD3<Float>.zero; p[axis] = x; p[a] = s; p[b] = t
            // Not inside another piece of furniture, for example the floor under the sofa.
            if !R.furniture.contains(where: { f in (0..<3).allSatisfy { p[$0] > f.low[$0] - 0.02 && p[$0] < f.high[$0] + 0.02 } && !(f.low == lo) }) {
                truth.append((room ? (axis == 1 ? (end == 0 ? "floor" : "ceiling") : "walls") : name + (axis == 1 ? (end == 0 ? " underside" : " top") : " sides"), p)) }
            t += 0.05 }; s += 0.05 }
    } }
}
faces("room", R.low, R.high, room: true)
for (f, n) in zip(R.furniture, ["sofa seat", "sofa back", "cabinet", "TV", "table", "legs", "legs", "legs", "legs", "wardrobe"]) { faces(n, f.low, f.high, room: false) }
for (label, height, wave, tilts) in [("elbow height, tilting", Float(-0.3), Float(0.02), true), ("up and down 0.8-1.9 m, tilting", -0.05, 0.55, true), ("elbow height, always level", -0.3, 0.02, false)] {
    let map = VoxelMap(size: 0.01), n = 400
    for i in 0..<n {
        let t = Float(i) / Float(n)
        let pose = tilts ? R.pose(t, height: height, wave: wave) : R.pose(t / 4, height: height, wave: wave)
        map.add(R.frame(pose: pose, noise: 0.005, random: &random))
    }
    let cloud = map.points(); var set = Set<SIMD3<Int32>>()
    for p in cloud { let c = (p.position / 0.05).rounded(.down); set.insert(SIMD3(Int32(c.x), Int32(c.y), Int32(c.z))) }
    var total: [String: (Int, Int)] = [:], all = (0, 0)
    for (name, p) in truth {
        let c = (p / 0.05).rounded(.down); var ok = false
        for x in -1...1 { for y in -1...1 { for z in -1...1 where set.contains(SIMD3(Int32(c.x) + Int32(x), Int32(c.y) + Int32(y), Int32(c.z) + Int32(z))) { ok = true } } }
        total[name, default: (0, 0)].0 += ok ? 1 : 0; total[name, default: (0, 0)].1 += 1; all.0 += ok ? 1 : 0; all.1 += 1
    }
    let e = cloud.map { R.error($0.position) }.sorted()
    print(label, "| covered \(100 * all.0 / all.1)% | median error \(String(format: "%.1f", 1000 * e[e.count / 2])) mm")
    print("   ", total.sorted { $0.key < $1.key }.map { "\($0.key) \(100 * $0.value.0 / $0.value.1)" }.joined(separator: ", "))
}
