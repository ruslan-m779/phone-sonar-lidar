// Test helper (macOS): scans the simulated room and compares the cloud with the true surfaces.
import Foundation
import Metal
import simd

var random = SystemRandomNumberGenerator()
let frames = 240, map = VoxelMap(size: 0.01)
var adding = 0.0
for i in 0..<frames {
    let f = SimulatedRoom.frame(pose: SimulatedRoom.pose(Float(i) / Float(frames)), noise: 0.005, random: &random)
    let t = Date()
    map.add(f)
    adding += Date().timeIntervalSince(t)
}
let t = Date(), cloud = map.points(), reading = Date().timeIntervalSince(t)
let error = cloud.map { SimulatedRoom.error($0.position) }.sorted()
print("points", cloud.count, "median_mm", 1000 * error[error.count / 2], "p95_mm", 1000 * error[error.count * 95 / 100],
      "within2cm", Double(error.filter { $0 < 0.02 }.count) / Double(error.count))
print("time_ms_per_frame", 1000 * adding / Double(frames), "read_ms", 1000 * reading)

// Is each surface there? Points within 2 cm of the TV front, the table top, the floor and the ceiling.
func seen(_ lo: SIMD3<Float>, _ hi: SIMD3<Float>) -> [CloudPoint] {
    cloud.filter { p in (0..<3).allSatisfy { p.position[$0] > lo[$0] - 0.02 && p.position[$0] < hi[$0] + 0.02 } }
}
let tv = seen([1.85, -0.78, -1.28], [1.85, -0.12, -0.12]), table = seen([-0.48, -0.96, -1.38], [0.48, -0.96, -0.72])
/// Share of 5 cm squares with a point.
func filled(_ ps: [CloudPoint], _ a: Int, _ b: Int, _ area: Float) -> Float {
    Float(Set(ps.map { "\(Int(($0.position[a] / 0.05).rounded(.down))) \(Int(($0.position[b] / 0.05).rounded(.down)))" }).count) * 0.0025 / area
}
print("tv", filled(tv, 1, 2, 0.66 * 1.16), "table", filled(table, 0, 2, 0.96 * 0.66))
let up = table.map(\.normal.y).reduce(0, +) / Float(max(1, table.count)), side = tv.map(\.normal.x).reduce(0, +) / Float(max(1, tv.count))
print("normals", up, side)
let wood = table.reduce(SIMD3<Float>.zero) { $0 + SIMD3(Float($1.colour.x), Float($1.colour.y), Float($1.colour.z)) } / Float(max(1, table.count))
print("colour", wood.x, wood.y, wood.z)

let file = PLY.data(cloud), back = try PLY.points(file)
print("ply", back == cloud, (try? PLY.points(Data(file.dropLast(5)))) == nil)
// The shader is compiled only when the app runs, so Xcode does not notice mistakes in it.
if let gpu = MTLCreateSystemDefaultDevice() {
    let code = try String(contentsOfFile: CommandLine.arguments[2], encoding: .utf8)
    let from = code.range(of: "shader = \"\"\"\n")!.upperBound, to = code.range(of: "\"\"\"", range: from..<code.endIndex)!.lowerBound
    _ = try gpu.makeLibrary(source: String(code[from..<to]), options: nil)
}
print("shader ok")
if CommandLine.arguments.count > 1 { try file.write(to: URL(fileURLWithPath: CommandLine.arguments[1])) }
