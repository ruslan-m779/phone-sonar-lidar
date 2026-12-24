import simd

/// One point of the finished cloud.
struct CloudPoint: Equatable {
    var position: SIMD3<Float>             // m, y up
    var normal: SIMD3<Float>               // unit vector away from the surface, towards the iPad. Zero if unknown
    var colour: SIMD3<UInt8>
}

/// Merges many depth images into one point cloud.
///
/// Space is divided into cubes (voxels) of `size` metres. Every cube keeps the average position, normal and
/// colour of all measurements inside. That limits the memory and averages out noise. A cube counts only if
/// it was seen in at least `needed` depth images, which removes single wrong measurements.
final class VoxelMap {
    static let needed: UInt16 = 3
    static let farthest: Float = 5.0       // m, range of the LiDAR
    static let nearest: Float = 0.2
    static let most = 3_000_000            // cubes

    private struct Cell {
        var position = SIMD3<Float>.zero, normal = SIMD3<Float>.zero, colour = SIMD3<Float>.zero      // weighted sums
        var weight: Float = 0
        var lastFrame: Int32 = -1
        var frames: UInt16 = 0
    }

    let size: Float
    private(set) var count = 0             // cubes with at least one measurement
    private(set) var frameCount: Int32 = 0
    // Hash table with open addressing: much faster than a Dictionary, 50,000 pixels must fit in a few ms.
    private var keys: [Int64]
    private var cells: [Cell]
    private static let empty = Int64.min

    init(size: Float) {
        self.size = size
        keys = Array(repeating: Self.empty, count: 1 << 18)
        cells = Array(repeating: Cell(), count: 1 << 18)
    }

    // MARK: - Adding

    /// Adds the reliable pixels of one depth image.
    func add(_ frame: DepthFrame) {
        if keys.count < 10 * Self.most / 6, (count + frame.width * frame.height) * 10 > keys.count * 7 { grow() }
        let number = frameCount
        frameCount += 1
        let w = frame.width, h = frame.height, gap = 2
        let rotation = simd_float3x3(SIMD3(frame.pose.columns.0.x, frame.pose.columns.0.y, frame.pose.columns.0.z),
                                     SIMD3(frame.pose.columns.1.x, frame.pose.columns.1.y, frame.pose.columns.1.z),
                                     SIMD3(frame.pose.columns.2.x, frame.pose.columns.2.y, frame.pose.columns.2.z))
        let origin = SIMD3(frame.pose.columns.3.x, frame.pose.columns.3.y, frame.pose.columns.3.z)
        frame.depth.withUnsafeBufferPointer { depth in
            frame.confidence.withUnsafeBufferPointer { sure in
                for v in gap..<(h - gap) {
                    for u in gap..<(w - gap) {
                        let i = v * w + u, d = depth[i]
                        guard sure[i] == 2, d > Self.nearest, d < Self.farthest else { continue }
                        let left = depth[i - gap], right = depth[i + gap], above = depth[i - gap * w], below = depth[i + gap * w]
                        // At the edge of an object pixels average foreground and background and float in between.
                        guard abs(left - right) < 0.1 * d, abs(above - below) < 0.1 * d,
                              abs(left + right - 2 * d) < 0.03 * d, abs(above + below - 2 * d) < 0.03 * d else { continue }
                        let p = frame.point(u, v, d)
                        let across = frame.point(u + gap, v, right) - frame.point(u - gap, v, left)
                        let down = frame.point(u, v + gap, below) - frame.point(u, v - gap, above)
                        let n = simd_normalize(simd_cross(down, across))         // towards the camera
                        // Seen at a very flat angle, a small error in direction is a large one in depth.
                        guard -simd_dot(n, simd_normalize(p)) > 0.17 else { continue }                  // 80 degrees
                        // The noise grows with distance, so near measurements count more.
                        insert(rotation * p + origin, rotation * n, frame.colour[i], 1 / (d * d), number)
                    }
                }
            }
        }
    }

    @inline(__always) private func insert(_ p: SIMD3<Float>, _ n: SIMD3<Float>, _ c: SIMD3<UInt8>, _ weight: Float, _ frame: Int32) {
        guard n.x.isFinite, p.x.isFinite else { return }
        let k = Self.key(cube(p))
        var i = slot(k)
        if keys[i] == Self.empty {
            guard count < Self.most else { return }
            keys[i] = k
            count += 1
        }
        i = i & (keys.count - 1)
        cells[i].position += weight * p
        cells[i].normal += weight * n
        cells[i].colour += weight * SIMD3<Float>(Float(c.x), Float(c.y), Float(c.z))
        cells[i].weight += weight
        if cells[i].lastFrame != frame {
            cells[i].lastFrame = frame
            if cells[i].frames < .max { cells[i].frames += 1 }
        }
    }

    // MARK: - Hash table

    @inline(__always) private func cube(_ p: SIMD3<Float>) -> SIMD3<Int32> {
        let q = (p / size).rounded(.down)
        return SIMD3(Int32(q.x), Int32(q.y), Int32(q.z))
    }

    /// 21 bits per axis: enough for 10 km at 1 cm.
    @inline(__always) private static func key(_ c: SIMD3<Int32>) -> Int64 {
        let m: Int64 = 0x1FFFFF
        return (Int64(c.x) & m) << 42 | (Int64(c.y) & m) << 21 | (Int64(c.z) & m)
    }

    /// Index of the key, or of the empty place where it belongs.
    @inline(__always) private func slot(_ k: Int64) -> Int {
        var x = UInt64(bitPattern: k) &* 0x9E3779B97F4A7C15
        x ^= x >> 32
        var i = Int(truncatingIfNeeded: x) & (keys.count - 1)
        while keys[i] != Self.empty && keys[i] != k { i = (i + 1) & (keys.count - 1) }
        return i
    }

    private func grow() {
        let oldKeys = keys, oldCells = cells
        keys = Array(repeating: Self.empty, count: 2 * oldKeys.count)
        cells = Array(repeating: Cell(), count: 2 * oldKeys.count)
        for (i, k) in oldKeys.enumerated() where k != Self.empty {
            let j = slot(k)
            keys[j] = k
            cells[j] = oldCells[i]
        }
    }

    // MARK: - Reading

    /// The cloud. `neighbours`: a cube needs this many occupied cubes among the 26 around it, which removes specks.
    func points(neighbours: Int = 4) -> [CloudPoint] {
        var out: [CloudPoint] = []
        out.reserveCapacity(count)
        for i in 0..<keys.count where keys[i] != Self.empty && cells[i].frames >= Self.needed {
            let cell = cells[i], p = cell.position / cell.weight
            if neighbours > 0 {
                let c = cube(p)
                var found = 0
                search: for x in -1...1 { for y in -1...1 { for z in -1...1 where !(x == 0 && y == 0 && z == 0) {
                    let j = slot(Self.key(c &+ SIMD3(Int32(x), Int32(y), Int32(z))))
                    if keys[j] != Self.empty && cells[j].frames >= Self.needed { found += 1; if found >= neighbours { break search } }
                } } }
                if found < neighbours { continue }
            }
            let length = simd_length(cell.normal), c = cell.colour / cell.weight
            // Averaged normals that cancel each other say nothing.
            let normal = length > 0.3 * cell.weight ? cell.normal / length : .zero
            out.append(CloudPoint(position: p, normal: normal, colour: SIMD3(UInt8(c.x), UInt8(c.y), UInt8(c.z))))
        }
        return out
    }
}
