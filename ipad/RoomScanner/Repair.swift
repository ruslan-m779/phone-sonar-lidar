import Foundation
import simd

/// Repairs the positions of a scan after ARKit has drifted or suddenly corrected itself.
///
/// The scan is cut into segments of about 3 s, in which the drift is negligible. Each segment k gets a small movement
/// T_k. All T_k together minimise
///   - the distances between surfaces that two segments have both seen (point to plane), and
///   - the change of T from one segment to the next, because ARKit is good over short times. At a sudden correction
///     by ARKit the known jump is taken out.
/// The first segment stays where it is. (In robotics: a pose graph, with all scans matched at the same time.)
enum Repair {
    struct Report: Codable, Sendable {
        var applied: Bool
        var before: Double, after: Double          // m, mean distance between surfaces seen at different times
        var largestShift: Double                   // m, largest correction of the iPad's position
        var segments: Int
    }

    private struct Segment {
        var images: Range<Int>
        var middle: Double                         // s
        var points: [SIMD3<Float>] = [], normals: [SIMD3<Float>] = []
        var grid: [Int64: Int32] = [:]             // cube of `cell` to a point in it
        var rooms: Set<Int64> = []                 // coarse cubes, to find segments that see the same place
        var centre = SIMD3<Double>.zero            // position of the iPad in the middle
    }
    private struct Move { var turn = simd_quatd(ix: 0, iy: 0, iz: 0, r: 1), shift = SIMD3<Double>.zero
        func callAsFunction(_ p: SIMD3<Double>) -> SIMD3<Double> { turn.act(p) + shift }
    }
    private static let cell: Float = 0.05

    @inline(__always) private static func key(_ p: SIMD3<Float>, _ size: Float) -> Int64 {
        let q = (p / size).rounded(.down), m: Int64 = 0x1FFFFF
        return (Int64(q.x) & m) << 42 | (Int64(q.y) & m) << 21 | (Int64(q.z) & m)
    }

    /// Better poses for all images of the store, or nil if there is nothing to gain.
    static func run(_ store: FrameStore) -> (poses: [simd_float4x4]?, report: Report)? {
        var e = store.entries
        guard e.count > 30 else { return nil }
        // First pieces of 3 s, then of 1.5 s for the drift inside them.
        guard let first = pass(store, &e, length: 3, reaches: [(0.3, 10), (0.15, 8), (0.08, 8), (0.05, 6)]),
              let second = pass(store, &e, length: 1.5, reaches: [(0.1, 5), (0.05, 6)]) else { return nil }
        let largest = zip(e, store.entries).map { Double(simd_length($0.pose.columns.3 - $1.pose.columns.3)) }.max() ?? 0
        // Only if it helps, and not if it moved the iPad further than drift can.
        let good = second.after < 0.95 * first.before && largest < 1.5
        return (good ? e.map(\.pose) : nil, Report(applied: good, before: first.before, after: second.after, largestShift: largest, segments: first.count))
    }

    /// Improves the poses once, and gives the mean distance between surfaces before and after.
    private static func pass(_ store: FrameStore, _ e: inout [FrameStore.Entry], length: Double, reaches: [(Float, Int)])
        -> (before: Double, after: Double, count: Int)? {
        let length = max(length, (e.last!.time - e[0].time) / 360 * length)          // at most 120 or 240 pieces
        var s = segments(e, length)
        guard s.count > 2 else { return nil }
        fill(&s, store, e)
        let pairs = neighbours(s)
        guard !pairs.isEmpty else { return nil }
        var moves = [Move](repeating: Move(), count: s.count)
        let before = quality(s, pairs, moves)
        for (reach, rounds) in reaches {
            for _ in 0..<rounds { guard step(s, pairs, e, reach, length / 3, &moves) else { return nil } }
        }
        let after = quality(s, pairs, moves), old = e
        for i in e.indices {
            e[i].pose = corrected(i, old, s, moves)
            e[i].jump = matrix_identity_float4x4             // it is part of the poses now
        }
        return (before, after, s.count)
    }

    // MARK: - Segments

    private static func segments(_ e: [FrameStore.Entry], _ length: Double) -> [Segment] {
        var out: [Segment] = [], from = 0
        for i in 1...e.count where i == e.count || e[i].piece != e[from].piece || e[i].time - e[from].time > length || e[i].time - e[i - 1].time > 1 {
            let c = e[(from + i - 1) / 2]
            var s = Segment(images: from..<i, middle: c.time)
            s.centre = SIMD3<Double>(Double(c.pose.columns.3.x), Double(c.pose.columns.3.y), Double(c.pose.columns.3.z))
            out.append(s)
            from = i
        }
        return out
    }

    /// The surfaces of each segment, averaged in cubes of 4 cm.
    private static func fill(_ s: inout [Segment], _ store: FrameStore, _ e: [FrameStore.Entry]) {
        s.withUnsafeMutableBufferPointer { b in
            nonisolated(unsafe) let b = b
            DispatchQueue.concurrentPerform(iterations: b.count) { k in
                let map = VoxelMap(size: 0.04), images = b[k].images
                for i in stride(from: images.lowerBound, to: images.upperBound, by: max(1, images.count / 10)) {
                    var f = store.frame(i)
                    f.pose = e[i].pose
                    map.add(f)
                }
                for p in map.points(neighbours: 2) where p.normal != .zero {
                    b[k].grid[key(p.position, cell)] = Int32(b[k].points.count)
                    b[k].rooms.insert(key(p.position, 0.5))
                    b[k].points.append(p.position); b[k].normals.append(p.normal)
                }
            }
        }
    }

    /// For each segment up to 12 others that see the same place, spread over the whole scan.
    private static func neighbours(_ s: [Segment]) -> [(Int, Int)] {
        var out: [(Int, Int)] = []
        for i in s.indices where s[i].points.count > 200 {
            let all = s.indices.filter { j in
                j != i && s[j].points.count > 200 && 10 * s[i].rooms.intersection(s[j].rooms).count > 3 * min(s[i].rooms.count, s[j].rooms.count)
            }
            let step = max(1, Double(all.count) / 12)
            for k in stride(from: 0.0, to: Double(all.count), by: step) { out.append((i, all[Int(k)])) }
        }
        return out
    }

    // MARK: - Matching

    /// Calls `use` with a point of segment i, the matching surface normal of segment j, and their distance, in the moved world.
    /// The match is searched along the normal, nearest first, among surfaces that face the same way.
    private static func match(_ a: Segment, _ b: Segment, _ A: Move, _ B: Move, _ reach: Float, _ most: Int,
                              _ use: (SIMD3<Double>, SIMD3<Double>, Double) -> Void) {
        // Straight from segment a to segment b.
        let back = B.turn.inverse, turn = simd_quatf(vector: SIMD4<Float>((back * A.turn).vector))
        let shift = SIMD3<Float>(back.act(A.shift - B.shift)), steps = Int((reach / cell).rounded(.up))
        for k in stride(from: 0, to: a.points.count, by: max(1, a.points.count / most)) {
            let p = turn.act(a.points[k]) + shift, n = turn.act(a.normals[k])
            var best = reach, hit: Int32 = -1
            for m in 0...steps where Float(m - 1) * cell < best {
                for side in m == 0 ? [Float(0)] : [1, -1] {
                    guard let j = b.grid[key(p + side * Float(m) * cell * n, cell)], simd_dot(b.normals[Int(j)], n) > 0.85 else { continue }
                    let r = abs(simd_dot(p - b.points[Int(j)], b.normals[Int(j)]))
                    if r < best { best = r; hit = j }
                }
            }
            guard hit >= 0 else { continue }
            let q = SIMD3<Double>(b.points[Int(hit)]), m = SIMD3<Double>(b.normals[Int(hit)]), P = SIMD3<Double>(p)
            use(B(P), B.turn.act(m), simd_dot(P - q, m))
        }
    }

    /// Mean distance between matching surfaces of segments that are at least 10 s apart.
    private static func quality(_ s: [Segment], _ pairs: [(Int, Int)], _ moves: [Move]) -> Double {
        let far = pairs.filter { abs(s[$0.0].middle - s[$0.1].middle) > 10 }, use = far.isEmpty ? pairs : far
        var part = [(Double, Double)](repeating: (0, 0), count: use.count)
        part.withUnsafeMutableBufferPointer { b in
            nonisolated(unsafe) let b = b
            DispatchQueue.concurrentPerform(iterations: use.count) { k in
                let (i, j) = use[k]
                match(s[i], s[j], moves[i], moves[j], 0.3, 400) { _, _, r in b[k].0 += abs(r); b[k].1 += 1 }
            }
        }
        return part.reduce(0) { $0 + $1.0 } / max(1, part.reduce(0) { $0 + $1.1 })
    }

    // MARK: - Solving

    /// Expected change of T between neighbouring segments of 3 s (m, rad): normal, and across a jump or a gap.
    private static let calm = (0.01, 0.0035), rough = (0.03, 0.017), lost = (0.15, 0.05)
    private static let tilt = 0.005                // rad. ARKit knows the vertical from gravity

    /// One Gauss-Newton step for all segments. False if the equations cannot be solved.
    private static func step(_ s: [Segment], _ pairs: [(Int, Int)], _ e: [FrameStore.Entry], _ reach: Float, _ relative: Double,
                             _ moves: inout [Move]) -> Bool {
        let n = 6 * s.count, now = moves
        var H = [Double](repeating: 0, count: n * n), g = [Double](repeating: 0, count: n)
        func add(_ i: Int, _ J: [Double], _ j: Int, _ K: [Double], _ r: Double, _ w: Double) {
            for a in 0..<6 {
                g[6 * i + a] += w * J[a] * r
                g[6 * j + a] += w * K[a] * r
                for b in 0..<6 {
                    H[(6 * i + a) * n + 6 * i + b] += w * J[a] * J[b]; H[(6 * j + a) * n + 6 * j + b] += w * K[a] * K[b]
                    H[(6 * i + a) * n + 6 * j + b] += w * J[a] * K[b]; H[(6 * j + a) * n + 6 * i + b] += w * K[a] * J[b]
                }
            }
        }
        // Surfaces. A row is (P x m, m) for one segment and its negative for the other.
        var sums = [[Double]](repeating: [], count: pairs.count)
        sums.withUnsafeMutableBufferPointer { out in
            nonisolated(unsafe) let out = out
            DispatchQueue.concurrentPerform(iterations: pairs.count) { k in
                let (i, j) = pairs[k], scale = Double(reach) / 3
                var h = [Double](repeating: 0, count: 42), count = 0.0          // 36 for the matrix, 6 for the right side
                match(s[i], s[j], now[i], now[j], reach, 600) { P, m, r in
                    let c = simd_cross(P, m), x = (c.x, c.y, c.z, m.x, m.y, m.z)
                    let w = 1 / pow(1 + (r / scale) * (r / scale), 2)           // wrong matches count little
                    withUnsafeBytes(of: x) { raw in
                        let v = raw.bindMemory(to: Double.self)
                        for a in 0..<6 { h[36 + a] += w * v[a] * r; for b in 0..<6 { h[6 * a + b] += w * v[a] * v[b] } }
                    }
                    count += 1
                }
                // Neighbouring points err together, so a pair counts like 40 independent ones of 1 cm.
                let f = count > 50 ? 40 / count / 1e-4 : 0
                out[k] = h.map { $0 * f }
            }
        }
        for (k, (i, j)) in pairs.enumerated() {
            for a in 0..<6 {
                g[6 * i + a] += sums[k][36 + a]; g[6 * j + a] -= sums[k][36 + a]
                for b in 0..<6 {
                    let v = sums[k][6 * a + b]
                    H[(6 * i + a) * n + 6 * i + b] += v; H[(6 * j + a) * n + 6 * j + b] += v
                    H[(6 * i + a) * n + 6 * j + b] -= v; H[(6 * j + a) * n + 6 * i + b] -= v
                }
            }
        }
        // From one segment to the next.
        for i in 0..<(s.count - 1) {
            let last = e[s[i].images.upperBound - 1], next = e[s[i + 1].images.lowerBound]
            let jumped = next.piece != last.piece
            let still = (calm.0 * relative.squareRoot(), calm.1 * relative.squareRoot())
            let spread = jumped ? rough : next.time - last.time > 1 ? lost : still
            // The end of segment i, seen by both. After a jump the same place has other ARKit coordinates.
            let c = SIMD3<Double>(Double(last.pose.columns.3.x), Double(last.pose.columns.3.y), Double(last.pose.columns.3.z))
            var c2 = c, turned = simd_quatd(ix: 0, iy: 0, iz: 0, r: 1)
            if jumped {
                let q = next.jump * last.pose.columns.3
                c2 = SIMD3(Double(q.x), Double(q.y), Double(q.z))
                turned = simd_quatd(vector: SIMD4<Double>(simd_quatf(next.jump).vector))
            }
            let P = moves[i](c), Q = moves[i + 1](c2), d = Q - P
            var q = moves[i + 1].turn * turned * moves[i].turn.inverse
            if q.real < 0 { q = simd_quatd(vector: -q.vector) }
            let o = 2 * q.imag
            for a in 0..<3 {
                var J = [Double](repeating: 0, count: 6), K = J
                K[a] = 1; J[a] = -1
                add(i, J, i + 1, K, o[a], 1 / (spread.1 * spread.1))
                // Row a of the movement of Q: w x Q + t, minus the same for P.
                func row(_ p: SIMD3<Double>, _ sign: Double) -> [Double] {
                    let rows: [[Double]] = [[0, p.z, -p.y, 1, 0, 0], [-p.z, 0, p.x, 0, 1, 0], [p.y, -p.x, 0, 0, 0, 1]]
                    return rows[a].map { sign * $0 }
                }
                add(i, row(P, -1), i + 1, row(Q, 1), d[a], 1 / (spread.0 * spread.0))
            }
        }
        for i in s.indices {
            for a in [0, 2] {                      // no tilting, the world's y axis is vertical
                let w: Double = 1 / (tilt * tilt), sign: Double = moves[i].turn.real < 0 ? -1 : 1
                let o: Double = 2 * sign * moves[i].turn.imag[a], k = 6 * i + a
                H[k * n + k] += w
                g[k] += w * o
            }
            for k in (6 * i)..<(6 * i + 6) { H[k * n + k] += i == 0 ? 1e12 : 1e-3 }      // the first one stays
        }
        guard solve(&H, &g, n) else { return false }
        for i in s.indices {
            let k = 6 * i
            let w = SIMD3<Double>(-g[k], -g[k + 1], -g[k + 2])
            let t = SIMD3<Double>(-g[k + 3], -g[k + 4], -g[k + 5])
            let angle = simd_length(w), q = angle > 1e-12 ? simd_quatd(angle: angle, axis: w / angle) : simd_quatd(ix: 0, iy: 0, iz: 0, r: 1)
            moves[i] = Move(turn: simd_normalize(q * moves[i].turn), shift: q.act(moves[i].shift) + t)
        }
        return true
    }

    /// Cholesky. The solution replaces g.
    private static func solve(_ H: inout [Double], _ g: inout [Double], _ n: Int) -> Bool {
        H.withUnsafeMutableBufferPointer { h in
            for i in 0..<n {
                for j in 0...i {
                    var v = h[i * n + j]
                    let a = h.baseAddress! + i * n, b = h.baseAddress! + j * n
                    for k in 0..<j { v -= a[k] * b[k] }
                    if i == j { guard v > 0 else { return false }; h[i * n + i] = v.squareRoot() } else { h[i * n + j] = v / b[j] }
                }
            }
            for i in 0..<n { for k in 0..<i { g[i] -= h[i * n + k] * g[k] }; g[i] /= h[i * n + i] }
            for i in (0..<n).reversed() { for k in (i + 1)..<n { g[i] -= h[k * n + i] * g[k] }; g[i] /= h[i * n + i] }
            return true
        }
    }

    // MARK: - Result

    /// Pose of image i. The movement changes smoothly between the middles of two segments, but not across a jump.
    private static func corrected(_ i: Int, _ e: [FrameStore.Entry], _ s: [Segment], _ moves: [Move]) -> simd_float4x4 {
        let k = s.firstIndex { $0.images.contains(i) }!, t = e[i].time
        let other = t < s[k].middle ? k - 1 : k + 1
        var part = 0.0
        if s.indices.contains(other), e[s[other].images.lowerBound].piece == e[i].piece {
            part = abs(t - s[k].middle) / abs(s[other].middle - s[k].middle)
        }
        let c = e[i].pose.columns.3, p = SIMD3<Double>(Double(c.x), Double(c.y), Double(c.z))
        let o = part > 0 ? moves[other] : moves[k]
        let q = simd_slerp(moves[k].turn, o.turn, part), place = simd_mix(moves[k](p), o(p), SIMD3(repeating: part))
        var out = simd_float4x4(simd_quatf(vector: SIMD4<Float>(q.vector)) * simd_quatf(e[i].pose))
        out.columns.3 = SIMD4(Float(place.x), Float(place.y), Float(place.z), 1)
        return out
    }
}
