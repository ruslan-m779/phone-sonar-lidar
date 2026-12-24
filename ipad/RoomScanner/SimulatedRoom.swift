#if DEBUG
import simd

/// A furnished room with known surfaces, seen by an ideal camera. For tests and for the simulator, which has no LiDAR.
struct SimulatedRoom {
    struct Box { var low: SIMD3<Float>, high: SIMD3<Float>, colour: SIMD3<UInt8> }

    // y up. The camera starts at the origin, 1.4 m above the floor.
    static let low = SIMD3<Float>(-2.1, -1.4, -2.6), high = SIMD3<Float>(2.1, 1.1, 2.6)
    static let furniture = [
        Box(low: [-2.1, -1.4, -2.0], high: [-1.2, -0.95, 0.0], colour: [70, 105, 150]),         // sofa, seat
        Box(low: [-2.1, -0.95, -2.0], high: [-1.9, -0.55, 0.0], colour: [60, 90, 135]),         // sofa, back
        Box(low: [1.65, -1.4, -1.6], high: [2.1, -0.9, 0.2], colour: [150, 110, 75]),           // cabinet
        Box(low: [1.85, -0.8, -1.3], high: [1.90, -0.1, -0.1], colour: [30, 30, 34]),           // TV
        Box(low: [-0.5, -1.0, -1.4], high: [0.5, -0.96, -0.7], colour: [185, 140, 95]),         // table top
        Box(low: [-0.45, -1.4, -1.35], high: [-0.40, -1.0, -1.30], colour: [120, 85, 55]),      // table legs
        Box(low: [0.40, -1.4, -1.35], high: [0.45, -1.0, -1.30], colour: [120, 85, 55]),
        Box(low: [-0.45, -1.4, -0.80], high: [-0.40, -1.0, -0.75], colour: [120, 85, 55]),
        Box(low: [0.40, -1.4, -0.80], high: [0.45, -1.0, -0.75], colour: [120, 85, 55]),
        Box(low: [0.6, -1.4, 2.1], high: [1.9, 0.7, 2.6], colour: [215, 205, 185]),             // wardrobe
    ]

    /// Distance along the ray, and colour. The camera is inside the room and outside the furniture.
    private static func hit(_ o: SIMD3<Float>, _ d: SIMD3<Float>) -> (Float, SIMD3<UInt8>) {
        let far = simd_max((low - o) / d, (high - o) / d)
        var t = min(far.x, far.y, far.z)
        let p = o + t * d
        var colour: SIMD3<UInt8> = t == far.y ? (d.y < 0 ? [165, 130, 100] : [240, 240, 236]) : [226, 222, 210]
        if t == far.y, d.y < 0, Int((p.x / 0.2).rounded(.down)) % 2 == 0 { colour = [150, 117, 90] }      // floor boards
        for box in furniture {
            let a = (box.low - o) / d, b = (box.high - o) / d
            let near = simd_min(a, b), away = simd_max(a, b)
            let enter = max(near.x, near.y, near.z), leave = min(away.x, away.y, away.z)
            if enter > 0, enter < leave, enter < t { t = enter; colour = box.colour }
        }
        return (t, colour)
    }

    /// Depth image from a pose. noise: relative error of the depth, 1 standard deviation.
    static func frame(pose: simd_float4x4, noise: Float, random: inout SystemRandomNumberGenerator) -> DepthFrame {
        let w = 256, h = 192
        var f = DepthFrame(width: w, height: h, depth: .init(repeating: 0, count: w * h), confidence: .init(repeating: 2, count: w * h),
                           colour: .init(repeating: .zero, count: w * h), focal: [212, 212], centre: [127.5, 95.5], pose: pose)
        let o = SIMD3(pose.columns.3.x, pose.columns.3.y, pose.columns.3.z)
        for v in 0..<h {
            for u in 0..<w {
                let c = f.point(u, v, 1), d4 = pose * SIMD4(c, 0)
                let (t, colour) = hit(o, SIMD3(d4.x, d4.y, d4.z))
                // t is the depth along the camera axis, because the ray was scaled to depth 1.
                let normal = (0..<4).reduce(Float(0)) { s, _ in s + Float.random(in: -1...1, using: &random) } * 0.866
                f.depth[v * w + u] = t * (1 + noise * normal)
                f.colour[v * w + u] = colour
            }
        }
        return f
    }

    /// Slow walk around the middle of the room, looking outwards. One turn each level, down, up and half down. t from 0 to 1.
    /// height: of the iPad above the start (1.4 m above the floor), m. -0.3 is elbow height. wave: movement up and down, m.
    static func pose(_ t: Float, height: Float = -0.3, wave: Float = 0.02) -> simd_float4x4 {
        let turns: Float = 4, a = 2 * .pi * turns * t
        let tilt: Float = [0, -0.75, 0.7, -0.3][min(3, Int(4 * t))]
        // Looks across the room, so that the distance to the wall in view is 2 to 4 m.
        let position = SIMD3<Float>(0.9 * sin(a), height + wave * sin(3 * a), 0.9 * cos(a) + 0.5)
        let turn = simd_quatf(angle: a, axis: [0, 1, 0]) * simd_quatf(angle: tilt, axis: [1, 0, 0])
        var m = simd_float4x4(turn)
        m.columns.3 = SIMD4(position, 1)
        return m
    }

    /// Wrong position reported by the tracking: grows unevenly, up to about 0.2 m and 3 degrees, and is corrected at t = 0.75.
    static func drift(_ t: Float) -> simd_float4x4 {
        let x = t < 0.75 ? max(0, min(1, (t - 0.25) / 0.2)) * 0.7 + 0.3 * t / 0.75 : 0
        var m = simd_float4x4(simd_quatf(angle: 0.052 * x, axis: [0, 1, 0]))
        m.columns.3 = SIMD4(0.12 * x, 0.02 * x, -0.14 * x, 1)
        return m
    }

    /// Distance from a point to the nearest true surface.
    static func error(_ p: SIMD3<Float>) -> Float {
        func outside(_ lo: SIMD3<Float>, _ hi: SIMD3<Float>) -> Float {
            let q = simd_max(lo - p, p - hi)
            return simd_length(simd_max(q, .zero)) + min(max(q.x, q.y, q.z), 0)
        }
        return min(abs(outside(low, high)), furniture.map { abs(outside($0.low, $0.high)) }.min()!)
    }
}
#endif
