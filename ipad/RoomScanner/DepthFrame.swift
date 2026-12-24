import simd

/// One depth image of the LiDAR with everything needed to place its pixels in the room.
///
/// Camera frame of ARKit: x to the right, y up, z backwards. World frame: y up, metres.
struct DepthFrame {
    var width: Int, height: Int
    var depth: [Float]                     // m along the camera axis, row by row from the top left
    var confidence: [UInt8]                // ARKit: 0 low, 1 medium, 2 high
    var colour: [SIMD3<UInt8>]             // red, green, blue of the camera picture at the same pixel
    var focal: SIMD2<Float>                // pixels of the depth image
    var centre: SIMD2<Float>
    var pose: simd_float4x4                // camera to world

    /// Position in the camera frame of pixel (u, v) at depth d.
    @inline(__always) func point(_ u: Int, _ v: Int, _ d: Float) -> SIMD3<Float> {
        SIMD3((Float(u) - centre.x) / focal.x * d, -(Float(v) - centre.y) / focal.y * d, -d)
    }
}
