import Foundation
import simd

/// Standard file for point clouds: opens in CloudCompare, MeshLab and Blender.
/// In the file z points up, as in the Python code of this project: (x, y, z) = (x, -z, y) of ARKit.
enum PLY {
    private static let stride = 27         // bytes: 6 floats and 3 colours

    static func data(_ points: [CloudPoint]) -> Data {
        let header = """
        ply
        format binary_little_endian 1.0
        comment metres, z up, normals point to the scanner
        element vertex \(points.count)
        property float x
        property float y
        property float z
        property float nx
        property float ny
        property float nz
        property uchar red
        property uchar green
        property uchar blue
        end_header

        """
        var body = [UInt8](repeating: 0, count: points.count * stride)
        body.withUnsafeMutableBytes { out in
            for (i, p) in points.enumerated() {
                let numbers = [p.position.x, -p.position.z, p.position.y, p.normal.x, -p.normal.z, p.normal.y]
                for (k, v) in numbers.enumerated() { out.storeBytes(of: v, toByteOffset: i * stride + 4 * k, as: Float.self) }
                for k in 0..<3 { out[i * stride + 24 + k] = p.colour[k] }
            }
        }
        return Data(header.utf8) + Data(body)
    }

    /// Reads the files written above. Other PLY files have other layouts and are refused.
    static func points(_ data: Data) throws -> [CloudPoint] {
        let end = Data("end_header\n".utf8)
        guard let range = data.range(of: end), let header = String(data: data[..<range.lowerBound], encoding: .utf8),
              header.contains("binary_little_endian"), header.contains("property float nx"),
              let line = header.split(separator: "\n").first(where: { $0.hasPrefix("element vertex ") }),
              let count = Int(line.dropFirst(15)), count >= 0, data.distance(from: range.upperBound, to: data.endIndex) == count * stride
        else { throw CocoaError(.fileReadCorruptFile) }
        let start = data.distance(from: data.startIndex, to: range.upperBound)
        return data.withUnsafeBytes { raw in
            (0..<count).map { i in
                let at = start + i * stride
                let f = { (k: Int) in raw.loadUnaligned(fromByteOffset: at + 4 * k, as: Float.self) }
                return CloudPoint(position: SIMD3(f(0), f(2), -f(1)), normal: SIMD3(f(3), f(5), -f(4)),
                                  colour: SIMD3(raw[at + 24], raw[at + 25], raw[at + 26]))
            }
        }
    }
}
