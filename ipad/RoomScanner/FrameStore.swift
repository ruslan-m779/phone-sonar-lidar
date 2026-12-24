import Foundation
import simd

/// All depth images of one scan in a temporary file, so that the cloud can be built again with better positions.
///
/// 5 bytes per pixel, about 250 kB per image or 150 MB per minute. File: "RSF1", width, height (Int32), then per image
/// time (Float64), focal (2 Float32), centre (2), pose (16, by columns), piece (Int32), jump (16), then per pixel
/// depth (UInt16, steps of 0.2 mm, lowest bit: reliable), then red, green, blue (UInt8).
final class FrameStore: @unchecked Sendable {
    struct Entry {
        var time: Double                   // s
        var pose: simd_float4x4            // camera to world, as ARKit gave it
        var piece: Int                     // counts up at every sudden correction by ARKit
        var jump: simd_float4x4            // the last correction: old world to new world
    }
    static let head = 12, info = 8 + 16 + 64 + 4 + 64
    let url: URL
    private(set) var entries: [Entry] = []
    private(set) var width = 0, height = 0
    private(set) var failed = false        // the disk is full: the images after that are missing
    private var handle: FileHandle?
    private var data = Data()

    init(url: URL) {
        self.url = url
        FileManager.default.createFile(atPath: url.path, contents: nil)
        handle = try? FileHandle(forWritingTo: url)
        failed = handle == nil
    }

    private var stride: Int { Self.info + 5 * width * height }

    func add(_ f: DepthFrame, time: Double, piece: Int, jump: simd_float4x4) {
        guard !failed, let handle else { return }
        do {
            if entries.isEmpty {
                width = f.width; height = f.height
                var start = Data("RSF1".utf8)
                for n in [Int32(width), Int32(height)] { withUnsafeBytes(of: n) { start.append(contentsOf: $0) } }
                try handle.write(contentsOf: start)
            }
            guard f.width == width, f.height == height else { return }
            var out = Data(count: stride)
            out.withUnsafeMutableBytes { b in
                b.storeBytes(of: time, as: Float64.self)
                b.storeBytes(of: f.focal, toByteOffset: 8, as: SIMD2<Float>.self)
                b.storeBytes(of: f.centre, toByteOffset: 16, as: SIMD2<Float>.self)
                b.storeBytes(of: f.pose, toByteOffset: 24, as: simd_float4x4.self)
                b.storeBytes(of: Int32(piece), toByteOffset: 88, as: Int32.self)
                b.storeBytes(of: jump, toByteOffset: 92, as: simd_float4x4.self)
                let n = width * height, colours = Self.info + 2 * n
                for i in 0..<n {
                    let d = f.depth[i].isFinite ? min(32767, max(0, (f.depth[i] * 5000).rounded())) : 0
                    b.storeBytes(of: UInt16(d) << 1 | (f.confidence[i] == 2 ? 1 : 0), toByteOffset: Self.info + 2 * i, as: UInt16.self)
                    b[colours + 3 * i] = f.colour[i].x; b[colours + 3 * i + 1] = f.colour[i].y; b[colours + 3 * i + 2] = f.colour[i].z
                }
            }
            try handle.write(contentsOf: out)
            entries.append(Entry(time: time, pose: f.pose, piece: piece, jump: jump))
        } catch { failed = true }
    }

    /// Ends the writing, so that `frame` can be used, also from several threads.
    func close() {
        try? handle?.close()
        handle = nil
        data = (try? Data(contentsOf: url, options: .alwaysMapped)) ?? Data()
        if data.count < Self.head + entries.count * stride { failed = true; entries = [] }
    }

    /// Opens a finished file.
    init(reading url: URL) throws {
        self.url = url
        data = try Data(contentsOf: url, options: .alwaysMapped)
        guard data.count > Self.head, data.prefix(4) == Data("RSF1".utf8) else { throw CocoaError(.fileReadCorruptFile) }
        data.withUnsafeBytes { b in
            width = Int(b.loadUnaligned(fromByteOffset: 4, as: Int32.self)); height = Int(b.loadUnaligned(fromByteOffset: 8, as: Int32.self))
            for i in 0..<(data.count - Self.head) / stride {
                let at = Self.head + i * stride
                entries.append(Entry(time: b.loadUnaligned(fromByteOffset: at, as: Float64.self),
                                     pose: b.loadUnaligned(fromByteOffset: at + 24, as: simd_float4x4.self),
                                     piece: Int(b.loadUnaligned(fromByteOffset: at + 88, as: Int32.self)),
                                     jump: b.loadUnaligned(fromByteOffset: at + 92, as: simd_float4x4.self)))
            }
        }
    }

    func frame(_ i: Int) -> DepthFrame {
        let n = width * height, at = Self.head + i * stride
        var f = DepthFrame(width: width, height: height, depth: .init(repeating: 0, count: n), confidence: .init(repeating: 0, count: n),
                           colour: .init(repeating: .zero, count: n), focal: .zero, centre: .zero, pose: entries[i].pose)
        data.withUnsafeBytes { b in
            f.focal = b.loadUnaligned(fromByteOffset: at + 8, as: SIMD2<Float>.self)
            f.centre = b.loadUnaligned(fromByteOffset: at + 16, as: SIMD2<Float>.self)
            let depths = at + Self.info, colours = depths + 2 * n
            for k in 0..<n {
                let d = b.loadUnaligned(fromByteOffset: depths + 2 * k, as: UInt16.self)
                f.depth[k] = Float(d >> 1) / 5000
                f.confidence[k] = d & 1 == 1 ? 2 : 0
                f.colour[k] = SIMD3(b[colours + 3 * k], b[colours + 3 * k + 1], b[colours + 3 * k + 2])
            }
        }
        return f
    }

    func delete() {
        try? handle?.close()
        handle = nil
        data = Data()
        try? FileManager.default.removeItem(at: url)
    }
}
