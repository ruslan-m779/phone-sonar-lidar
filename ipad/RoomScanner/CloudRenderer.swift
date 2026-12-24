import MetalKit
import simd

/// How the points are coloured.
enum CloudColour: Int, CaseIterable, Identifiable {
    case camera, height, relief
    var id: Int { rawValue }
    var name: String { ["Camera", "Height", "Relief"][rawValue] }
}

/// The eye of the viewer. It turns around `target`.
struct Orbit: Equatable {
    var target = SIMD3<Float>.zero
    var yaw: Float = 0.6, pitch: Float = 0.7           // radians
    var distance: Float = 6                            // m
    static let fieldOfView: Float = 0.9                // radians, vertical

    var direction: SIMD3<Float> { SIMD3(cos(pitch) * sin(yaw), sin(pitch), cos(pitch) * cos(yaw)) }    // target to eye
    var eye: SIMD3<Float> { target + distance * direction }
    /// To the right and up on the screen.
    var right: SIMD3<Float> { SIMD3(cos(yaw), 0, -sin(yaw)) }
    var up: SIMD3<Float> { simd_cross(direction, right) }

    func matrix(aspect: Float) -> simd_float4x4 {
        let z = direction, x = right, y = up, e = eye
        let view = simd_float4x4(rows: [SIMD4(x, -simd_dot(x, e)), SIMD4(y, -simd_dot(y, e)), SIMD4(z, -simd_dot(z, e)),
                                        SIMD4(0, 0, 0, 1)])
        let f = 1 / tan(Self.fieldOfView / 2), near: Float = 0.02, far: Float = 200
        let projection = simd_float4x4(rows: [SIMD4(f / aspect, 0, 0, 0), SIMD4(0, f, 0, 0),
                                              SIMD4(0, 0, far / (near - far), near * far / (near - far)), SIMD4(0, 0, -1, 0)])
        return projection * view
    }
}

/// Draws a point cloud with Metal: every point as a small disc whose size on the screen follows its distance.
final class CloudRenderer: NSObject, MTKViewDelegate {
    // Same layout as in the shader below.
    private struct Vertex { var x, y, z: Float; var colour: SIMD4<UInt8>; var normal: SIMD4<Int8> }
    private struct Uniforms {
        var matrix: simd_float4x4
        var eye: SIMD4<Float>
        var sizes: SIMD4<Float>                        // size of a point at 1 m in pixels, cut height, lowest, highest
        var mode: SIMD4<Int32>                         // colour, hide near walls
    }

    var orbit = Orbit() { didSet { dirty = true } }
    var colour = CloudColour.camera { didSet { dirty = true } }
    var cut: Float = .infinity { didSet { dirty = true } }                    // m, points above are hidden
    var hidesNearWalls = true { didSet { dirty = true } }
    private(set) var aspect: Float = 1                                        // width by height of the picture
    private(set) var low = SIMD3<Float>.zero, high = SIMD3<Float>.one         // without strays
    private var pointSize: Float = 0.01                                       // m
    private var dirty = true
    var resized: (() -> Void)?

    private let device: MTLDevice, queue: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState, depthState: MTLDepthStencilState
    private var vertices: MTLBuffer?
    private var count = 0

    init?(view: MTKView) {
        // The shader is compiled when the app runs: Xcode 26 needs an extra download to do it beforehand.
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue(),
              let library = try? device.makeLibrary(source: Self.shader, options: nil) else { return nil }
        view.device = device
        view.colorPixelFormat = .bgra8Unorm
        view.depthStencilPixelFormat = .depth32Float
        view.clearColor = MTLClearColor(red: 0.075, green: 0.08, blue: 0.09, alpha: 1)
        let p = MTLRenderPipelineDescriptor()
        p.vertexFunction = library.makeFunction(name: "place")
        p.fragmentFunction = library.makeFunction(name: "paint")
        p.colorAttachments[0].pixelFormat = view.colorPixelFormat
        p.depthAttachmentPixelFormat = view.depthStencilPixelFormat
        let d = MTLDepthStencilDescriptor()
        d.depthCompareFunction = .less
        d.isDepthWriteEnabled = true
        guard let pipeline = try? device.makeRenderPipelineState(descriptor: p), let state = device.makeDepthStencilState(descriptor: d)
        else { return nil }
        (self.device, self.queue, self.pipeline, depthState) = (device, queue, pipeline, state)
        super.init()
    }

    /// size: distance between neighbouring points, m.
    func show(_ points: [CloudPoint], size: Float) {
        pointSize = size
        count = points.count
        dirty = true
        guard !points.isEmpty else { vertices = nil; return }
        let buffer = device.makeBuffer(length: points.count * MemoryLayout<Vertex>.stride, options: .storageModeShared)
        if let out = buffer?.contents().bindMemory(to: Vertex.self, capacity: points.count) {
            for (i, p) in points.enumerated() {
                let n = simd_clamp(p.normal, SIMD3(repeating: -1), SIMD3(repeating: 1)) * 127
                out[i] = Vertex(x: p.position.x, y: p.position.y, z: p.position.z, colour: SIMD4(p.colour, 255),
                                normal: SIMD4(Int8(n.x), Int8(n.y), Int8(n.z), 0))
            }
        }
        vertices = buffer
        // Range without the outermost 0.5 %, from at most 20,000 points.
        let step = max(1, points.count / 20_000)
        let some = stride(from: 0, to: points.count, by: step).map { points[$0].position }
        for k in 0..<3 {
            let v = some.map { $0[k] }.sorted()
            low[k] = v[v.count / 200]
            high[k] = v[v.count - 1 - v.count / 200]
        }
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        dirty = true
        aspect = Float(size.width / max(1, size.height))
        resized?()
    }

    func draw(in view: MTKView) {
        // Nothing changed: keep the last picture and save battery.
        guard dirty, let pass = view.currentRenderPassDescriptor, let drawable = view.currentDrawable,
              let commands = queue.makeCommandBuffer(), let encoder = commands.makeRenderCommandEncoder(descriptor: pass) else { return }
        dirty = false
        if let vertices, count > 0 {
            let width = Float(view.drawableSize.width), height = Float(view.drawableSize.height)
            // 1.6: discs overlap, so that a surface looks closed.
            let pixels = 1.6 * pointSize * height / (2 * tan(Orbit.fieldOfView / 2))
            var u = Uniforms(matrix: orbit.matrix(aspect: width / max(1, height)), eye: SIMD4(orbit.eye, 1),
                             sizes: SIMD4(pixels, cut, low.y, high.y), mode: SIMD4(Int32(colour.rawValue), hidesNearWalls ? 1 : 0, 0, 0))
            encoder.setRenderPipelineState(pipeline)
            encoder.setDepthStencilState(depthState)
            encoder.setVertexBuffer(vertices, offset: 0, index: 0)
            encoder.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
            encoder.drawPrimitives(type: .point, vertexStart: 0, vertexCount: count)
        }
        encoder.endEncoding()
        commands.present(drawable)
        commands.commit()
    }

    static let shader = """
    #include <metal_stdlib>
    using namespace metal;
    struct Vertex { packed_float3 position; uchar4 colour; char4 normal; };
    struct Uniforms { float4x4 matrix; float4 eye; float4 sizes; int4 mode; };
    struct Point { float4 position [[position]]; float size [[point_size]]; float3 colour; };

    // Dark blue over green to yellow (close to "viridis"), readable for colour-blind people.
    static float3 ramp(float t) {
        const float3 c[5] = {float3(.27, .25, .55), float3(.19, .45, .56), float3(.13, .65, .52), float3(.48, .82, .32), float3(.99, .91, .15)};
        float x = clamp(t, 0.0, 1.0) * 4;
        int i = min(3, int(x));
        return mix(c[i], c[i + 1], x - i);
    }

    vertex Point place(const device Vertex *v [[buffer(0)]], constant Uniforms &u [[buffer(1)]], uint i [[vertex_id]]) {
        Point out;
        float3 p = float3(v[i].position), n = float3(float4(v[i].normal).xyz) / 127.0;
        float3 look = normalize(u.eye.xyz - p);
        bool known = dot(n, n) > 0.25;
        float facing = known ? dot(normalize(n), look) : 1.0;
        out.position = u.matrix * float4(p, 1);
        // Hidden points are moved outside the picture. 0.15 and not 0, because the normals are noisy.
        if (p.y > u.sizes.y || (u.mode.y == 1 && facing < 0.15)) out.position = float4(0, 0, -10, 1);
        out.size = clamp(u.sizes.x / max(out.position.w, 0.01), 1.0, 40.0);
        float light = 0.45 + 0.55 * abs(facing);
        if (u.mode.x == 0) out.colour = float3(v[i].colour.rgb) / 255.0;
        else if (u.mode.x == 1) out.colour = ramp((p.y - u.sizes.z) / max(0.1, u.sizes.w - u.sizes.z)) * light;
        else {
            // Light from above on one side, so that walls, floor and furniture differ.
            float side = known ? dot(normalize(n), normalize(float3(0.4, 0.8, 0.25))) : 0.0;
            out.colour = float3(0.86, 0.88, 0.92) * (0.30 + 0.35 * abs(facing) + 0.35 * max(0.0, side));
        }
        return out;
    }

    fragment float4 paint(Point in [[stage_in]], float2 at [[point_coord]]) {
        if (length_squared(at - 0.5) > 0.25) discard_fragment();
        return float4(in.colour, 1);
    }
    """
}
