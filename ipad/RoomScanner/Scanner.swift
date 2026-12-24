import ARKit
import simd

/// Result of a scan, before it is saved.
struct ScanResult: Sendable {
    var points: [CloudPoint]
    var info: ScanInfo
    var poses: String                      // CSV
}

/// Stored next to the cloud as JSON.
struct ScanInfo: Codable, Sendable {
    var startedAt: Date
    var seconds: Double
    var pointCount: Int
    var voxelSize: Double                  // m
    var depthImages: Int
    var trackingLosses: Int                // how often ARKit lost the position
    var positionJumps: Int                 // sudden corrections of the position by ARKit
    var device: String
    var system: String
    var simulated: Bool
    var repair: Repair.Report?             // how the positions were improved afterwards. nil: not tried
}

/// What the screen needs to know during a scan.
struct ScanStatus: Sendable {
    var seconds = 0.0
    var advice: String?                    // what the user should change
    var hasStarted = false                 // the position is stable and depth is being collected
    var losses = 0, jumps = 0
    var canRepair = false                  // the depth images are kept until the end
    var points = 0
}

/// Part of the cloud for the small picture during the scan.
struct ScanPreview: Sendable {
    var points: [CloudPoint]
    var size: Float                        // m, larger if points were left out
}

/// Collects depth images into a `VoxelMap`. All work happens on a private queue.
final class Scanner: NSObject, ARSessionDelegate, @unchecked Sendable {
    let session = ARSession()
    private let queue = DispatchQueue(label: "scanner", qos: .userInitiated)
    private var map = VoxelMap(size: 0.01)
    private var poses = "", status = ScanStatus()
    private var began: Double?, startedAt = Date()
    private var last: (time: Double, pose: simd_float4x4, good: Bool)?
    private var lastDepth = 0.0, lastPreview = 0.0, lastStatus = 0.0, lastJump = 0.0, first = 0.0        // s, system clock
    private var store: FrameStore?         // all depth images, for `Repair`
    private var piece = 0, jump = matrix_identity_float4x4, jumpBegan = 0.0
    private var recent: [(time: Double, pose: simd_float4x4)] = []         // the last 0.1 s
    private var beforeJump: [(time: Double, pose: simd_float4x4)] = []
    private var report: (@Sendable (ScanStatus) -> Void)?, preview: (@Sendable (ScanPreview) -> Void)?

    static let depthInterval = 0.1         // s between two depth images that are used
    static let fastestTurn: Float = 1.0    // rad/s: faster images are blurred and not used
    static let fastestHand: Float = 3.0    // m/s: a larger step is a correction by ARKit, not a movement

    static var isSupported: Bool {
        #if DEBUG
        if isFake { return true }
        #endif
        return ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
    }

    static var configuration: ARWorldTrackingConfiguration {
        let c = ARWorldTrackingConfiguration()
        c.worldAlignment = .gravity                                  // y is exactly vertical
        c.frameSemantics = .sceneDepth
        if ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh) { c.sceneReconstruction = .mesh }     // the overlay
        c.environmentTexturing = .none
        return c
    }

    /// report: about 5 times per second. preview: the cloud so far, every 2 s.
    func start(voxelSize: Float, report: @escaping @Sendable (ScanStatus) -> Void, preview: @escaping @Sendable (ScanPreview) -> Void) {
        queue.sync {
            map = VoxelMap(size: voxelSize)
            poses = "time_s,x,y,z,qx,qy,qz,qw,good\n"
            status = ScanStatus()
            began = nil; last = nil
            recent = []; beforeJump = []; jumpBegan = 0
            newStore()
            lastDepth = 0; lastPreview = 0; lastStatus = 0; lastJump = 0
            startedAt = Date()
            self.report = report
            self.preview = preview
        }
        #if DEBUG
        if Self.isFake { return startFake() }
        #endif
        session.delegate = self
        session.delegateQueue = queue
        session.run(Self.configuration, options: [.resetTracking, .removeExistingAnchors, .resetSceneReconstruction])
    }

    /// Stops and returns the cloud, or nil if nothing was collected. progress: 0 to 1, only while the cloud is built again.
    func finish(progress: @escaping @Sendable (Double) -> Void) async -> ScanResult? {
        stop()
        return await withCheckedContinuation { done in
            queue.async { [self] in
                var points = map.points(), repair: Repair.Report?
                if let store {
                    store.close()
                    if !store.failed, let (poses, report) = Repair.run(store) {
                        repair = report
                        if let poses {
                            let size = map.size
                            map = VoxelMap(size: size)               // frees the memory first
                            for i in poses.indices {
                                autoreleasepool {
                                    var f = store.frame(i)
                                    f.pose = poses[i]
                                    map.add(f)
                                }
                                if i % 20 == 0 { progress(Double(i) / Double(poses.count)) }
                            }
                            points = map.points()
                        }
                    }
                    store.delete()
                    self.store = nil
                }
                let info = ScanInfo(startedAt: startedAt, seconds: status.seconds, pointCount: points.count, voxelSize: Double(map.size),
                                    depthImages: Int(map.frameCount), trackingLosses: status.losses, positionJumps: status.jumps,
                                    device: Self.model, system: ProcessInfo.processInfo.operatingSystemVersionString, simulated: Self.isFake, repair: repair)
                let result = points.isEmpty ? nil : ScanResult(points: points, info: info, poses: poses)
                map = VoxelMap(size: map.size)                       // frees the memory
                done.resume(returning: result)
            }
        }
    }

    func cancel() {
        stop()
        queue.async { [self] in
            store?.delete()
            store = nil
        }
    }

    private func stop() {
        session.pause()
        queue.sync {
            report = nil
            preview = nil
            #if DEBUG
            fake?.cancel()
            fake = nil
            #endif
        }
    }

    // MARK: - ARKit

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        var advice: String?
        switch frame.camera.trackingState {
        case .normal: break
        case .notAvailable: advice = "Position tracking is not available"
        case .limited(.excessiveMotion): advice = "Move more slowly"
        case .limited(.insufficientFeatures): advice = "Too little to see: more light, or point at something with a pattern"
        case .limited(.relocalizing): advice = "Position lost: point at a place you have already scanned"
        case .limited: advice = "Move the iPad a little from side to side"
        }
        receive(time: frame.timestamp, pose: frame.camera.transform, trackingAdvice: advice) { Self.depthFrame(frame) }
    }

    /// Copies the depth image, with the colour of the camera picture at every depth pixel.
    private static func depthFrame(_ frame: ARFrame) -> DepthFrame? {
        guard let scene = frame.sceneDepth, let sure = scene.confidenceMap else { return nil }
        let depth = scene.depthMap, picture = frame.capturedImage
        for b in [depth, sure, picture] { CVPixelBufferLockBaseAddress(b, .readOnly) }
        defer { for b in [depth, sure, picture] { CVPixelBufferUnlockBaseAddress(b, .readOnly) } }
        guard CVPixelBufferGetPixelFormatType(depth) == kCVPixelFormatType_DepthFloat32, CVPixelBufferGetPlaneCount(picture) == 2,
              let d = CVPixelBufferGetBaseAddress(depth), let s = CVPixelBufferGetBaseAddress(sure),
              let light = CVPixelBufferGetBaseAddressOfPlane(picture, 0), let tint = CVPixelBufferGetBaseAddressOfPlane(picture, 1) else { return nil }
        let w = CVPixelBufferGetWidth(depth), h = CVPixelBufferGetHeight(depth)
        let W = CVPixelBufferGetWidth(picture), H = CVPixelBufferGetHeight(picture)
        let dRow = CVPixelBufferGetBytesPerRow(depth), sRow = CVPixelBufferGetBytesPerRow(sure)
        let lightRow = CVPixelBufferGetBytesPerRowOfPlane(picture, 0), tintRow = CVPixelBufferGetBytesPerRowOfPlane(picture, 1)
        // The camera matrix belongs to the full picture. Both images show the same view.
        let k = frame.camera.intrinsics, size = frame.camera.imageResolution
        let sx = Float(w) / Float(size.width), sy = Float(h) / Float(size.height)
        var f = DepthFrame(width: w, height: h, depth: .init(repeating: 0, count: w * h), confidence: .init(repeating: 0, count: w * h),
                           colour: .init(repeating: .zero, count: w * h), focal: [k[0][0] * sx, k[1][1] * sy],
                           centre: [(k[2][0] + 0.5) * sx - 0.5, (k[2][1] + 0.5) * sy - 0.5], pose: frame.camera.transform)
        for v in 0..<h {
            let dLine = (d + v * dRow).assumingMemoryBound(to: Float32.self), sLine = (s + v * sRow).assumingMemoryBound(to: UInt8.self)
            let y = min(H - 1, (2 * v + 1) * H / (2 * h))
            let lightLine = (light + y * lightRow).assumingMemoryBound(to: UInt8.self)
            let tintLine = (tint + (y / 2) * tintRow).assumingMemoryBound(to: UInt8.self)
            for u in 0..<w {
                let i = v * w + u, x = min(W - 1, (2 * u + 1) * W / (2 * w))
                f.depth[i] = dLine[u]
                f.confidence[i] = sLine[u]
                // YCbCr (BT.601, full range) to RGB.
                let Y = Float(lightLine[x]), cb = Float(tintLine[x / 2 * 2]) - 128, cr = Float(tintLine[x / 2 * 2 + 1]) - 128
                let rgb = simd_clamp(SIMD3(Y + 1.402 * cr, Y - 0.344 * cb - 0.714 * cr, Y + 1.772 * cb), .zero, SIMD3(repeating: 255))
                f.colour[i] = SIMD3(UInt8(rgb.x), UInt8(rgb.y), UInt8(rgb.z))
            }
        }
        return f
    }

    // MARK: - Every camera image

    private func receive(time: Double, pose: simd_float4x4, trackingAdvice: String?, depth: () -> DepthFrame?) {
        guard report != nil else { return }
        let good = trackingAdvice == nil
        var turning: Float = 0
        if last == nil { first = time }
        if let last, time > last.time {
            let dt = Float(time - last.time)
            if simd_length(pose.columns.3 - last.pose.columns.3) / dt > Self.fastestHand {
                if time - lastJump > 0.5 {           // a correction can last several images: count it once
                    beforeJump = recent
                    jumpBegan = time
                    if began != nil { status.jumps += 1; piece += 1 }
                }
                lastJump = time
                // ARKit may still move its frame shortly after the start, as in the first scan with the iPhone.
                if let start = began, time - start < 5 { restart() }
            }
            turning = abs((simd_quatf(last.pose).inverse * simd_quatf(pose)).angle)
            turning = min(turning, 2 * .pi - turning) / dt
            if last.good && !good && began != nil { status.losses += 1 }
        }
        last = (time, pose, good)
        if jumpBegan > 0, time - jumpBegan < 0.1, let was = beforeJump.last {
            jump = pose * Self.continued(beforeJump, to: min(time, was.time + 0.12)).inverse
        }
        recent.append((time, pose))
        recent.removeAll { time - $0.time > 0.1 }
        // Collect only after a second without jumps.
        if began == nil, good, time - max(lastJump, first) > 1 { began = time }
        if let began {
            status.hasStarted = true
            status.seconds = time - began
            let q = simd_quatf(pose), p = pose.columns.3
            poses += String(format: "%.4f,%.4f,%.4f,%.4f,%.5f,%.5f,%.5f,%.5f,%d\n", time, p.x, p.y, p.z, q.imag.x, q.imag.y, q.imag.z, q.real, good ? 1 : 0)
            if good, turning < Self.fastestTurn, time - lastJump > 0.5 || lastJump == 0, time - lastDepth >= Self.depthInterval, let image = depth() {
                lastDepth = time
                map.add(image)
                store?.add(image, time: time, piece: piece, jump: jump)
                status.canRepair = store?.failed == false
            }
            if time - lastPreview > 2 {
                lastPreview = time
                let all = map.points(neighbours: 0), step = max(1, all.count / 150_000)
                status.points = all.count
                preview?(ScanPreview(points: stride(from: 0, to: all.count, by: step).map { all[$0] },
                                     size: map.size * Float(step).squareRoot()))
            }
        }
        if time - lastStatus > 0.2 {
            lastStatus = time
            status.advice = trackingAdvice ?? (turning > Self.fastestTurn ? "Turn more slowly" : nil)
            report?(status)
        }
    }

    /// The pose if the movement goes on as in the last images. Used to separate a jump from the movement of the hand.
    private static func continued(_ p: [(time: Double, pose: simd_float4x4)], to time: Double) -> simd_float4x4 {
        guard let a = p.first, let b = p.last, b.time > a.time else { return p.last!.pose }
        let x = Float((time - b.time) / (b.time - a.time)), qa = simd_quatf(a.pose), qb = simd_quatf(b.pose)
        var turn = qb * qa.inverse
        if turn.real < 0 { turn = simd_quatf(vector: -turn.vector) }
        let more = turn.angle > 1e-5 ? simd_quatf(angle: x * turn.angle, axis: turn.axis) : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        var m = simd_float4x4(more * qb)
        m.columns.3 = b.pose.columns.3 + x * (b.pose.columns.3 - a.pose.columns.3)
        return m
    }

    /// Empty file for the depth images. Without 3 GB of free space the scan works as before, but cannot be repaired.
    private func newStore() {
        store?.delete()
        store = nil
        piece = 0; jump = matrix_identity_float4x4
        let folder = FileManager.default.temporaryDirectory
        for old in (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? [] where old.pathExtension == "rsf" {
            try? FileManager.default.removeItem(at: old)             // left over from a crash
        }
        let free = try? folder.resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity
        if free ?? 0 > 3_000_000_000 { store = FrameStore(url: folder.appendingPathComponent(UUID().uuidString + ".rsf")) }
    }

    private func restart() {
        newStore()
        began = nil
        status = ScanStatus()
        map = VoxelMap(size: map.size)
        poses = "time_s,x,y,z,qx,qy,qz,qw,good\n"
    }

    private static var model: String {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
    }

    // MARK: - Simulator

    #if DEBUG
    /// For the simulator, which has no LiDAR: launch with "-fakeScan YES" to scan a computed room.
    static var isFake: Bool { UserDefaults.standard.bool(forKey: "fakeScan") }
    private var fake: DispatchSourceTimer?

    private func startFake() {
        let timer = DispatchSource.makeTimerSource(queue: queue), begin = ProcessInfo.processInfo.systemUptime
        var random = SystemRandomNumberGenerator()
        timer.schedule(deadline: .now(), repeating: .milliseconds(33))
        timer.setEventHandler { [weak self] in
            let t = ProcessInfo.processInfo.systemUptime, part = min(1, Float(t - begin) / 40), pose = SimulatedRoom.pose(part)
            // "-fakeDrift YES": the tracking reports wrong positions, and corrects itself after 30 s.
            let told = UserDefaults.standard.bool(forKey: "fakeDrift") ? SimulatedRoom.drift(part) * pose : pose
            self?.receive(time: t, pose: told, trackingAdvice: nil) {
                var f = SimulatedRoom.frame(pose: pose, noise: 0.005, random: &random)
                f.pose = told
                return f
            }
        }
        timer.resume()
        fake = timer
    }
    #else
    static let isFake = false
    #endif
}
