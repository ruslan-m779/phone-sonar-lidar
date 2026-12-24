import ARKit

/// Position and orientation of the phone at one camera frame.
///
/// World frame of ARKit: y up, origin where tracking started, metres. `time` is the system clock in
/// seconds, the same clock that stamps the microphone samples.
struct PhonePose: Sendable {
    var time: Double
    var camera: SIMD3<Float>               // position of the rear camera
    var bottom: SIMD3<Float>               // unit vector out of the bottom edge: the sonar's direction
    var side: SIMD3<Float>                 // unit vector out of the right edge, seen from the front
    var good: Bool                         // tracking is normal

    var elevation: Double { asin(Double(min(1, max(-1, bottom.y)))) * 180 / .pi }
    /// Clockwise from above, relative to where the phone was when tracking started.
    var azimuth: Double {
        let a = atan2(Double(bottom.x), Double(-bottom.z)) * 180 / .pi
        return a < 0 ? a + 360 : a
    }

    static let csvHeader = "time_s,x,y,z,bottom_x,bottom_y,bottom_z,side_x,side_y,side_z,good\n"
    var csv: String {
        let numbers = [camera.x, camera.y, camera.z, bottom.x, bottom.y, bottom.z, side.x, side.y, side.z]
        return String(format: "%.6f,", time) + numbers.map { String(format: "%.6f", $0) }.joined(separator: ",")
            + (good ? ",1\n" : ",0\n")
    }
}

/// Follows the phone with its rear camera and motion sensors (ARKit). No picture is stored.
final class PhoneTracker: NSObject, ARSessionDelegate, @unchecked Sendable {
    private let session = ARSession()
    private let queue = DispatchQueue(label: "sonar.poses", qos: .userInitiated)
    private var handler: (@Sendable (PhonePose, String?) -> Void)?
    #if DEBUG
    private var fake: DispatchSourceTimer?
    #endif

    static var isSupported: Bool {
        #if DEBUG
        if fakeScan { return true }
        #endif
        return ARWorldTrackingConfiguration.isSupported
    }

    /// handler: called about 60 times per second on a private queue, with advice if tracking is poor.
    func start(_ handler: @escaping @Sendable (PhonePose, String?) -> Void) {
        #if DEBUG
        if Self.fakeScan { return startFake(handler) }
        #endif
        queue.sync { self.handler = handler }
        session.delegate = self
        session.delegateQueue = queue
        let configuration = ARWorldTrackingConfiguration()
        configuration.worldAlignment = .gravity          // y is exactly vertical
        session.run(configuration, options: [.resetTracking, .removeExistingAnchors])
    }

    func stop() {
        session.pause()
        queue.sync { handler = nil }
        #if DEBUG
        fake?.cancel()
        fake = nil
        #endif
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        // ARKit: the camera's x axis runs along the phone towards the bottom edge.
        let m = frame.camera.transform
        var advice: String?
        switch frame.camera.trackingState {
        case .normal: break
        case .notAvailable: advice = "Camera tracking is not available"
        case .limited(.excessiveMotion): advice = "Move more slowly"
        case .limited(.insufficientFeatures): advice = "The camera sees too little: more light, or aim at something with a pattern"
        case .limited: advice = "Move the phone a little from side to side"
        }
        let xyz = { (v: SIMD4<Float>) in SIMD3(v.x, v.y, v.z) }
        handler?(PhonePose(time: frame.timestamp, camera: xyz(m.columns.3), bottom: xyz(m.columns.0),
                           side: xyz(m.columns.1), good: advice == nil), advice)
    }

    #if DEBUG
    /// For the simulator, which has no camera: launch with "-fakeScan YES" for an ideal scan.
    private static var fakeScan: Bool { UserDefaults.standard.bool(forKey: "fakeScan") }

    private func startFake(_ handler: @escaping @Sendable (PhonePose, String?) -> Void) {
        let timer = DispatchSource.makeTimerSource(queue: queue)
        let begin = ProcessInfo.processInfo.systemUptime
        timer.schedule(deadline: .now(), repeating: .milliseconds(16))
        timer.setEventHandler {
            let now = ProcessInfo.processInfo.systemUptime, t = now - begin - 6
            // Around a room of 3.4 x 2.6 m, back to the wall, hand up and down. Then ceiling and floor.
            let corners: [SIMD2<Double>] = [[0, 0], [2.4, 0], [2.4, 1.6], [0, 1.6], [0, 0]]       // right, forward
            let speed = 0.3, corner = 3.0
            var left = max(0, t), heading = 0.0, elevation = 0.0, place = corners[0], up = 0.0
            var walking = t >= 0
            for k in 0..<4 where walking {
                let way = corners[k + 1] - corners[k], long = (way * way).sum().squareRoot() / speed
                heading = -90 * Double(k)
                if left < long { place = corners[k] + way * (left / long); walking = false; break }
                left -= long
                place = corners[k + 1]
                if left < corner { heading -= 90 * left / corner; walking = false; break }
                left -= corner
            }
            if t >= 0 { up = 0.6 * sin(2 * .pi * t / 4) }
            if walking {
                let s = min(1, left.truncatingRemainder(dividingBy: 10) / 10)
                place = [2.4 * s, 0.8 + 0.8 * sin(2 * .pi * 3 * s)]
                elevation = left < 10 ? 80 : -80
                heading = 0
                up = 0
            }
            let a = heading * .pi / 180, e = elevation * .pi / 180
            let d = SIMD3<Float>(Float(cos(e) * sin(a)), Float(sin(e)), Float(-cos(e) * cos(a)))
            let side = SIMD3<Float>(Float(-cos(a)), 0, Float(-sin(a)))
            let camera = SIMD3<Float>(Float(place.x), Float(up), Float(-place.y))
            handler(PhonePose(time: now, camera: camera, bottom: d, side: side, good: true), nil)
        }
        timer.resume()
        fake = timer
    }
    #endif
}
