import AVFoundation
import SwiftUI

/// Runs a room scan: finds the phone's position, records the sonar, and counts what is covered.
@MainActor
final class ScanModel: ObservableObject {
    enum Phase: Equatable { case idle, tracking, silence, scanning }

    struct Summary: Identifiable {
        let id = UUID()
        var rooms: [RoomCoverage]
        var seconds: Double
        var goodTracking: Double           // share of the scan, 0 to 1
        var gaps: Int
        var name: String
    }

    @Published private(set) var phase = Phase.idle
    @Published private(set) var rooms: [RoomCoverage] = [RoomCoverage()]
    @Published private(set) var place = Place()
    @Published private(set) var elevation = 0.0
    @Published private(set) var trackingAdvice: String?
    @Published private(set) var tooFast = false
    @Published private(set) var quiet = false
    @Published private(set) var message = ""
    @Published var summary: Summary?
    @Published var temperatureC = 20.0

    /// The phone in the frame of the current room, see `RoomCoverage`.
    struct Place: Sendable {
        var heading = 0.0, elevation = 0.0, right = 0.0, forward = 0.0, up = 0.0
    }
    var room: RoomCoverage { rooms[rooms.count - 1] }
    var advice: RoomCoverage.Advice {
        room.advice(heading: place.heading, elevation: place.elevation, right: place.right, forward: place.forward, up: place.up)
    }

    static let maximumSeconds = 600.0
    private let recorder = SonarRecorder()
    private let tracker = PhoneTracker()
    private let log = PoseLog()
    private var run: Task<Void, Never>?
    private var last: PhonePose?
    private var start: PhonePose?, roomOrigin = SIMD3<Float>.zero
    private var good = 0, frames = 0
    private var interrupted = false
    private var observers: [NSObjectProtocol] = []
    private let folder = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]

    init() {
        observers = AudioProblems.observe { [weak self] in
            guard let self, self.phase == .silence || self.phase == .scanning else { return }
            self.interrupted = true
            self.run?.cancel()
        }
    }

    var hasStart: Bool { start != nil }
    var isBusy: Bool { phase != .idle }
    /// The bottom edge points away from the user, so the screen is upside down for them.
    var isFlipped: Bool { isBusy && place.elevation > -35 }

    func startOrStop() {
        if isBusy { run?.cancel() } else { run = Task { await scan() } }
    }

    private func scan() async {
        message = ""
        rooms = [RoomCoverage()]
        place = Place()
        last = nil
        start = nil
        good = 0; frames = 0
        interrupted = false
        log.clear()
        UIApplication.shared.isIdleTimerDisabled = true
        defer {
            tracker.stop()
            UIApplication.shared.isIdleTimerDisabled = false
            trackingAdvice = nil
            quiet = false
            tooFast = false
            phase = .idle
        }
        do {
            guard PhoneTracker.isSupported else { throw ScanError.noTracking }
            guard await SonarRecorder.requestPermission() else { throw RecorderError.microphoneDenied }
            guard await AVCaptureDevice.requestAccess(for: .video) else { throw ScanError.cameraDenied }
            phase = .tracking
            let log = log
            tracker.start { [weak self] pose, advice in
                log.add(pose)
                Task { @MainActor in self?.receive(pose, advice) }
            }
            // Wait until the position has been good for one second.
            var steady = 0
            while steady < 10 {
                try await Task.sleep(for: .milliseconds(100))
                steady = last?.good == true ? steady + 1 : 0
            }
            var settings = RecordingSettings()
            settings.seconds = Self.maximumSeconds
            settings.temperatureC = temperatureC
            settings.notes = "Room scan"
            #if DEBUG
            if UserDefaults.standard.bool(forKey: "fakeScan") { settings.amplitude = 0.01 }   // quiet in the simulator
            #endif
            log.clear()
            let metadata = try recorder.start(settings, folder: folder)
            quiet = metadata.outputVolume < 0.95
            phase = .silence
            let began = ContinuousClock.now
            do {
                try await Task.sleep(for: .seconds(metadata.leadIn + 0.5))
                phase = .scanning
                // The user decides when all rooms are done.
                while ContinuousClock.now - began < .seconds(Self.maximumSeconds) {
                    try await Task.sleep(for: .milliseconds(100))
                }
            } catch {}                     // Finish was pressed
            let seconds = ContinuousClock.now - began
            let result = try recorder.stop(metadata, early: true)
            try result.save(in: folder)
            let name = (result.audioFile as NSString).deletingPathExtension
            try log.text().write(to: folder.appendingPathComponent(name + "_poses.csv"), atomically: true, encoding: .utf8)
            if interrupted { message = "Stopped: iOS interrupted the sound." }
            summary = Summary(rooms: rooms, seconds: Double(seconds.components.seconds),
                              goodTracking: frames == 0 ? 0 : Double(good) / Double(frames), gaps: result.gapCount, name: name)
        } catch is CancellationError {
            message = "Cancelled before the sonar started."
        } catch {
            message = error.localizedDescription
        }
    }

    private func receive(_ pose: PhonePose, _ advice: String?) {
        guard isBusy else { return }
        let previous = last
        last = pose
        trackingAdvice = advice
        // ARKit may move its frame shortly after the start. In the first real scan it turned by 104 degrees, 0.1 s
        // after the dial had fixed its start. So wait until the position has been free of jumps for a second.
        if let previous, pose.time > previous.time {
            let step = pose.camera - previous.camera
            if Double((step * step).sum().squareRoot()) / (pose.time - previous.time) > Self.fastestHand { lastJump = pose.time }
            if let start, lastJump == pose.time, pose.time - start.time < 10 {
                self.start = nil
                rooms = [RoomCoverage()]
            }
        }
        if start == nil, phase == .scanning, pose.good, pose.time - lastJump > 1 {
            start = pose
            roomOrigin = pose.camera
        }
        place = locate(pose)
        guard phase == .scanning, start != nil, let previous else { return }
        let dt = pose.time - previous.time
        guard dt > 0, dt < 0.2 else { return }
        frames += 1
        if pose.good { good += 1 }
        let cosine = Double((pose.bottom * previous.bottom).sum())
        let speed = acos(min(1, max(-1, cosine))) * 180 / .pi / dt
        // Smoothed over about 0.3 s, so a small tremble does not count as fast.
        smoothSpeed += (speed - smoothSpeed) * min(1, dt / 0.3)
        tooFast = smoothSpeed > RoomCoverage.fastest
        if pose.good && !tooFast {
            rooms[rooms.count - 1].add(dt, heading: place.heading, elevation: place.elevation, right: place.right,
                                       forward: place.forward, up: place.up)
        }
    }
    private var smoothSpeed = 0.0
    private var lastJump = 0.0                         // s, system clock
    private static let fastestHand = 3.0               // m/s: a larger step is a correction by ARKit

    /// All rooms share the direction of the first wall. Only the origin moves to the new room.
    private func locate(_ pose: PhonePose) -> Place {
        guard let start else { return Place(elevation: pose.elevation) }
        let a = start.azimuth * .pi / 180, move = pose.camera - roomOrigin
        let x = Double(move.x), z = Double(move.z)
        return Place(heading: pose.azimuth - start.azimuth, elevation: pose.elevation, right: x * cos(a) + z * sin(a),
                     forward: x * sin(a) - z * cos(a), up: Double(pose.camera.y - start.camera.y))
    }

    func nextRoom() {
        guard phase == .scanning, start != nil, let last else { return }
        roomOrigin = last.camera
        rooms.append(RoomCoverage())
        place = locate(last)
    }

    enum ScanError: LocalizedError {
        case noTracking, cameraDenied
        var errorDescription: String? {
            switch self {
            case .noTracking: return "This device cannot track its position."
            case .cameraDenied:
                return "Camera access is off. Turn it on in Settings > Privacy & Security > Camera."
            }
        }
    }
}

/// Collects poses on the tracking queue.
private final class PoseLog: @unchecked Sendable {
    private let lock = NSLock()
    private var poses: [PhonePose] = []
    func add(_ pose: PhonePose) { lock.withLock { poses.append(pose) } }
    func clear() { lock.withLock { poses.removeAll() } }
    func text() -> String { lock.withLock { PhonePose.csvHeader + poses.map(\.csv).joined() } }
}
