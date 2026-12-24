import AVFoundation
import SwiftUI

/// What the live screen shows after each block of samples.
struct LiveUpdate: @unchecked Sendable {
    var pulse: LivePulse
    var image: CGImage?
    var track: [Double?]           // distance for every column of the image, oldest first
}

/// Runs the detector on its own queue, so the audio thread never waits for it.
final class LiveProcessor: @unchecked Sendable {
    static let columns = 500       // 20 s of chirps
    let ranges: [Double]
    private let queue = DispatchQueue(label: "sonar.live", qos: .userInitiated)
    private let handler: @MainActor (LiveUpdate) -> Void

    // Only used on `queue`.
    private var detector: LiveDetector
    private var ratios: [[Double]?] = []
    private var track: [Double?] = []
    private var log = "chirp,state,front_edge_m,alarm,distance_m\n"

    init(spec: WaveformSpec, celsius: Double, silence: Double, handler: @escaping @MainActor (LiveUpdate) -> Void) {
        detector = LiveDetector(spec: spec, soundSpeed: speedOfSound(celsius: celsius), silence: silence)
        ranges = detector.ranges
        self.handler = handler
    }

    func receive(_ samples: [Float], lost: Bool) {
        queue.async { [self] in
            if lost { detector.restart() }
            let pulses = detector.feed(samples)
            guard let last = pulses.last else { return }
            for p in pulses {
                ratios.append(p.ratio)
                track.append(p.distance)
                log += "\(p.index),\(p.state.rawValue),\(Self.text(p.edge)),\(p.alarm),\(Self.text(p.distance))\n"
            }
            let extra = ratios.count - Self.columns
            if extra > 0 { ratios.removeFirst(extra); track.removeFirst(extra) }
            let update = LiveUpdate(pulse: last, image: image(), track: track)
            Task { @MainActor in handler(update) }
        }
    }

    func learnAgain() { queue.async { [self] in detector.learnAgain() } }

    /// Every chirp of the session, to compare the phone with the Mac.
    func finishedLog() -> String { queue.sync { log } }

    private static func text(_ value: Double?) -> String { value.map { String(format: "%.4f", $0) } ?? "" }

    /// Range against time. Opacity shows the power over the learned level, 0 to 20 dB.
    private func image() -> CGImage? {
        let width = Self.columns, height = ranges.count
        var pixels = [UInt8](repeating: 0, count: 4 * width * height)
        let offset = width - ratios.count
        for (column, ratio) in ratios.enumerated() {
            guard let ratio else { continue }
            for (cell, value) in ratio.enumerated() {
                let opacity = min(1, max(0, 10 * log10(max(value, 1e-9)) / 20))
                let i = 4 * ((height - 1 - cell) * width + offset + column)   // far ranges on top
                pixels[i] = UInt8(37 * opacity)
                pixels[i + 1] = UInt8(125 * opacity)
                pixels[i + 2] = UInt8(224 * opacity)
                pixels[i + 3] = UInt8(255 * opacity)
            }
        }
        guard let data = CGDataProvider(data: Data(pixels) as CFData) else { return nil }
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 4 * width,
                       space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                       provider: data, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }
}

/// State of the live screen: countdown, learning, detection.
@MainActor
final class LiveModel: ObservableObject {
    enum Phase: Equatable { case idle, countdown(Int), running }

    @Published private(set) var phase = Phase.idle
    @Published private(set) var update: LiveUpdate?
    @Published private(set) var ranges: [Double] = []
    /// Seconds until the room is learned again, or nil.
    @Published private(set) var relearnIn: Int?
    @Published private(set) var message = ""
    @Published private(set) var quiet = false
    /// The last finished session, and whether its graphs are on the screen.
    @Published private(set) var result: WalkResult?
    @Published var showsResult = false
    @Published var startDelay = 10
    @Published var temperatureC = 20.0
    @Published var keepRecording = true

    static let maximumMinutes = 10
    private let recorder = SonarRecorder()
    private var processor: LiveProcessor?
    private var run: Task<Void, Never>?
    private var relearn: Task<Void, Never>?
    private var interrupted = false
    private var observers: [NSObjectProtocol] = []
    private let folder = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]

    init() {
        observers = AudioProblems.observe { [weak self] in
            guard let self, self.phase == .running else { return }
            self.interrupted = true
            self.run?.cancel()
        }
    }

    var isBusy: Bool { phase != .idle }

    func startOrStop() {
        if isBusy { run?.cancel() } else { run = Task { await session() } }
    }

    /// Waits for `startDelay`, so the user can step back first.
    func learnAgain() {
        relearn?.cancel()
        relearn = Task {
            defer { relearnIn = nil }
            do {
                for second in stride(from: startDelay, to: 0, by: -1) {
                    relearnIn = second
                    try await Task.sleep(for: .seconds(1))
                }
                processor?.learnAgain()
            } catch {}
        }
    }

    private func session() async {
        message = ""
        interrupted = false
        update = nil
        UIApplication.shared.isIdleTimerDisabled = true
        defer {
            UIApplication.shared.isIdleTimerDisabled = false
            relearn?.cancel()
            processor = nil
            quiet = false
            phase = .idle
        }
        var settings = RecordingSettings()
        settings.seconds = Double(60 * Self.maximumMinutes)
        settings.temperatureC = temperatureC
        settings.notes = "Live session"
        do {
            #if DEBUG
            // For the simulator: launch with "-replay file.wav" to use a recording as microphone.
            if let path = UserDefaults.standard.string(forKey: "replay") {
                return try await replay(URL(fileURLWithPath: path), settings)
            }
            #endif
            guard await SonarRecorder.requestPermission() else { throw RecorderError.microphoneDenied }
            for second in stride(from: startDelay, to: 0, by: -1) {
                phase = .countdown(second)
                try await Task.sleep(for: .seconds(1))
            }
            let processor = makeProcessor(settings)
            let metadata = try recorder.start(settings, folder: folder) { processor.receive($0, lost: $1) }
            phase = .running
            quiet = metadata.outputVolume < 0.95
            try? await Task.sleep(for: .seconds(metadata.leadIn + settings.seconds))
            let result = try recorder.stop(metadata, early: Task.isCancelled)
            let log = processor.finishedLog()
            try finish(result, log: log)
            await show(log, period: settings.waveform.period)
        } catch is CancellationError {
            message = ""
        } catch {
            message = error.localizedDescription
        }
    }

    private func makeProcessor(_ settings: RecordingSettings) -> LiveProcessor {
        let new = LiveProcessor(spec: settings.waveform, celsius: temperatureC,
                                silence: RecordingSettings.leadIn + 0.5) { [weak self] in self?.update = $0 }
        processor = new
        ranges = new.ranges
        return new
    }

    /// The calculation takes a moment for long sessions, so it runs outside the main thread.
    private func show(_ log: String, period: Double) async {
        result = await Task.detached { WalkResult(log: log, period: period) }.value
        showsResult = true
    }

    private func finish(_ metadata: RecordingMetadata, log: String) throws {
        if interrupted { message = "Stopped: iOS interrupted the sound." }
        let wav = folder.appendingPathComponent(metadata.audioFile)
        if keepRecording {
            try metadata.save(in: folder)
            try log.write(to: wav.deletingPathExtension().appendingPathExtension("csv"), atomically: true, encoding: .utf8)
            if message.isEmpty { message = "Recording saved. You find it under Record." }
        } else {
            try FileManager.default.removeItem(at: wav)
        }
    }

    #if DEBUG
    private func replay(_ url: URL, _ settings: RecordingSettings) async throws {
        let file = try AVAudioFile(forReading: url)
        let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))!
        try file.read(into: buffer)
        let all = Array(UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength)))
        let processor = makeProcessor(settings)
        phase = .running
        for start in stride(from: 0, to: all.count, by: 4800) {
            processor.receive(Array(all[start..<min(start + 4800, all.count)]), lost: false)
            do { try await Task.sleep(for: .milliseconds(100)) } catch { break }
        }
        await show(processor.finishedLog(), period: settings.waveform.period)
    }
    #endif
}
