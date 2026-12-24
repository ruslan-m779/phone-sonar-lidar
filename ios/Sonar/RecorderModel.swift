import AVFoundation
import SwiftUI

/// Screen state. Runs one recording: countdown, record, save.
@MainActor
final class RecorderModel: ObservableObject {
    enum Phase: Equatable {
        case idle
        case countdown(Int)
        case recording(remaining: Int)
    }

    @Published var settings = RecordingSettings()
    @Published var startDelay = 10
    @Published private(set) var phase = Phase.idle
    @Published private(set) var level: Float = 0
    @Published private(set) var microphones: [String] = []
    @Published private(set) var recordings: [Recording] = []
    @Published private(set) var message = ""

    struct Recording: Identifiable {
        let json: URL
        let wav: URL
        var log: URL?               // only live sessions have one
        var poses: URL?             // only room scans have one
        var files: [URL] { [wav, json] + [log, poses].compactMap { $0 } }
        var id: URL { json }
    }

    private let recorder = SonarRecorder()
    private var run: Task<Void, Never>?
    private var interrupted = false
    private var observers: [NSObjectProtocol] = []

    /// Shown in the Files app under "On My iPhone > Sonar".
    private let folder = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]

    init() {
        microphones = SonarRecorder.microphoneNames()
        if !microphones.contains(settings.microphone), let first = microphones.first {
            settings.microphone = first
        }
        refresh()
        observers = AudioProblems.observe { [weak self] in self?.interrupt() }
    }

    var isBusy: Bool { phase != .idle }

    func startOrStop() {
        if isBusy {
            run?.cancel()
        } else {
            run = Task { await record() }
        }
    }

    func delete(at offsets: IndexSet) {
        for i in offsets {
            for file in recordings[i].files { try? FileManager.default.removeItem(at: file) }
        }
        refresh()
    }

    private func interrupt() {
        guard case .recording = phase else { return }
        interrupted = true
        run?.cancel()
    }

    private func record() async {
        interrupted = false
        message = ""
        UIApplication.shared.isIdleTimerDisabled = true   // a locked screen would stop the app
        defer {
            UIApplication.shared.isIdleTimerDisabled = false
            phase = .idle
            level = 0
            refresh()
        }
        do {
            guard await SonarRecorder.requestPermission() else { throw RecorderError.microphoneDenied }
            for second in stride(from: startDelay, to: 0, by: -1) {
                phase = .countdown(second)
                try await Task.sleep(for: .seconds(1))
            }
            let metadata = try recorder.start(settings, folder: folder)
            let spec = metadata.waveform
            // One extra second so the last echoes are captured despite playback latency.
            let total = metadata.leadIn + Double(spec.repeats) * spec.period + 1
            let end = ContinuousClock.now + .seconds(total)
            var cancelled = false
            while ContinuousClock.now < end {
                let left = ContinuousClock.now.duration(to: end).components.seconds
                phase = .recording(remaining: Int(left) + 1)
                level = recorder.takePeak()
                do { try await Task.sleep(for: .milliseconds(100)) } catch { cancelled = true; break }
            }
            let result = try recorder.stop(metadata, early: cancelled)
            try result.save(in: folder)
            message = summary(result)
        } catch is CancellationError {
            message = "Cancelled before recording."
        } catch {
            message = error.localizedDescription
        }
    }

    private func summary(_ m: RecordingMetadata) -> String {
        var problems: [String] = []
        if interrupted { problems.append("interrupted by iOS") } else if m.stoppedEarly { problems.append("stopped early") }
        if m.gapCount > 0 { problems.append("\(m.gapCount) gaps") }
        if m.clippedSamples > 0 { problems.append("\(m.clippedSamples) clipped samples: lower the volume") }
        return problems.isEmpty ? "Saved, no problems detected." : "Saved with problems: " + problems.joined(separator: ", ")
    }

    func refresh() {
        let files = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        recordings = files.filter { $0.pathExtension == "json" }
            .sorted { $0.lastPathComponent > $1.lastPathComponent }
            .map { json in
                let name = json.deletingPathExtension()
                let existing = { (ending: String) in
                    files.first { $0.lastPathComponent == name.lastPathComponent + ending }
                }
                return Recording(json: json, wav: name.appendingPathExtension("wav"),
                                 log: existing(".csv"), poses: existing("_poses.csv"))
            }
    }
}

/// A phone call, or plugging in headphones, makes a recording unusable.
enum AudioProblems {
    static func observe(_ handler: @escaping @MainActor () -> Void) -> [NSObjectProtocol] {
        [AVAudioSession.interruptionNotification, AVAudioSession.routeChangeNotification].map { name in
            NotificationCenter.default.addObserver(forName: name, object: nil, queue: .main) { note in
                let reason = note.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt
                let deviceChanged = reason == AVAudioSession.RouteChangeReason.newDeviceAvailable.rawValue
                    || reason == AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue
                let isInterruption = note.name == AVAudioSession.interruptionNotification
                guard isInterruption || deviceChanged else { return }
                Task { @MainActor in handler() }
            }
        }
    }
}
