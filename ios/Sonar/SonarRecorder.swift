import AVFoundation

/// Settings the user chooses before a recording.
struct RecordingSettings: Sendable {
    enum Mode: String, CaseIterable, Sendable { case sweep, pulses }
    enum Speaker: String, CaseIterable, Sendable { case both, left, right }

    var mode = Mode.pulses
    // Band, speaker and amplitude chosen from measurements: lab report, entries 5 to 8.
    var f0 = 7_000.0
    var f1 = 12_000.0
    var seconds = 60.0
    var amplitude = 0.9
    var speaker = Speaker.left
    var microphone = "Bottom"
    var temperatureC = 20.0
    var notes = ""

    static let sampleRate = 48_000.0
    static let leadIn = 3.0

    var waveform: WaveformSpec {
        switch mode {
        case .sweep:
            // Step 2: five slow sweeps over almost the whole band.
            return WaveformSpec(sampleRate: Self.sampleRate, f0: 1_000, f1: 23_500,
                                chirpDuration: 4, period: 5, taper: 0.01,
                                amplitude: amplitude, repeats: 5)
        case .pulses:
            // Sonar mode: 10 ms chirps, 25 per second.
            return WaveformSpec(sampleRate: Self.sampleRate, f0: f0, f1: f1,
                                chirpDuration: 0.010, period: 0.040, taper: 0.5,
                                amplitude: amplitude, repeats: max(1, Int(seconds)) * 25)
        }
    }
}

enum RecorderError: LocalizedError {
    case microphoneDenied, noBuiltInMicrophone, wrongSampleRate(Double), notSpeaker(String), badBand

    var errorDescription: String? {
        switch self {
        case .microphoneDenied:
            return "Microphone access is off. Turn it on in Settings > Privacy & Security > Microphone."
        case .noBuiltInMicrophone:
            return "The built-in microphone is not available."
        case .wrongSampleRate(let rate):
            return "The audio hardware runs at \(Int(rate)) Hz instead of 48000 Hz. Disconnect other audio devices."
        case .notSpeaker(let route):
            return "Sound would go to \(route). Disconnect headphones and other audio devices."
        case .badBand:
            return "Use frequencies between 100 and 23900 Hz, with the start below the end."
        }
    }
}

/// Plays the waveform and records the microphone at the same time.
///
/// Playback and recording share one audio engine, and therefore one hardware clock.
/// That keeps the spacing of received chirps constant, which all later processing needs.
///
/// Deliberately not tied to the main actor: the microphone callback runs on an
/// audio thread. Values shared with that thread are protected by `lock`.
final class SonarRecorder: @unchecked Sendable {
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let lock = NSLock()

    // Protected by `lock`.
    private var file: AVAudioFile?
    private var nextSampleTime: AVAudioFramePosition?
    private var frames: Int64 = 0
    private var gaps = 0
    private var clipped = 0
    private var peak: Float = 0
    private var writeError: Error?
    private var clockStart: Double?, clockEnd: Double?      // system clock, s
    private var listener: (@Sendable ([Float], Bool) -> Void)?

    init() {
        engine.attach(player)
    }

    static func requestPermission() async -> Bool {
        await AVAudioApplication.requestRecordPermission()
    }

    /// Names of the built-in microphones, e.g. Bottom, Front, Back.
    static func microphoneNames() -> [String] {
        let session = AVAudioSession.sharedInstance()
        try? session.setCategory(.playAndRecord, mode: .measurement, options: [.defaultToSpeaker])
        let builtIn = session.availableInputs?.first { $0.portType == .builtInMic }
        return builtIn?.dataSources?.map(\.dataSourceName) ?? []
    }

    /// Starts recording, then playback. Returns the metadata known at this point.
    /// listener: receives every block of samples, and whether samples were lost before it.
    func start(_ settings: RecordingSettings, folder: URL,
               listener: (@Sendable ([Float], Bool) -> Void)? = nil) throws -> RecordingMetadata {
        let spec = settings.waveform
        guard spec.f0 >= 100, spec.f1 <= 23_900, spec.f0 < spec.f1 else { throw RecorderError.badBand }

        let session = AVAudioSession.sharedInstance()
        // `.measurement` asks iOS to minimise its own processing (gain control, equaliser).
        try session.setCategory(.playAndRecord, mode: .measurement, options: [.defaultToSpeaker])
        try session.setPreferredSampleRate(spec.sampleRate)
        try session.setActive(true)
        guard let input = session.availableInputs?.first(where: { $0.portType == .builtInMic }) else {
            throw RecorderError.noBuiltInMicrophone
        }
        try session.setPreferredInput(input)
        if let source = input.dataSources?.first(where: { $0.dataSourceName == settings.microphone }) {
            // Omnidirectional uses a single capsule; other patterns mix several.
            if source.supportedPolarPatterns?.contains(.omnidirectional) == true {
                try source.setPreferredPolarPattern(.omnidirectional)
            }
            try input.setPreferredDataSource(source)
        }
        guard session.sampleRate == spec.sampleRate else {
            throw RecorderError.wrongSampleRate(session.sampleRate)
        }
        if let output = session.currentRoute.outputs.first, output.portType != .builtInSpeaker {
            throw RecorderError.notSpeaker(output.portName)
        }

        let playFormat = AVAudioFormat(standardFormatWithSampleRate: spec.sampleRate, channels: 2)!
        engine.connect(player, to: engine.mainMixerNode, format: playFormat)
        let micFormat = engine.inputNode.outputFormat(forBus: 0)
        guard micFormat.sampleRate == spec.sampleRate else {
            throw RecorderError.wrongSampleRate(micFormat.sampleRate)
        }

        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyyMMdd_HHmmss"
        let started = Date()
        let name = "\(formatter.string(from: started))_\(settings.mode.rawValue)"
        let wav = folder.appendingPathComponent(name + ".wav")
        // 32-bit float: nothing is rounded or clipped on the way to disk.
        let newFile = try AVAudioFile(forWriting: wav, settings: [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: micFormat.sampleRate,
            AVNumberOfChannelsKey: micFormat.channelCount,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsBigEndianKey: false,
        ], commonFormat: .pcmFormatFloat32, interleaved: false)
        lock.withLock {
            file = newFile
            self.listener = listener
            nextSampleTime = nil
            frames = 0; gaps = 0; clipped = 0; peak = 0
            writeError = nil
            clockStart = nil; clockEnd = nil
        }

        engine.inputNode.installTap(onBus: 0, bufferSize: 4096, format: micFormat) { [weak self] buffer, time in
            self?.receive(buffer, at: time)
        }
        do {
            engine.prepare()
            try engine.start()
        } catch {
            engine.inputNode.removeTap(onBus: 0)
            lock.withLock { file = nil }
            throw error
        }
        schedule(spec, speaker: settings.speaker, format: playFormat)
        player.play()

        return RecordingMetadata(
            mode: settings.mode.rawValue, audioFile: wav.lastPathComponent, startedAt: started,
            waveform: spec, leadIn: RecordingSettings.leadIn,
            speakerChannel: settings.speaker.rawValue,
            microphone: session.inputDataSource?.dataSourceName ?? "default",
            outputVolume: session.outputVolume, temperatureC: settings.temperatureC,
            notes: settings.notes, device: Self.deviceModel,
            system: ProcessInfo.processInfo.operatingSystemVersionString)
    }

    /// Stops everything and completes the metadata with what happened on the way.
    func stop(_ metadata: RecordingMetadata, early: Bool) throws -> RecordingMetadata {
        player.stop()
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        var result = metadata
        let failure: Error? = lock.withLock {
            file = nil      // releasing the file writes the final WAV header
            listener = nil
            result.recordedFrames = frames
            result.gapCount = gaps
            result.clippedSamples = clipped
            result.clockStart = clockStart
            result.clockEnd = clockEnd
            return writeError
        }
        result.stoppedEarly = early
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        if let failure { throw failure }
        return result
    }

    /// Highest level since the last call, for the meter (full scale = 1).
    func takePeak() -> Float {
        lock.withLock { defer { peak = 0 }; return peak }
    }

    // MARK: - Private

    /// Queues silence and then every chirp. Long runs are queued in blocks of about
    /// one second; the player joins them without a gap.
    private func schedule(_ spec: WaveformSpec, speaker: RecordingSettings.Speaker, format: AVAudioFormat) {
        let silence = [Float](repeating: 0, count: Int(RecordingSettings.leadIn * spec.sampleRate))
        player.scheduleBuffer(Self.buffer(silence, speaker: speaker, format: format))
        let period = spec.periodOfSamples()
        let perBlock = max(1, Int(1 / spec.period))
        let block = Self.buffer(Array(repeating: period, count: perBlock).flatMap { $0 },
                                speaker: speaker, format: format)
        for _ in 0..<(spec.repeats / perBlock) { player.scheduleBuffer(block) }
        let rest = spec.repeats % perBlock
        if rest > 0 {
            player.scheduleBuffer(Self.buffer(Array(repeating: period, count: rest).flatMap { $0 },
                                              speaker: speaker, format: format))
        }
    }

    private static func buffer(_ samples: [Float], speaker: RecordingSettings.Speaker,
                               format: AVAudioFormat) -> AVAudioPCMBuffer {
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count))!
        buffer.frameLength = AVAudioFrameCount(samples.count)
        let left = buffer.floatChannelData![0], right = buffer.floatChannelData![1]
        for (i, value) in samples.enumerated() {
            left[i] = speaker == .right ? 0 : value
            right[i] = speaker == .left ? 0 : value
        }
        return buffer
    }

    /// Called on an audio thread for each block of microphone samples.
    private func receive(_ buffer: AVAudioPCMBuffer, at time: AVAudioTime) {
        guard let samples = buffer.floatChannelData?[0] else { return }
        let count = Int(buffer.frameLength)
        var blockPeak: Float = 0
        var blockClipped = 0
        for i in 0..<count {
            let level = abs(samples[i])
            blockPeak = max(blockPeak, level)
            if level >= 0.99 { blockClipped += 1 }
        }
        var lost = false
        let listener = lock.withLock { () -> (@Sendable ([Float], Bool) -> Void)? in
            guard let file else { return nil }
            if time.isSampleTimeValid {
                if let expected = nextSampleTime, expected != time.sampleTime { gaps += 1; lost = true }
                nextSampleTime = time.sampleTime + AVAudioFramePosition(count)
            }
            if time.isHostTimeValid {
                let now = AVAudioTime.seconds(forHostTime: time.hostTime)
                if frames == 0 { clockStart = now }
                clockEnd = now + Double(count) / buffer.format.sampleRate
            }
            do { try file.write(from: buffer) } catch { writeError = error }
            frames += Int64(count)
            clipped += blockClipped
            peak = max(peak, blockPeak)
            return self.listener
        }
        listener?(Array(UnsafeBufferPointer(start: samples, count: count)), lost)
    }

    /// Hardware identifier, e.g. "iPhone14,7".
    private static var deviceModel: String {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
    }
}
