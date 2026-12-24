import Foundation

/// One chirp, repeated. Times in seconds, frequencies in Hz.
/// Must stay identical to `WaveformSpec` in sonar/signals.py.
struct WaveformSpec: Codable, Equatable, Sendable {
    var sampleRate: Double
    var f0: Double
    var f1: Double
    var chirpDuration: Double
    /// Time from one chirp start to the next.
    var period: Double
    /// Fraction of the chirp inside the cosine edges (0...1).
    var taper: Double
    /// Peak digital amplitude, full scale = 1.
    var amplitude: Double
    var repeats: Int

    var chirpSamples: Int { Int((chirpDuration * sampleRate).rounded()) }
    var periodSamples: Int { Int((period * sampleRate).rounded()) }

    /// Linear chirp: instantaneous frequency f0 + (f1 - f0) t / T, with cosine edges.
    func chirp() -> [Float] { chirpInDouble().map { Float($0) } }

    /// The same at full precision, for the matched filter.
    func chirpInDouble() -> [Double] {
        let n = chirpSamples
        let slope = (f1 - f0) / chirpDuration
        let edge = taper * Double(n - 1) / 2
        return (0..<n).map { k in
            let t = Double(k) / sampleRate
            let phase = 2 * Double.pi * (f0 * t + 0.5 * slope * t * t)
            let distance = Double(min(k, n - 1 - k))   // samples to the nearest end
            let window = distance < edge ? 0.5 * (1 - cos(Double.pi * distance / edge)) : 1
            return amplitude * window * sin(phase)
        }
    }

    /// One full period: the chirp followed by silence.
    func periodOfSamples() -> [Float] {
        let pulse = chirp()
        return pulse + [Float](repeating: 0, count: max(0, periodSamples - pulse.count))
    }
}

/// Everything the analysis needs to know about a recording. Saved as JSON beside the WAV.
struct RecordingMetadata: Codable, Sendable {
    var formatVersion = 1
    var mode: String
    var audioFile: String
    var startedAt: Date
    var waveform: WaveformSpec
    /// Silence before the first chirp, used to measure the noise floor.
    var leadIn: Double
    var speakerChannel: String
    var microphone: String
    var outputVolume: Float
    var temperatureC: Double
    var notes: String
    var device: String
    var system: String
    var recordedFrames: Int64 = 0
    /// Jumps in the microphone time stamps, meaning samples were lost.
    var gapCount = 0
    var clippedSamples = 0
    var stoppedEarly = false
    /// System clock (s) at the first recorded sample and at the end of the last one, to match
    /// the sound with the phone's position. Missing in recordings made before the room scan.
    var clockStart: Double?
    var clockEnd: Double?

    /// Writes the JSON file beside the WAV, with the same name.
    func save(in folder: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        let name = (audioFile as NSString).deletingPathExtension + ".json"
        try encoder.encode(self).write(to: folder.appendingPathComponent(name), options: .atomic)
    }
}
