// Test helper (macOS): writes a WAV and JSON exactly as the app does, for comparison with Python.
// Usage: dump <output folder>
import AVFoundation

let folder = URL(fileURLWithPath: CommandLine.arguments[1])
let spec = WaveformSpec(sampleRate: 48_000, f0: 18_000, f1: 22_000, chirpDuration: 0.010,
                        period: 0.040, taper: 0.5, amplitude: 0.5, repeats: 3)
let samples = Array(repeating: spec.periodOfSamples(), count: spec.repeats).flatMap { $0 }
let format = AVAudioFormat(standardFormatWithSampleRate: spec.sampleRate, channels: 1)!
let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count))!
buffer.frameLength = AVAudioFrameCount(samples.count)
for (i, value) in samples.enumerated() { buffer.floatChannelData![0][i] = value }

// Same file settings as SonarRecorder.start
var file: AVAudioFile? = try AVAudioFile(forWriting: folder.appendingPathComponent("swift.wav"), settings: [
    AVFormatIDKey: kAudioFormatLinearPCM,
    AVSampleRateKey: format.sampleRate,
    AVNumberOfChannelsKey: format.channelCount,
    AVLinearPCMBitDepthKey: 32,
    AVLinearPCMIsFloatKey: true,
    AVLinearPCMIsBigEndianKey: false,
], commonFormat: .pcmFormatFloat32, interleaved: false)
try file!.write(from: buffer)
file = nil

let metadata = RecordingMetadata(
    mode: "pulses", audioFile: "swift.wav", startedAt: Date(), waveform: spec, leadIn: 0,
    speakerChannel: "both", microphone: "Bottom", outputVolume: 0.5, temperatureC: 20,
    notes: "", device: "test", system: "test")
let encoder = JSONEncoder()
encoder.dateEncodingStrategy = .iso8601
try encoder.encode(metadata).write(to: folder.appendingPathComponent("swift.json"))
