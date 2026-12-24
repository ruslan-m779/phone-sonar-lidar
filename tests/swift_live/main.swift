// Test helper (macOS): runs the app's live detector on raw 32-bit samples.
// Usage: live <samples.f32> <waveform.json> <speed of sound> <silence in s>
// Prints per chirp: index, state, front edge, alarm, distance, sum of the power ratios.
import Foundation

let arguments = CommandLine.arguments
let data = try Data(contentsOf: URL(fileURLWithPath: arguments[1]))
let samples = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
let spec = try JSONDecoder().decode(WaveformSpec.self, from: Data(contentsOf: URL(fileURLWithPath: arguments[2])))
var detector = LiveDetector(spec: spec, soundSpeed: Double(arguments[3])!, silence: Double(arguments[4])!)

var start = 0
while start < samples.count {
    let end = min(start + 4800, samples.count)
    for p in detector.feed(samples[start..<end]) {
        let sum = p.ratio?.reduce(0, +) ?? 0
        print(p.index, p.state.rawValue, p.edge ?? .nan, p.alarm, p.distance ?? .nan, sum)
    }
    start = end
}
