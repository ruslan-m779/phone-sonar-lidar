// Test helper (macOS): path and velocity of a live session's log.
// Usage: walk <log.csv> <period in s>. Prints path and velocity per chirp, then the summary.
import Foundation

let result = WalkResult(log: try String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8),
                        period: Double(CommandLine.arguments[2])!)
for (r, v) in zip(result.path, result.velocity) { print(r ?? .nan, v ?? .nan) }
print(result.duration, result.movingTime, result.nearest ?? .nan, result.farthest ?? .nan, result.typicalSpeed ?? .nan)
