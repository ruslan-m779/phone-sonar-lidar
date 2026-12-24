import Foundation

/// Path and velocity of a finished live session. A port of sonar/walk.py, which explains the method.
/// Both must stay identical: tests/test_walk.py compares them.
struct WalkResult: Identifiable, Sendable {
    static let halfPath = 12, halfFit = 25      // chirps
    static let walking = 0.15                   // m/s: slower than this does not count as walking

    let id = UUID()
    let period: Double                          // s between two chirps
    private(set) var moving: [Bool] = []
    private(set) var edge: [Double?] = []       // front edge of each single chirp, m
    private(set) var path: [Double?] = []       // m
    private(set) var velocity: [Double?] = []   // m/s, positive: away from the phone

    var duration: Double { Double(path.count) * period }
    var movingTime: Double { Double(moving.filter { $0 }.count) * period }
    var nearest: Double? { path.compactMap { $0 }.min() }
    var farthest: Double? { path.compactMap { $0 }.max() }
    var typicalSpeed: Double? {
        let speeds = velocity.compactMap { $0.map(abs) }.filter { $0 >= Self.walking }.sorted()
        return speeds.isEmpty ? nil : speeds[speeds.count / 2]
    }

    /// log: the CSV text that a live session saves.
    init(log: String, period: Double) {
        self.period = period
        var shown: [Double?] = []
        for line in log.split(separator: "\n").dropFirst() {
            let fields = line.split(separator: ",", omittingEmptySubsequences: false)
            guard fields.count >= 5 else { continue }
            moving.append(fields[1] == "moving")
            edge.append(Double(fields[2]))
            shown.append(Double(fields[4]))
        }
        path = shown.indices.map { i in
            guard shown[i] != nil else { return nil }
            let near = shown[max(0, i - Self.halfPath)...min(shown.count - 1, i + Self.halfPath)].compactMap { $0 }.sorted()
            return near[near.count / 2]
        }
        velocity = path.indices.map { i in
            let h = Self.halfFit
            guard moving[i], i >= h, i + h < path.count else { return nil }
            var sum = 0.0, squares = 0.0
            for n in -h...h {
                guard let r = path[i + n] else { return nil }
                sum += Double(n) * r
                squares += Double(n * n)
            }
            return sum / squares / period
        }
    }

    /// Reads a saved session: NAME.csv, and NAME.json beside it.
    init(savedLog: URL) throws {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let json = savedLog.deletingPathExtension().appendingPathExtension("json")
        let metadata = try decoder.decode(RecordingMetadata.self, from: Data(contentsOf: json))
        self.init(log: try String(contentsOf: savedLog, encoding: .utf8), period: metadata.waveform.period)
    }
}
