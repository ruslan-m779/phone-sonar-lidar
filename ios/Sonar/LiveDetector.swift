import Foundation

/// Live detection of a moving person. A port of sonar/live.py, which explains every step.
/// Both must stay identical: tests/test_live.py compares them.
struct LiveSettings {
    var directDistance = 0.10      // speaker to microphone, m
    var rMin = 0.4
    var rMax = 5.5
    var memory = 6.0
    var looks = 4
    var settle = 50                // chirps until the background filter is steady
    var learn = 75                 // chirps used to learn the normal level
    var factor = 6.0               // front edge threshold
    var edgeCells = 3
    var edgeMin = 0.6
    var edgeMax = 5.0
    var confirm = 8
    var confirmOf = 12
    var directChange = 1.3         // direct sound stronger or weaker by more than this factor
    var directChirps = 12          // for so many chirps: learn again
    // Tracker
    var median = 7                 // chirps in the running median of the distance
    var gate = 0.4                 // m, step towards the phone that is always allowed
    var maxSpeed = 2.0             // m/s, widens the gate while the person is not seen
    var maxGate = 1.0              // m
    var farGate = 0.3              // the same for steps away from the phone
    var farSpeed = 1.5
    var farMaxGate = 0.5
    var behind = 0.8               // share of disturbed cells behind somebody who walks away
    var acceptNear = 12            // chirps until a jump towards the phone is believed
    var acceptFar = 50             // chirps until a jump away from it is believed
    var acceptFaint = 125          // the same if too little is disturbed behind the person
    var holdOver = 25              // chirps whose median is remembered when the echo is lost
    var leaveAt = 4.5              // m: lost beyond this range means the person has left
}

enum LiveState: String, Sendable { case listening, learning, clear, moving, still }

struct LivePulse: Sendable {
    var index: Int                 // chirps since the last (re)synchronisation
    var state: LiveState
    var edge: Double?              // m, nil if nothing moves
    var alarm: Bool
    var distance: Double?          // m, nil if nobody was seen
    var ratio: [Double]?           // power over the learned level per cell, nil while learning
}

/// Speed of sound in dry air, m/s.
func speedOfSound(celsius: Double) -> Double { 331.3 * (1 + celsius / 273.15).squareRoot() }

/// Turns single front edges into a steady distance.
struct Tracker {
    let s: LiveSettings
    let period: Double
    private var edges: [Double?] = []
    private var accepted: [Double] = []
    private(set) var distance: Double?
    private var unseen = 0         // chirps since the last accepted estimate
    private var quiet = 0          // chirps since motion was last seen, at any distance
    private var jump = 0           // chirps in a row with an estimate outside the gate

    init(_ s: LiveSettings, period: Double) {
        self.s = s
        self.period = period
    }

    /// behind: share of the cells from the edge to rMax that exceed the threshold.
    mutating func update(edge: Double?, alarm: Bool, behind: Double) -> LiveState {
        edges.append(edge)
        if edges.count > s.median { edges.removeFirst() }
        unseen += 1
        quiet += 1
        let seen = edges.compactMap { $0 }.sorted()
        // At least half of the chirps in the window must have an edge.
        if alarm && 2 * seen.count > s.median {
            let candidate = seen[seen.count / 2]
            quiet = 0
            if let distance {
                let step = candidate - distance, time = Double(unseen) * period
                let inside: Bool, patience: Int
                if step > 0 {
                    let believable = behind >= s.behind
                    inside = believable && step <= min(s.farGate + s.farSpeed * time, s.farMaxGate)
                    patience = believable ? s.acceptFar : s.acceptFaint
                } else {
                    inside = -step <= min(s.gate + s.maxSpeed * time, s.maxGate)
                    patience = s.acceptNear
                }
                if inside {
                    accept(candidate)
                } else {
                    jump += 1
                    if jump >= patience {
                        accepted.removeAll()   // do not mix two places
                        accept(candidate)
                    }
                }
            } else {
                accept(candidate)
            }
        } else {
            jump = 0
        }
        guard let distance else { return .clear }
        if quiet <= s.confirmOf { return .moving }
        if distance >= s.leaveAt {
            self.distance = nil
            accepted.removeAll()
            return .clear
        }
        if quiet == s.confirmOf + 1 {
            // The last estimates before the echo is lost often come from reflections.
            self.distance = accepted.sorted()[accepted.count / 2]
        }
        return .still
    }

    private mutating func accept(_ candidate: Double) {
        accepted.append(candidate)
        if accepted.count > s.holdOver { accepted.removeFirst() }
        distance = candidate
        unseen = 0
        jump = 0
    }
}

struct LiveDetector {
    let spec: WaveformSpec
    let s: LiveSettings
    /// Range of every cell, m.
    let ranges: [Double]
    private let cells: [Int]
    private let step: Int
    private let referenceRe: [Double], referenceIm: [Double]
    private static let syncChirps = 10

    private var buffer: [Double] = []
    private var searchFrom: Int
    private var next: Int?         // buffer index of the next chirp's direct sound
    private var index = 0
    private var backgroundRe: [Double]?, backgroundIm: [Double] = []
    private var recent: [[Double]] = []
    private var learning: [[Double]] = []
    private var level: [Double]?
    private var directLevel = 0.0  // mean amplitude of the direct sound while learning
    private var directOff = 0      // chirps in a row with a changed direct sound
    private var hits: [Bool] = []
    private var tracker: Tracker

    /// silence: s after the start of the microphone during which chirps may be missing.
    init(spec: WaveformSpec, soundSpeed: Double, silence: Double, settings s: LiveSettings = LiveSettings()) {
        self.spec = spec
        self.s = s
        (referenceRe, referenceIm) = Self.reference(spec)
        step = Int((spec.sampleRate / (spec.f1 - spec.f0)).rounded(.toNearestOrEven))
        let perMetre = spec.sampleRate / soundSpeed / Double(step)
        let first = Int(((2 * s.rMin - s.directDistance) * perMetre).rounded(.up))
        let last = Int(((2 * s.rMax - s.directDistance) * perMetre).rounded(.down))
        cells = Array(first...last)
        ranges = cells.map { (Double($0) / perMetre + s.directDistance) / 2 }
        searchFrom = Int(silence * spec.sampleRate)
        tracker = Tracker(s, period: spec.period)
        learnAgain()
    }

    /// Forget everything, e.g. after lost samples.
    mutating func restart() {
        buffer.removeAll()
        restartKeepingBuffer()
    }

    private mutating func restartKeepingBuffer() {
        searchFrom = 0
        next = nil
        learnAgain()
    }

    /// Learn the room again, keeping the synchronisation.
    mutating func learnAgain() {
        index = 0
        backgroundRe = nil
        recent = []
        learning = Array(repeating: Array(repeating: 0, count: cells.count), count: 3)
        level = nil
        directLevel = 0
        directOff = 0
        hits = []
        tracker = Tracker(s, period: spec.period)
    }

    mutating func feed<S: Sequence>(_ samples: S) -> [LivePulse] where S.Element == Float {
        buffer.append(contentsOf: samples.lazy.map(Double.init))
        if next == nil && !synchronise() { return [] }
        guard var at = next else { return [] }
        var out: [LivePulse] = []
        let reach = cells[cells.count - 1] * step + referenceRe.count
        while at + reach <= buffer.count {
            var re = [Double](repeating: 0, count: cells.count), im = re
            for (i, cell) in cells.enumerated() { (re[i], im[i]) = correlate(at + cell * step) }
            let direct = correlate(at)
            out.append(pulse(re, im, direct: (direct.0 * direct.0 + direct.1 * direct.1).squareRoot()))
            at += spec.periodSamples
            if directOff >= s.directChirps {
                // Search for the chirps again; that also works if they have stopped.
                buffer.removeFirst(min(at, buffer.count))
                restartKeepingBuffer()
                return out
            }
        }
        // Keep only what the next chirp needs.
        let drop = min(at, buffer.count)
        buffer.removeFirst(drop)
        next = at - drop
        return out
    }

    // MARK: - Private

    /// Conjugate of the analytic chirp, divided by the chirp's energy.
    /// The analytic signal has no negative frequencies (same as scipy.signal.hilbert).
    private static func reference(_ spec: WaveformSpec) -> ([Double], [Double]) {
        let x = spec.chirpInDouble()
        let n = x.count
        let energy = x.reduce(0) { $0 + $1 * $1 }
        let cosine = (0..<n).map { cos(2 * Double.pi * Double($0) / Double(n)) }
        let sine = (0..<n).map { sin(2 * Double.pi * Double($0) / Double(n)) }
        var re = [Double](repeating: 0, count: n), im = re
        for k in 0...(n / 2) {
            var a = 0.0, b = 0.0
            for i in 0..<n {
                let m = k * i % n
                a += x[i] * cosine[m]
                b -= x[i] * sine[m]
            }
            let once = k == 0 || (n % 2 == 0 && k == n / 2)
            let weight = (once ? 1.0 : 2.0) / Double(n)
            for i in 0..<n {
                let m = k * i % n
                re[i] += weight * (a * cosine[m] - b * sine[m])
                im[i] += weight * (a * sine[m] + b * cosine[m])
            }
        }
        return (re.map { $0 / energy }, im.map { -$0 / energy })
    }

    /// Matched filter output for a chirp that starts at `start` in the buffer.
    private func correlate(_ start: Int) -> (Double, Double) {
        buffer.withUnsafeBufferPointer { x in
            referenceRe.withUnsafeBufferPointer { a in
                referenceIm.withUnsafeBufferPointer { b in
                    var re = 0.0, im = 0.0
                    for i in 0..<a.count {
                        re += x[start + i] * a[i]
                        im += x[start + i] * b[i]
                    }
                    return (re, im)
                }
            }
        }
    }

    private func amplitude(_ start: Int) -> Double {
        let (re, im) = correlate(start)
        return (re * re + im * im).squareRoot()
    }

    /// Find the direct sound, the loudest arrival, in the average of 10 periods.
    private mutating func synchronise() -> Bool {
        let period = spec.periodSamples, span = Self.syncChirps * period
        guard buffer.count >= searchFrom + span + referenceRe.count else { return false }
        var folded = [Double](repeating: 0, count: period)
        for i in 0..<span { folded[i % period] += amplitude(searchFrom + i) / Double(Self.syncChirps) }
        let peak = folded.indices.max { folded[$0] < folded[$1] }!
        let sorted = folded.sorted()
        let median = (sorted[(period - 1) / 2] + sorted[period / 2]) / 2
        if folded[peak] < 10 * median {
            searchFrom += span     // no chirps heard yet
            return false
        }
        // Go back to the first chirp that is really there.
        var start = searchFrom + peak
        while start >= period && amplitude(start - period) > 0.5 * folded[peak] { start -= period }
        next = start
        return true
    }

    private mutating func pulse(_ re: [Double], _ im: [Double], direct: Double) -> LivePulse {
        let k = index
        index += 1
        var bRe = backgroundRe ?? re, bIm = backgroundRe == nil ? im : backgroundIm
        var change = [Double](repeating: 0, count: re.count)
        for i in re.indices {
            let dRe = re[i] - bRe[i], dIm = im[i] - bIm[i]
            bRe[i] += dRe / s.memory
            bIm[i] += dIm / s.memory
            change[i] = dRe * dRe + dIm * dIm
        }
        backgroundRe = bRe
        backgroundIm = bIm
        recent.append(change)
        if recent.count > s.looks { recent.removeFirst() }
        var power = [Double](repeating: 0, count: re.count)
        for row in recent { for i in power.indices { power[i] += row[i] / Double(recent.count) } }

        guard k >= s.settle + s.learn, let level else {
            if k >= s.settle {
                let third = 3 * (k - s.settle) / s.learn
                for i in power.indices { learning[third][i] += power[i] }
                directLevel += direct / Double(s.learn)
                if k == s.settle + s.learn - 1 { finishLearning() }
            }
            return LivePulse(index: k, state: .learning, edge: nil, alarm: false, distance: nil, ratio: nil)
        }

        let ratio = zip(power, level).map { $0 / $1 }
        let steady = direct < s.directChange * directLevel && direct > directLevel / s.directChange
        directOff = steady ? 0 : directOff + 1
        let edge = steady ? frontEdge(ratio) : nil
        hits.append(edge != nil)
        if hits.count > s.confirmOf { hits.removeFirst() }
        let alarm = hits.filter { $0 }.count >= s.confirm
        var behind = 0.0
        if let edge {
            let cells = zip(ranges, ratio).filter { $0.0 >= edge }
            behind = Double(cells.filter { $0.1 > s.factor }.count) / Double(cells.count)
        }
        let state = tracker.update(edge: edge, alarm: alarm, behind: behind)
        return LivePulse(index: k, state: state, edge: edge, alarm: alarm, distance: tracker.distance, ratio: ratio)
    }

    /// Accept the learned level, or start again if something moved meanwhile.
    private mutating func finishLearning() {
        let spread = cells.indices.map { i in
            let values = learning.map { $0[i] }
            return values.max()! / values.min()!
        }
        if frontEdge(spread) != nil {
            learnAgain()
        } else {
            level = cells.indices.map { i in learning.reduce(0) { $0 + $1[i] } / Double(s.learn) }
        }
    }

    /// Nearest range where `edgeCells` neighbouring cells all exceed the threshold.
    private func frontEdge(_ ratio: [Double]) -> Double? {
        var run = 0
        for (i, value) in ratio.enumerated() {
            run = value > s.factor ? run + 1 : 0
            let first = i - s.edgeCells + 1
            if run >= s.edgeCells, ranges[first] >= s.edgeMin, ranges[first] <= s.edgeMax { return ranges[first] }
        }
        return nil
    }
}
