import Foundation

/// Which parts of a room have been scanned. Pure logic, tested by tests/test_coverage.py.
///
/// A wall reflects the sonar only from the point straight in front of the phone. Each wall is therefore
/// "painted": its length in steps of about 1 m, at three heights of the phone. The app does not know how long
/// a wall is. It divides the range in which the phone has moved so far, so the dial grows with the walk.
/// 1 m takes 4 s at a slow walk, enough for the hand to go up and down once.
///
/// Room frame: the scan starts with the phone pointing straight at a wall ("front"). Positions in metres:
/// `right` and `forward` from the start, `up` from the height at the start. Angles in degrees.
struct RoomCoverage: Sendable {
    enum Wall: Int, CaseIterable, Sendable { case front, right, back, left }
    enum Band: Int, CaseIterable, Sendable { case low, middle, high }
    private struct Slot: Hashable, Sendable { var wall: Wall, along: Int, band: Band }
    private struct Tile: Hashable, Sendable { var right: Int, forward: Int }

    static let step = 1.0                 // m, about: the size of a cell
    private static let slot = 0.25        // m: time is stored in finer slots, because the range still grows
    static let needed = 0.3               // s of good data per cell
    static let fastest = 35.0             // degrees per second; faster turning does not count
    static let square = 25.0              // degrees off a wall that still count
    static let enough = 0.75              // share of a wall, ceiling or floor. Furniture blocks the rest
    static let bandLimit = 0.25           // m above and below the start height

    private var walls: [Slot: Double] = [:]                                   // s
    private var ceilingTiles: [Tile: Double] = [:], floorTiles: [Tile: Double] = [:]
    private(set) var rightRange = 0.0...0.0, forwardRange = 0.0...0.0         // where the phone has been, m
    private(set) var path: [(right: Double, forward: Double)] = []

    /// Wall in front of the phone, or nil if the phone does not point squarely at one.
    static func wall(heading: Double, elevation: Double) -> Wall? {
        guard abs(elevation) < 30 else { return nil }
        let turns = (heading / 90).rounded()
        guard abs(heading - 90 * turns) <= square else { return nil }
        return Wall(rawValue: ((Int(turns) % 4) + 4) % 4)
    }

    static func band(_ up: Double) -> Band { up < -bandLimit ? .low : up > bandLimit ? .high : .middle }

    /// Position along a wall, increasing to the right of somebody who faces it.
    static func along(_ wall: Wall, right: Double, forward: Double) -> Double {
        switch wall {
        case .front: return right
        case .right: return -forward
        case .back: return -right
        case .left: return forward
        }
    }

    private static func index(_ x: Double) -> Int { Int((x / slot).rounded()) }

    private static func count(_ range: ClosedRange<Double>) -> Int {
        max(1, Int(((range.upperBound - range.lowerBound) / step).rounded()))
    }

    /// Number of the cell at x, if `range` is divided evenly.
    private static func cell(_ x: Double, _ range: ClosedRange<Double>) -> Int {
        let length = range.upperBound - range.lowerBound, n = count(range)
        guard length > 0 else { return 0 }
        return min(n - 1, max(0, Int((x - range.lowerBound) / length * Double(n))))
    }

    /// The known range along a wall, m.
    func range(_ wall: Wall) -> ClosedRange<Double> {
        switch wall {
        case .front: return rightRange
        case .back: return (-rightRange.upperBound)...(-rightRange.lowerBound)
        case .right: return (-forwardRange.upperBound)...(-forwardRange.lowerBound)
        case .left: return forwardRange
        }
    }
    func steps(_ wall: Wall) -> Int { Self.count(range(wall)) }

    mutating func add(_ seconds: Double, heading: Double, elevation: Double, right: Double, forward: Double, up: Double) {
        rightRange = min(rightRange.lowerBound, right)...max(rightRange.upperBound, right)
        forwardRange = min(forwardRange.lowerBound, forward)...max(forwardRange.upperBound, forward)
        if let last = path.last, hypot(last.right - right, last.forward - forward) < 0.1 {} else { path.append((right, forward)) }
        let tile = Tile(right: Self.index(right), forward: Self.index(forward))
        if elevation > 60 { ceilingTiles[tile, default: 0] += seconds }
        if elevation < -60 { floorTiles[tile, default: 0] += seconds }
        if let wall = Self.wall(heading: heading, elevation: elevation) {
            let along = Self.index(Self.along(wall, right: right, forward: forward))
            walls[Slot(wall: wall, along: along, band: Self.band(up)), default: 0] += seconds
        }
    }

    func part(_ wall: Wall, step: Int, band: Band) -> Double {
        let range = range(wall)
        let time = walls.reduce(0) { sum, entry in
            entry.key.wall == wall && entry.key.band == band
                && Self.cell(Double(entry.key.along) * Self.slot, range) == step ? sum + entry.value : sum
        }
        return min(1, time / Self.needed)
    }

    func part(_ wall: Wall) -> Double {
        let parts = (0..<steps(wall)).flatMap { s in Band.allCases.map { part(wall, step: s, band: $0) } }
        return Double(parts.filter { $0 >= 1 }.count) / Double(parts.count)
    }

    private func part(_ tiles: [Tile: Double]) -> Double {
        var time: [Int: Double] = [:]
        for (tile, seconds) in tiles {
            let r = Self.cell(Double(tile.right) * Self.slot, rightRange)
            time[r * 1000 + Self.cell(Double(tile.forward) * Self.slot, forwardRange), default: 0] += seconds
        }
        return Double(time.values.filter { $0 >= Self.needed }.count) / Double(Self.count(rightRange) * Self.count(forwardRange))
    }
    var ceiling: Double { part(ceilingTiles) }
    var floor: Double { part(floorTiles) }

    var wallsDone: Bool { Wall.allCases.allSatisfy { part($0) >= Self.enough } }
    var isComplete: Bool { wallsDone && ceiling >= Self.enough && floor >= Self.enough }
    var total: Double {
        (Wall.allCases.map { part($0) } + [ceiling, floor]).reduce(0, +) / 6
    }

    enum Advice: Equatable, Sendable {
        case faceWall, up, down                          // at this place
        case walk(right: Bool), walkOnOrTurn             // along the wall
        case ceiling, floor, done
    }

    func advice(heading: Double, elevation: Double, right: Double, forward: Double, up: Double) -> Advice {
        // Ceiling and floor may be scanned at any time, not only after the walls.
        if elevation > 60, ceiling < Self.enough { return .ceiling }
        if elevation < -60, floor < Self.enough { return .floor }
        if wallsDone {
            if ceiling < Self.enough { return .ceiling }
            return floor < Self.enough ? .floor : .done
        }
        guard let wall = Self.wall(heading: heading, elevation: elevation) else { return .faceWall }
        let here = Self.cell(Self.along(wall, right: right, forward: forward), range(wall))
        let band = Self.band(up)
        let open = Band.allCases.filter { part(wall, step: here, band: $0) < 1 }
        if let nearest = open.min(by: { abs($0.rawValue - band.rawValue) < abs($1.rawValue - band.rawValue) }) {
            if nearest != band { return nearest.rawValue > band.rawValue ? .up : .down }
            // This height is being filled: keep the movement going.
            return open.contains(.high) ? .up : .down
        }
        if part(wall) >= Self.enough { return .walkOnOrTurn }
        let gaps = (0..<steps(wall)).filter { s in Band.allCases.contains { part(wall, step: s, band: $0) < 1 } }
        guard let next = gaps.min(by: { abs($0 - here) < abs($1 - here) }) else { return .walkOnOrTurn }
        return .walk(right: next > here)
    }
}
