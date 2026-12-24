// Test helper (macOS): checks single functions, then paints a room of 3 x 2 m (range of the phone).
import Foundation

for (h, e) in [(0.0, 0.0), (20, 0), (40, 0), (95, 10), (181, 0), (-88, 0), (725, 0), (0, 45)] {
    print("wall", RoomCoverage.wall(heading: h, elevation: e).map { "\($0)" } ?? "none")
}

/// Back to one wall, facing the opposite one, hand up and down; then ceiling and floor.
func paint(heights: Double, caps: Bool) -> RoomCoverage {
    var room = RoomCoverage()
    let corners = [(0.0, 0.0), (3.0, 0.0), (3.0, 2.0), (0.0, 2.0), (0.0, 0.0)], dt = 0.02
    var t = 0.0
    for k in 0..<4 {
        // Walking to the left around the room: facing front, left, back, right.
        let (a, b) = (corners[k], corners[k + 1]), n = Int(hypot(b.0 - a.0, b.1 - a.1) / 0.25 / dt)
        for i in 0...n {
            let s = Double(i) / Double(n)
            room.add(dt, heading: -90 * Double(k), elevation: 0, right: a.0 + s * (b.0 - a.0),
                     forward: a.1 + s * (b.1 - a.1), up: heights * sin(2 * .pi * t / 4))
            t += dt
        }
    }
    if caps {
        for e in [80.0, -80.0] {
            for x in 0...3 { for y in 0...2 { room.add(0.5, heading: 0, elevation: e, right: Double(x), forward: Double(y), up: 0) } }
        }
    }
    return room
}
let full = paint(heights: 0.7, caps: true), flat = paint(heights: 0, caps: false)
print("full", full.isComplete, full.total, full.steps(.front), full.steps(.left))
print("flat", flat.isComplete, flat.part(.front), flat.ceiling, flat.advice(heading: 0, elevation: 0, right: 1, forward: 0, up: 0))
print("done", full.advice(heading: 0, elevation: 0, right: 1, forward: 0, up: 0))

// One place only, then a step to the right: the dial must ask for the new place.
var small = RoomCoverage()
print("advice", small.advice(heading: 40, elevation: 0, right: 0, forward: 0, up: 0))
for up in [0.0, 0.5, -0.5] { small.add(0.4, heading: 0, elevation: 0, right: 0, forward: 0, up: up) }
print("advice", small.advice(heading: 0, elevation: 0, right: 0, forward: 0, up: 0))
small.add(0.1, heading: 0, elevation: 0, right: 2, forward: 0, up: 0)
print("advice", small.advice(heading: 0, elevation: 0, right: 0, forward: 0, up: 0))
print("advice", small.advice(heading: 180, elevation: 0, right: 0, forward: 0, up: 0.5))

// Ceiling and floor count at any time, and a wall with a gap behind furniture is enough.
print("early", small.advice(heading: 0, elevation: 80, right: 0, forward: 0, up: 0), small.advice(heading: 0, elevation: -80, right: 0, forward: 0, up: 0))
var gap = RoomCoverage()
for x in [0.0, 1.0, 2.0, 3.0] { for up in [0.0, 0.5, -0.5] where !(x == 0 && up == -0.5) { gap.add(0.4, heading: 0, elevation: 0, right: x, forward: 0, up: up) } }
print("gap", gap.part(.front) < 1, gap.advice(heading: 0, elevation: 0, right: 3, forward: 0, up: -0.5))
