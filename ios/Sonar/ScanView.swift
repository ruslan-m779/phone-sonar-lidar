import SwiftUI

/// Room scan: a compass-like dial shows which directions are done.
struct ScanView: View {
    @ObservedObject var model: ScanModel

    var body: some View {
        NavigationStack {
            Group {
                if model.isBusy { scanning } else { setup }
            }
            .navigationTitle("Room scan")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar(model.isBusy ? .hidden : .visible, for: .navigationBar, .tabBar)
            .sheet(item: $model.summary) { ScanSummaryView(summary: $0) }
        }
    }

    // MARK: - Before the scan

    private var setup: some View {
        Form {
            Section("How to scan") {
                Label("Turn the volume fully up. Switch on the lights.", systemImage: "speaker.wave.3")
                Label("Hold the phone flat in front of you. Its bottom edge points away from you, the screen up.",
                      systemImage: "iphone.gen3")
                Label("Stand with your back to a wall and point straight at the opposite one.", systemImage: "figure.stand")
                Label("Walk slowly sideways along the wall. All the time, move the phone down to your knees and up above your head, always level.",
                      systemImage: "arrow.up.and.down")
                Label("Turn to the next wall and repeat. In the end, walk through the room pointing at the ceiling, then at the floor.",
                      systemImage: "arrow.clockwise")
            }
            Section {
                LabeledContent("Room temp. (°C)") {
                    TextField("Room temp. (°C)", value: $model.temperatureC, format: .number.grouping(.never))
                        .multilineTextAlignment(.trailing).keyboardType(.decimalPad)
                }
                Button(action: model.startOrStop) {
                    Text("Start").font(.title2.bold()).frame(maxWidth: .infinity)
                }
                if !model.message.isEmpty { Text(model.message).font(.footnote) }
            } footer: {
                Text("The camera is only used to follow the phone's position. No picture is stored. The sonar recording "
                     + "contains all sounds in the room and stays on this iPhone.")
            }
        }
        .scrollDismissesKeyboard(.interactively)
    }

    // MARK: - During the scan

    private var scanning: some View {
        VStack(spacing: 12) {
            Text(title).font(.system(size: 34, weight: .bold)).multilineTextAlignment(.center)
                .minimumScaleFactor(0.5).lineLimit(2).frame(height: 84)
            RoomDial(room: model.room, place: model.place).aspectRatio(1, contentMode: .fit)
            HStack {
                CapBadge(name: "Ceiling", image: "arrow.up", part: model.room.ceiling, pointing: model.place.elevation > 60)
                CapBadge(name: "Floor", image: "arrow.down", part: model.room.floor, pointing: model.place.elevation < -60)
                Spacer()
                Text(model.room.total, format: .percent.precision(.fractionLength(0)))
                    .font(.system(size: 34, weight: .bold)).monospacedDigit().accessibilityLabel("Covered")
            }
            Spacer(minLength: 0)
            if model.quiet { Label("Turn the volume fully up", systemImage: "speaker.wave.3").font(.headline) }
            HStack(spacing: 12) {
                if model.phase == .scanning {
                    Button(action: model.nextRoom) { Text("Next room").bold().frame(maxWidth: .infinity) }
                        .buttonStyle(.bordered)
                }
                Button(action: model.startOrStop) {
                    Text(model.phase == .scanning ? "Finish" : "Cancel").bold().frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent).tint(.red)
            }
            .controlSize(.large)
        }
        .padding(.horizontal)
        .rotationEffect(.degrees(model.isFlipped ? 180 : 0))
    }

    private var title: String {
        if let advice = model.trackingAdvice { return advice }
        switch model.phase {
        case .idle: return ""
        case .tracking: return "Finding the position"
        case .silence: return "Point straight at a wall, hold still"
        case .scanning: break
        }
        if !model.hasStart { return "Point straight at a wall, hold still" }
        if model.tooFast { return "Slower" }
        switch model.advice {
        case .faceWall: return "Point straight at a wall"
        case .up: return "Phone up"
        case .down: return "Phone down"
        case .walk(let right): return right ? "Walk to the right" : "Walk to the left"
        case .walkOnOrTurn: return "Walk on along the wall, or turn to the next"
        case .ceiling: return "Point at the ceiling and walk through the room"
        case .floor: return "Point at the floor and walk through the room"
        case .done: return "Room done. Next room or finish"
        }
    }
}

/// The room from above, with the phone's direction always at the top, like a compass with a fixed needle.
/// Each wall is unfolded: along the wall in steps of about 1 m, outwards from low to high. Inside: the path.
struct RoomDial: View {
    let room: RoomCoverage
    let place: ScanModel.Place

    static let green = Color(red: 0.05, green: 0.55, blue: 0.38)

    var body: some View {
        Canvas { context, size in
            let full = min(size.width, size.height) / 2 - 18
            // Half the length of a side without the strips, so that the corners stay inside while turning.
            let half = full * 0.51, row = full * 0.11
            context.translateBy(x: size.width / 2, y: size.height / 2)
            var needle = Path()
            needle.move(to: CGPoint(x: 0, y: -full + 2))
            needle.addLine(to: CGPoint(x: -11, y: -full - 16))
            needle.addLine(to: CGPoint(x: 11, y: -full - 16))
            needle.closeSubpath()
            context.fill(needle, with: .color(.primary))

            context.rotate(by: .degrees(-place.heading))
            let facing = RoomCoverage.wall(heading: place.heading, elevation: place.elevation)
            for wall in RoomCoverage.Wall.allCases {
                var side = context
                side.rotate(by: .degrees(90 * Double(wall.rawValue)))
                let steps = room.steps(wall), width = 2 * half / Double(steps)
                for i in 0..<steps {
                    for band in RoomCoverage.Band.allCases {
                        let cell = CGRect(x: -half + Double(i) * width, y: -half - row * Double(band.rawValue + 1),
                                          width: width, height: row).insetBy(dx: 1, dy: 1)
                        let part = room.part(wall, step: i, band: band)
                        side.fill(Path(cell), with: .color(Color(.secondarySystemFill)))
                        side.fill(Path(cell), with: .color(part >= 1 ? Self.green : .orange.opacity(0.75 * part)))
                    }
                }
                if wall == facing {
                    let range = room.range(wall), along = RoomCoverage.along(wall, right: place.right, forward: place.forward)
                    let x = -half + 2 * half * (along - range.lowerBound) / max(0.01, range.upperBound - range.lowerBound)
                    let y = -half - row * (1.5 + min(1.3, max(-1.3, place.up / (2 * RoomCoverage.bandLimit))))
                    let dot = Path(ellipseIn: CGRect(x: min(half, max(-half, x)) - 10, y: y - 10, width: 20, height: 20))
                    side.fill(dot, with: .color(.primary))
                    side.stroke(dot, with: .color(Color(.systemBackground)), lineWidth: 3)
                }
            }
            // Path inside, to scale.
            let r = room.rightRange, f = room.forwardRange
            let metre = 1.5 * half / max(1, r.upperBound - r.lowerBound, f.upperBound - f.lowerBound)
            let point = { (right: Double, forward: Double) in
                CGPoint(x: (right - (r.lowerBound + r.upperBound) / 2) * metre,
                        y: -(forward - (f.lowerBound + f.upperBound) / 2) * metre)
            }
            var line = Path()
            for (i, p) in room.path.enumerated() {
                i == 0 ? line.move(to: point(p.right, p.forward)) : line.addLine(to: point(p.right, p.forward))
            }
            context.stroke(line, with: .color(.secondary), style: StrokeStyle(lineWidth: 2, lineJoin: .round))
            let here = point(place.right, place.forward)
            context.fill(Path(ellipseIn: CGRect(x: here.x - 6, y: here.y - 6, width: 12, height: 12)), with: .color(.primary))
        }
        .accessibilityLabel("Covered parts of the room")
        .accessibilityValue(Text(room.total, format: .percent.precision(.fractionLength(0))))
    }
}

private struct CapBadge: View {
    let name: String
    let image: String
    let part: Double
    let pointing: Bool

    var body: some View {
        Label(name, systemImage: part >= RoomCoverage.enough ? "checkmark.circle.fill" : image)
            .font(.headline).lineLimit(1).fixedSize()
            .padding(.horizontal, 12).padding(.vertical, 10)
            .background(part >= RoomCoverage.enough ? Color.green.opacity(0.3) : Color.orange.opacity(0.1 + 0.6 * part), in: Capsule())
            .overlay { if pointing { Capsule().stroke(.primary, lineWidth: 3) } }
    }
}

private struct ScanSummaryView: View {
    let summary: ScanModel.Summary
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                ForEach(summary.rooms.indices, id: \.self) { i in
                    Section("Room \(i + 1)") {
                        RoomDial(room: summary.rooms[i], place: .init(elevation: -90)).frame(height: 240)
                        LabeledContent("Covered", value: summary.rooms[i].total, format: .percent.precision(.fractionLength(0)))
                    }
                }
                Section {
                    LabeledContent("Duration", value: "\(Int(summary.seconds)) s")
                    LabeledContent("Good position tracking", value: summary.goodTracking, format: .percent.precision(.fractionLength(0)))
                    LabeledContent("Lost sound", value: summary.gaps == 0 ? "none" : "\(summary.gaps) gaps")
                } footer: {
                    Text("Top: the wall you faced first. Outer row: phone held high. "
                         + "Saved as \(summary.name). The 3D point cloud is calculated on the Mac.")
                }
            }
            .navigationTitle("Scan finished")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("Done") { dismiss() } }
        }
    }
}
