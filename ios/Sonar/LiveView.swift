import SwiftUI

/// Live motion detection. The status is large enough to read from across a room.
struct LiveView: View {
    @ObservedObject var model: LiveModel
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        NavigationStack {
            VStack(spacing: 16) {
                status
                if model.isBusy {
                    RangeTimeView(update: model.update, ranges: model.ranges)
                } else {
                    setup
                }
                if !model.message.isEmpty { Text(model.message).font(.footnote).multilineTextAlignment(.center) }
                controls
            }
            .padding()
            .navigationTitle("Live")
            .navigationBarTitleDisplayMode(.inline)
            .sheet(isPresented: $model.showsResult) {
                if let result = model.result { ResultView(result: result) }
            }
        }
    }

    // MARK: - Status

    private var status: some View {
        VStack(spacing: 4) {
            Image(systemName: look.icon).font(.system(size: 44)).accessibilityHidden(true)
            Text(look.title).font(.system(size: 54, weight: .bold)).minimumScaleFactor(0.4).lineLimit(1)
            if let distance = look.distance {
                Text("\(distance, format: .number.precision(.fractionLength(1))) m")
                    .font(.system(size: 92, weight: .bold)).monospacedDigit()
                    .minimumScaleFactor(0.4).lineLimit(1)
            }
            Text(look.detail).font(.title3).multilineTextAlignment(.center)
            if let progress = look.progress { ProgressView(value: progress).tint(look.text) }
        }
        .foregroundStyle(look.text)
        .padding()
        .frame(maxWidth: .infinity, minHeight: 270)
        .background(look.background, in: RoundedRectangle(cornerRadius: 24))
        .animation(reduceMotion ? nil : .easeOut(duration: 0.2), value: look.title)
        .accessibilityElement(children: .combine)
    }

    private struct Look {
        var icon: String
        var title: String
        var detail: String
        var distance: Double?
        var progress: Double?
        var background = Color(.secondarySystemBackground)
        var text = Color.primary
    }

    private var look: Look {
        switch model.phase {
        case .idle:
            return Look(icon: "dot.radiowaves.left.and.right", title: "Ready",
                        detail: "Place the phone with its bottom edge free and pointing at the area to watch.")
        case .countdown(let seconds):
            return Look(icon: "timer", title: "\(seconds)", detail: "Step back and stand still.")
        case .running:
            break
        }
        if let seconds = model.relearnIn {
            return Look(icon: "timer", title: "\(seconds)", detail: "Step back and stand still. The room is learned again.")
        }
        guard let pulse = model.update?.pulse else {
            return Look(icon: "ear", title: "Listening", detail: "Waiting for the chirps. Stand still.")
        }
        switch pulse.state {
        case .listening, .learning:
            return Look(icon: "brain", title: "Learning", detail: "Stand still or stay out of view.",
                        progress: min(1, Double(pulse.index + 1) / 125))
        case .clear:
            return Look(icon: "checkmark.circle", title: "No motion", detail: "Nobody seen.",
                        background: Color(red: 0.05, green: 0.45, blue: 0.33), text: .white)
        case .moving:
            return Look(icon: "figure.walk", title: "Moving", detail: "Distance from the phone", distance: pulse.distance,
                        background: Color(red: 0.96, green: 0.45, blue: 0.19), text: .black)
        case .still:
            return Look(icon: "figure.stand", title: "No motion", detail: "Last seen at this distance",
                        distance: pulse.distance, background: Color(red: 0.11, green: 0.36, blue: 0.70), text: .white)
        }
    }

    // MARK: - Setup and controls

    private var setup: some View {
        Form {
            if model.result != nil {
                Section { Button("Show last walk", systemImage: "chart.xyaxis.line") { model.showsResult = true } }
            }
            Section {
                Stepper("Start delay: \(model.startDelay) s", value: $model.startDelay, in: 0...60, step: 5)
                LabeledContent("Room temp. (°C)") {
                    TextField("Room temp. (°C)", value: $model.temperatureC, format: .number.grouping(.never))
                        .multilineTextAlignment(.trailing).keyboardType(.decimalPad)
                }
                Toggle("Keep the recording", isOn: $model.keepRecording)
            } footer: {
                Text("Turn the volume fully up. The chirps are loud. The recording contains all sounds in the room "
                     + "and stays on this iPhone. A session ends after \(LiveModel.maximumMinutes) minutes.")
            }
        }
        .scrollContentBackground(.hidden)
        .scrollDismissesKeyboard(.interactively)
    }

    private var controls: some View {
        VStack(spacing: 10) {
            if model.quiet { Label("Turn the volume fully up", systemImage: "speaker.wave.3").font(.headline) }
            HStack {
                if model.phase == .running {
                    Button(action: model.learnAgain) { Text("Learn again").frame(maxWidth: .infinity) }
                        .buttonStyle(.bordered)
                        .disabled(model.relearnIn != nil)
                }
                Button(action: model.startOrStop) {
                    Text(model.isBusy ? "Stop" : "Start").bold().frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .tint(model.isBusy ? .red : .accentColor)
            }
            .controlSize(.large)
        }
    }
}

/// The last 20 s: darker means more change, the line is the distance.
private struct RangeTimeView: View {
    let update: LiveUpdate?
    let ranges: [Double]

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Distance (m), last 20 s").font(.caption).foregroundStyle(.secondary)
            Canvas { context, size in
                guard let near = ranges.first, let far = ranges.last, far > near else { return }
                let y = { (r: Double) in size.height * (1 - (r - near) / (far - near)) }
                if let image = update?.image {
                    context.draw(Image(decorative: image, scale: 1).interpolation(.none),
                                 in: CGRect(origin: .zero, size: size))
                }
                for metre in 1...5 {
                    var line = Path()
                    line.move(to: CGPoint(x: 0, y: y(Double(metre))))
                    line.addLine(to: CGPoint(x: size.width, y: y(Double(metre))))
                    context.stroke(line, with: .color(.secondary.opacity(0.35)), lineWidth: 0.5)
                    context.draw(Text("\(metre)").font(.caption2).foregroundStyle(.secondary),
                                 at: CGPoint(x: 8, y: y(Double(metre)) - 7))
                }
                guard let track = update?.track else { return }
                let width = size.width / Double(LiveProcessor.columns)
                var path = Path(), drawing = false
                for (i, distance) in track.enumerated() {
                    guard let distance else { drawing = false; continue }
                    let point = CGPoint(x: Double(LiveProcessor.columns - track.count + i) * width, y: y(distance))
                    if drawing { path.addLine(to: point) } else { path.move(to: point) }
                    drawing = true
                }
                context.stroke(path, with: .color(.orange), lineWidth: 3)
            }
            .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
            .clipShape(RoundedRectangle(cornerRadius: 12))
            .accessibilityLabel("Plot of distance against time")
        }
    }
}
