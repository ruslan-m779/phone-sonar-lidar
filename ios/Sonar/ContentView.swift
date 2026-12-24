import SwiftUI

struct ContentView: View {
    @ObservedObject var model: RecorderModel
    @State private var walk: WalkResult?

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Button(action: model.startOrStop) {
                        Text(buttonTitle).font(.title2.bold()).frame(maxWidth: .infinity)
                    }
                    .tint(model.isBusy ? .red : .accentColor)
                    ProgressView(value: meter).accessibilityLabel("Microphone level")
                        .listRowSeparator(.hidden, edges: .top)
                    if !model.message.isEmpty { Text(model.message).font(.footnote) }
                }
                Group {
                    signalSection
                    setupSection
                }
                .disabled(model.isBusy)
                recordingsSection
            }
            .navigationTitle("Record")
            .scrollDismissesKeyboard(.interactively)
            .sheet(item: $walk) { ResultView(result: $0) }
        }
    }

    private var signalSection: some View {
        Section("Signal") {
            Picker("Mode", selection: $model.settings.mode) {
                Text("Sweep (step 2)").tag(RecordingSettings.Mode.sweep)
                Text("Sonar pulses").tag(RecordingSettings.Mode.pulses)
            }
            if model.settings.mode == .pulses {
                number("From (Hz)", $model.settings.f0)
                number("To (Hz)", $model.settings.f1)
                number("Duration (s)", $model.settings.seconds)
            }
            LabeledContent("Amplitude \(model.settings.amplitude, format: .number.precision(.fractionLength(2)))") {
                Slider(value: $model.settings.amplitude, in: 0.05...0.9)
            }
        }
    }

    private var setupSection: some View {
        Section("Setup") {
            Stepper("Start delay: \(model.startDelay) s", value: $model.startDelay, in: 0...60, step: 5)
            Picker("Speaker channel", selection: $model.settings.speaker) {
                ForEach(RecordingSettings.Speaker.allCases, id: \.self) { Text($0.rawValue.capitalized) }
            }
            if !model.microphones.isEmpty {
                Picker("Microphone", selection: $model.settings.microphone) {
                    ForEach(model.microphones, id: \.self) { Text($0) }
                }
            }
            number("Room temp. (°C)", $model.settings.temperatureC)
            TextField("Notes (room, distance, movement)", text: $model.settings.notes, axis: .vertical)
        }
    }

    private var recordingsSection: some View {
        Section("Recordings") {
            if model.recordings.isEmpty { Text("None yet").foregroundStyle(.secondary) }
            ForEach(model.recordings) { recording in
                HStack {
                    // Shares all files of a recording together: the analysis needs them.
                    ShareLink(items: recording.files) {
                        Text(recording.json.deletingPathExtension().lastPathComponent)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    if let log = recording.log {
                        Button("Show graphs", systemImage: "chart.xyaxis.line") {
                            Task { walk = await Task.detached { try? WalkResult(savedLog: log) }.value }
                        }
                        .labelStyle(.iconOnly)
                    }
                }
                .buttonStyle(.borderless)
            }
            .onDelete(perform: model.delete)
        }
    }

    private func number(_ title: String, _ value: Binding<Double>) -> some View {
        LabeledContent(title) {
            TextField(title, value: value, format: .number.grouping(.never))
                .multilineTextAlignment(.trailing)
                .keyboardType(.decimalPad)
        }
    }

    private var buttonTitle: String {
        switch model.phase {
        case .idle: return "Start"
        case .countdown(let s): return "Starting in \(s) s (tap to cancel)"
        case .recording(let s): return "Recording, \(s) s left (tap to stop)"
        }
    }

    /// Meter from -60 dBFS (empty) to 0 dBFS (full).
    private var meter: Double {
        let db = 20 * log10(Double(max(model.level, 1e-6)))
        return min(1, max(0, (db + 60) / 60))
    }
}
