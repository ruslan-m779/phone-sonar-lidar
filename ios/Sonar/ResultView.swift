import Charts
import SwiftUI

/// Graphs of a finished live session: distance and velocity against time.
struct ResultView: View {
    let result: WalkResult
    @Environment(\.dismiss) private var dismiss
    @State private var selected: Double?        // time under the finger, s

    var body: some View {
        NavigationStack {
            Group {
                if result.nearest == nil {
                    ContentUnavailableView("No motion seen", systemImage: "figure.stand",
                                           description: Text("Nobody was detected during this session."))
                } else {
                    ScrollView {
                        VStack(alignment: .leading, spacing: 20) {
                            numbers
                            Text(readout).font(.callout).monospacedDigit().foregroundStyle(.secondary)
                            distanceChart
                            velocityChart
                            Text("The sonar measures how far away you are, not in which direction. The velocity is "
                                 + "averaged over 2 s and only shows movement towards or away from the phone.")
                                .font(.footnote).foregroundStyle(.secondary)
                        }
                        .padding()
                    }
                }
            }
            .navigationTitle("Your walk")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("Done") { dismiss() } }
        }
    }

    // MARK: - Numbers

    private var numbers: some View {
        Grid(horizontalSpacing: 12, verticalSpacing: 12) {
            GridRow {
                number("Nearest", result.nearest, "m", 1)
                number("Farthest", result.farthest, "m", 1)
            }
            GridRow {
                number("Typical speed", result.typicalSpeed, "m/s", 2)
                number("Time moving", result.movingTime, "s", 0)
            }
        }
    }

    private func number(_ title: String, _ value: Double?, _ unit: String, _ digits: Int) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.subheadline).foregroundStyle(.secondary)
            Text(value.map { "\(text($0, digits)) \(unit)" } ?? "–").font(.title2.bold()).monospacedDigit()
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
        .accessibilityElement(children: .combine)
    }

    private func text(_ value: Double, _ digits: Int) -> String {
        value.formatted(.number.precision(.fractionLength(digits)))
    }

    /// Values under the finger.
    private var readout: String {
        guard let selected else { return "Touch a graph to read its values." }
        let i = min(max(0, Int((selected / result.period).rounded())), result.path.count - 1)
        var parts = ["\(text(Double(i) * result.period, 1)) s"]
        parts.append(result.path[i].map { "\(text($0, 2)) m" } ?? "nobody seen")
        if let v = result.velocity[i] {
            parts.append(abs(v) < 0.05 ? "standing" : "\(text(abs(v), 2)) m/s \(v > 0 ? "away" : "towards")")
        }
        return parts.joined(separator: "  ·  ")
    }

    // MARK: - Graphs

    private struct Point: Identifiable {
        let id: Int
        let time: Double
        let value: Double
        var moving = true
        var run = 0                             // a new run starts after every gap or change of state
    }

    /// At most 600 points: more cannot be told apart on the screen.
    private var stride: Int { max(1, result.path.count / 600) }

    private func points(_ values: [Double?]) -> [Point] {
        var out: [Point] = [], run = 0
        for i in Swift.stride(from: 0, to: values.count, by: stride) {
            guard let value = values[i] else { run += 1; continue }
            let time = Double(i) * result.period, moving = result.moving[i]
            if let last = out.last, last.run == run, last.moving != moving {
                run += 1
                // Join the two runs, so the line has no hole where the state changes.
                out.append(Point(id: out.count, time: last.time, value: last.value, moving: moving, run: run))
            }
            out.append(Point(id: out.count, time: time, value: value, moving: moving, run: run))
        }
        return out
    }

    private var distanceChart: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Distance from the phone (m)").font(.headline)
            Chart {
                ForEach(points(result.edge)) { p in
                    PointMark(x: .value("Time", p.time), y: .value("Distance", p.value))
                        .symbolSize(5).foregroundStyle(by: .value("Line", "Single chirps"))
                }
                ForEach(points(result.path)) { p in
                    LineMark(x: .value("Time", p.time), y: .value("Distance", p.value), series: .value("Run", p.run))
                        .lineStyle(StrokeStyle(lineWidth: 3, lineCap: .round))
                        .foregroundStyle(by: .value("Line", p.moving ? "Moving" : "Last seen"))
                }
                marker
            }
            .chartForegroundStyleScale(["Moving": Color.orange, "Last seen": Color.blue,
                                        "Single chirps": Color.secondary.opacity(0.5)])
            .chartYScale(domain: 0...5.5)
            .chartYAxis { AxisMarks(values: [0, 1, 2, 3, 4, 5]) }
            .modifier(TimeAxis(duration: result.duration, selected: $selected))
            .frame(height: 260)
        }
    }

    private var velocityChart: some View {
        let values = points(result.velocity)
        let top = max(0.5, (values.map { abs($0.value) }.max() ?? 0) * 1.1)
        return VStack(alignment: .leading, spacing: 6) {
            Text("Velocity (m/s)").font(.headline)
            Text("Above zero: away from the phone. Below zero: towards it.")
                .font(.subheadline).foregroundStyle(.secondary)
            Chart {
                RuleMark(y: .value("Velocity", 0)).lineStyle(StrokeStyle(lineWidth: 1)).foregroundStyle(Color.secondary)
                ForEach(values) { p in
                    LineMark(x: .value("Time", p.time), y: .value("Velocity", p.value), series: .value("Run", p.run))
                        .lineStyle(StrokeStyle(lineWidth: 3, lineCap: .round))
                        .foregroundStyle(.orange)
                }
                marker
            }
            .chartYScale(domain: -top...top)
            .chartYAxis { AxisMarks(values: .stride(by: top > 1 ? 0.5 : 0.25)) }
            .modifier(TimeAxis(duration: result.duration, selected: $selected))
            .frame(height: 220)
        }
    }

    /// The same time in both graphs.
    @ChartContentBuilder private var marker: some ChartContent {
        if let selected {
            RuleMark(x: .value("Time", min(max(0, selected), result.duration)))
                .lineStyle(StrokeStyle(lineWidth: 1)).foregroundStyle(Color.primary)
        }
    }
}

private struct TimeAxis: ViewModifier {
    let duration: Double
    @Binding var selected: Double?

    func body(content: Content) -> some View {
        content
            .chartXScale(domain: 0...duration)
            .chartXAxisLabel("Time (s)")
            .chartXSelection(value: $selected)
    }
}
