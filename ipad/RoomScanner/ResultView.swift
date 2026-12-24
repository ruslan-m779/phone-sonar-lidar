import SwiftUI

/// A saved scan in 3D.
struct ResultView: View {
    let scan: SavedScan
    let close: () -> Void
    @State private var cloud: CloudView.Cloud?
    @State private var problem: String?
    @State private var colour = CloudColour.camera
    @State private var hidesNearWalls = true
    @State private var cut = 1.0
    @State private var preset = CloudView.Preset.corner
    @State private var presetVersion = 0

    var body: some View {
        ZStack(alignment: .bottom) {
            Color(red: 0.075, green: 0.08, blue: 0.09).ignoresSafeArea()
            if let cloud {
                CloudView(cloud: cloud, colour: colour, hidesNearWalls: hidesNearWalls, cut: cut, preset: preset, presetVersion: presetVersion)
                    .ignoresSafeArea()
                controls
            } else if let problem {
                ContentUnavailableView("The scan cannot be opened", systemImage: "exclamationmark.triangle", description: Text(problem))
            } else {
                ProgressView("Opening the scan").frame(maxHeight: .infinity)
            }
        }
        .environment(\.colorScheme, .dark)
        .navigationTitle("\(scan.info.pointCount.formatted()) points")
        .navigationBarTitleDisplayMode(.inline)
        .toolbarColorScheme(.dark, for: .navigationBar)
        .toolbarBackground(.visible, for: .navigationBar)
        .toolbar {
            ToolbarItem(placement: .cancellationAction) { Button("Done", action: close) }
            ToolbarItem(placement: .primaryAction) { ShareLink(items: scan.files) }
        }
        .task {
            let url = scan.cloud
            do {
                let points = try await Task.detached(priority: .userInitiated) { try PLY.points(Data(contentsOf: url)) }.value
                cloud = CloudView.Cloud(points: points, size: Float(scan.info.voxelSize), version: 1)
            } catch { problem = error.localizedDescription }
        }
    }

    private var controls: some View {
        VStack(spacing: 14) {
            HStack(spacing: 20) {
                HStack {
                    Button("3D") { go(.corner) }
                    Button("Above") { go(.above) }
                    Button("Inside") { go(.inside) }
                }
                .buttonStyle(.bordered)
                Picker("Colour", selection: $colour) { ForEach(CloudColour.allCases) { Text($0.name).tag($0) } }
                    .pickerStyle(.segmented).frame(width: 260)
                Toggle("Hide near walls", isOn: $hidesNearWalls).fixedSize()
            }
            HStack(spacing: 12) {
                Text("Cut off from above")
                Slider(value: $cut, in: 0.05...1).frame(maxWidth: 420).accessibilityLabel("Cut off from above")
            }
        }
        .padding(16).background(.regularMaterial, in: RoundedRectangle(cornerRadius: 20)).padding(.bottom, 12)
    }

    private func go(_ p: CloudView.Preset) {
        preset = p
        presetVersion += 1
    }
}
