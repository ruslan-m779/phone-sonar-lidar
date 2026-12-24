import SwiftUI

@main
struct RoomScannerApp: App {
    @StateObject private var model = ScanModel()

    var body: some Scene {
        WindowGroup {
            HomeView(model: model)
                .fullScreenCover(isPresented: .constant(model.phase != .idle || model.shown != nil)) {
                    // Not pushed on the list: there, a swipe to the right goes back instead of turning the room.
                    if model.phase != .idle {
                        ScanScreen(model: model)
                    } else if let scan = model.shown {
                        NavigationStack { ResultView(scan: scan) { model.shown = nil } }
                    }
                }
        }
    }
}

struct HomeView: View {
    @ObservedObject var model: ScanModel
    @State private var doomed: SavedScan?

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Button { Task { await model.start() } } label: {
                        Label("Scan a room", systemImage: "viewfinder").font(.title2.bold()).frame(maxWidth: .infinity).padding(.vertical, 8)
                    }
                    .buttonStyle(.borderedProminent)
                    .listRowInsets(EdgeInsets()).listRowBackground(Color.clear)
                }
                Section {
                    Picker("Distance between points", selection: $model.voxelSize) {
                        Text("1 cm").tag(0.01)
                        Text("2 cm").tag(0.02)
                    }
                } footer: {
                    Text("1 cm for a room, 2 cm for several rooms. Switch on the lights. Hold the iPad at elbow height, walk slowly around the room and tilt it down to the floor and up to the ceiling. Stay 0.5 to 4 m away from surfaces.")
                }
                Section("Scans") {
                    if model.scans.isEmpty { Text("No scans yet").foregroundStyle(.secondary) }
                    ForEach(model.scans) { scan in
                        Button { model.shown = scan } label: {
                            VStack(alignment: .leading, spacing: 4) {
                                Text(scan.info.startedAt, format: .dateTime.day().month().year().hour().minute()).font(.headline)
                                Text("\(scan.info.pointCount.formatted()) points, \(Int(scan.info.seconds)) s" + (scan.info.repair?.applied == true ? ", positions corrected" : "") + (scan.info.simulated ? ", simulated" : ""))
                                    .foregroundStyle(.secondary)
                            }
                            .frame(maxWidth: .infinity, alignment: .leading).contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .swipeActions { Button("Delete") { doomed = scan }.tint(.red) }
                    }
                }
            }
            .navigationTitle("Room scanner")
        }
        .alert("Delete this scan?", isPresented: .init(get: { doomed != nil }, set: { if !$0 { doomed = nil } }), presenting: doomed) { scan in
            Button("Delete", role: .destructive) { model.delete(scan) }
            Button("Cancel", role: .cancel) {}
        } message: { _ in Text("This cannot be undone.") }
        .alert("Room scanner", isPresented: .init(get: { model.message != nil }, set: { if !$0 { model.message = nil } })) {
            Button("OK") {}
        } message: { Text(model.message ?? "") }
    }
}
