import SwiftUI

@main
struct SonarApp: App {
    var body: some Scene {
        WindowGroup { RootView() }
    }
}

struct RootView: View {
    @StateObject private var live = LiveModel()
    @StateObject private var recorder = RecorderModel()
    @StateObject private var scan = ScanModel()

    var body: some View {
        // All screens use the speaker and the microphone, so only one can run at a time.
        TabView {
            LiveView(model: live)
                .disabled(recorder.isBusy || scan.isBusy)
                .tabItem { Label("Live", systemImage: "dot.radiowaves.left.and.right") }
            ScanView(model: scan)
                .disabled(live.isBusy || recorder.isBusy)
                .tabItem { Label("Room", systemImage: "cube") }
            ContentView(model: recorder)
                .disabled(live.isBusy || scan.isBusy)
                .onAppear(perform: recorder.refresh)
                .tabItem { Label("Record", systemImage: "waveform") }
        }
    }
}
