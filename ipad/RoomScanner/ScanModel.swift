import AVFoundation
import SwiftUI

@MainActor
final class ScanModel: ObservableObject {
    enum Phase { case idle, scanning, saving }

    @Published private(set) var phase = Phase.idle
    @Published private(set) var status = ScanStatus()
    @Published private(set) var preview = CloudView.Cloud()
    @Published private(set) var scans = SavedScan.all()
    @Published var shown: SavedScan?                   // the scan that is shown in 3D
    @Published private(set) var rebuilt: Double?       // 0 to 1 while the cloud is built again with better positions
    @Published var message: String?
    @AppStorage("voxelSize") var voxelSize = 0.01      // m

    let scanner = Scanner()

    func start() async {
        guard Scanner.isSupported else {
            message = "This device has no LiDAR scanner."
            return
        }
        guard await AVCaptureDevice.requestAccess(for: .video) else {
            message = "Camera access is off. Turn it on in Settings > Privacy & Security > Camera."
            return
        }
        status = ScanStatus()
        preview = CloudView.Cloud(size: Float(voxelSize), version: preview.version + 1)
        phase = .scanning
        UIApplication.shared.isIdleTimerDisabled = true
        scanner.start(voxelSize: Float(voxelSize)) { [weak self] status in
            Task { @MainActor in if self?.phase == .scanning { self?.status = status } }
        } preview: { [weak self] part in
            Task { @MainActor in
                guard let self, self.phase == .scanning else { return }
                self.preview = CloudView.Cloud(points: part.points, size: part.size, version: self.preview.version + 1)
            }
        }
    }

    func cancel() {
        scanner.cancel()
        end()
    }

    func finish() async {
        phase = .saving
        rebuilt = nil
        defer { end() }
        guard let result = await scanner.finish(progress: { part in Task { @MainActor [weak self] in self?.rebuilt = part } }) else {
            message = "Nothing was scanned. Move slowly and point at surfaces 0.5 to 4 m away."
            return
        }
        do {
            let scan = try await Task.detached(priority: .userInitiated) { try SavedScan.save(result) }.value
            scans = SavedScan.all()
            shown = scan
        } catch {
            message = "The scan could not be saved: \(error.localizedDescription)"
        }
    }

    private func end() {
        UIApplication.shared.isIdleTimerDisabled = false
        phase = .idle
        preview = CloudView.Cloud(version: preview.version + 1)
    }

    func delete(_ scan: SavedScan) {
        scan.delete()
        scans = SavedScan.all()
    }
}
