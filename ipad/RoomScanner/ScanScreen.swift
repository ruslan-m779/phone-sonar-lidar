import RealityKit
import SwiftUI

/// During the scan: the camera with the surfaces found so far on top, and the growing cloud in a corner.
struct ScanScreen: View {
    @ObservedObject var model: ScanModel

    var body: some View {
        ZStack {
            CameraView(scanner: model.scanner).ignoresSafeArea()
            VStack {
                Text(title).font(.title2.bold()).multilineTextAlignment(.center)
                    .padding(.horizontal, 24).padding(.vertical, 14)
                    .background(.regularMaterial, in: Capsule())
                Spacer()
                HStack(alignment: .bottom) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("\(model.status.points.formatted()) points").font(.headline).monospacedDigit()
                        Text(Duration.seconds(Int(model.status.seconds)).formatted(.time(pattern: .minuteSecond))).monospacedDigit()
                        if model.status.jumps > 0 { 
                            Text(model.status.canRepair ? "Position corrected \(model.status.jumps)×: repaired at the end" : "Position corrected \(model.status.jumps)×: scan again")
                                .foregroundStyle(.orange).frame(maxWidth: 190, alignment: .leading)
                        }
                    }
                    .padding(16).background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16))
                    Spacer(minLength: 12)
                    HStack(spacing: 16) {
                        Button("Cancel", action: model.cancel).buttonStyle(.bordered).background(.regularMaterial, in: Capsule())
                        Button { Task { await model.finish() } } label: { Text("Finish").bold().fixedSize().padding(.horizontal, 24) }
                            .buttonStyle(.borderedProminent).disabled(!model.status.hasStarted)
                    }
                    .buttonBorderShape(.capsule).controlSize(.large)
                    Spacer(minLength: 12)
                    CloudView(cloud: model.preview, preset: .corner, isInteractive: false)
                        .frame(width: 260, height: 220).clipShape(RoundedRectangle(cornerRadius: 16))
                }
            }
            .padding(24)
            if model.phase == .saving {
                Group {
                    if let part = model.rebuilt {
                        ProgressView("Correcting the positions", value: part).frame(width: 300)
                    } else {
                        ProgressView("Making the point cloud")
                    }
                }
                .font(.title2).padding(40).background(.regularMaterial, in: RoundedRectangle(cornerRadius: 20))
            }
        }
    }

    private var title: String {
        if let advice = model.status.advice { return advice }
        return model.status.hasStarted ? "Walk slowly, and tilt down and up" : "Hold still: finding the position"
    }
}

/// ARKit's camera picture. The coloured mesh shows which surfaces the LiDAR has already seen.
private struct CameraView: UIViewRepresentable {
    let scanner: Scanner

    #if targetEnvironment(simulator)
    func makeUIView(context: Context) -> UIView {
        let view = UIView()
        view.backgroundColor = .darkGray
        return view
    }
    func updateUIView(_ view: UIView, context: Context) {}
    #else
    func makeUIView(context: Context) -> ARView {
        let view = ARView(frame: .zero, cameraMode: .ar, automaticallyConfigureSession: false)
        view.session = scanner.session
        view.debugOptions.insert(.showSceneUnderstanding)
        view.renderOptions.formUnion([.disableMotionBlur, .disableDepthOfField, .disableHDR, .disableGroundingShadows])
        return view
    }
    func updateUIView(_ view: ARView, context: Context) {}
    #endif
}
