import MetalKit
import SwiftUI

/// Shows a point cloud and turns it with the fingers: one finger turns, two move, pinch zooms, double tap resets.
struct CloudView: UIViewRepresentable {
    enum Preset { case corner, above, inside }

    /// A cloud with a number, so that the view notices a new one without comparing a million points.
    struct Cloud {
        var points: [CloudPoint] = []
        var size: Float = 0.01
        var version = 0
    }

    var cloud: Cloud
    var colour = CloudColour.camera
    var hidesNearWalls = true
    /// Height of the cut, 0 at the lowest and 1 at the highest point.
    var cut: Double = 1
    var preset = Preset.corner
    var presetVersion = 0                  // changes with every tap on a preset
    var isInteractive = true

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView()
        view.preferredFramesPerSecond = 60
        context.coordinator.renderer = CloudRenderer(view: view)
        assert(context.coordinator.renderer != nil, "Metal does not work")
        view.delegate = context.coordinator.renderer
        let coordinator = context.coordinator
        coordinator.renderer?.resized = { [weak coordinator] in coordinator?.refit() }
        if isInteractive { context.coordinator.attach(to: view) }
        view.isAccessibilityElement = true
        view.accessibilityLabel = "3D point cloud"
        return view
    }

    func updateUIView(_ view: MTKView, context: Context) {
        let c = context.coordinator
        guard let r = c.renderer else { return }
        if c.version != cloud.version {
            let first = c.version == nil || r.high == .one
            c.version = cloud.version
            r.show(cloud.points, size: cloud.size)
            if first || !isInteractive { c.go(to: preset) }
        }
        if c.presetVersion != presetVersion {
            c.presetVersion = presetVersion
            c.go(to: preset)
        }
        if r.colour != colour { r.colour = colour }
        if r.hidesNearWalls != hidesNearWalls { r.hidesNearWalls = hidesNearWalls }
        let height = cut >= 1 ? .infinity : r.low.y + Float(cut) * (r.high.y - r.low.y)
        if r.cut != height { r.cut = height }
    }

    final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        var renderer: CloudRenderer?
        var version: Int?, presetVersion = 0
        private var preset = Preset.corner
        private var untouched = true                       // the user has not turned the cloud yet

        func attach(to view: UIView) {
            let turn = UIPanGestureRecognizer(target: self, action: #selector(turn(_:)))
            turn.maximumNumberOfTouches = 1
            let move = UIPanGestureRecognizer(target: self, action: #selector(move(_:)))
            move.minimumNumberOfTouches = 2
            let pinch = UIPinchGestureRecognizer(target: self, action: #selector(pinch(_:)))
            let reset = UITapGestureRecognizer(target: self, action: #selector(reset(_:)))
            reset.numberOfTapsRequired = 2
            for g in [turn, move, pinch, reset] as [UIGestureRecognizer] {
                g.delegate = self
                view.addGestureRecognizer(g)
            }
        }

        func go(to preset: Preset) {
            guard let r = renderer else { return }
            self.preset = preset
            untouched = true
            let middle = (r.low + r.high) / 2, size = r.high - r.low, reach = 1.05 * max(1, simd_length(size)) / min(1, r.aspect)      // fits upright, too
            switch preset {
            case .corner: r.orbit = Orbit(target: middle, yaw: 0.6, pitch: 0.75, distance: reach)
            case .above: r.orbit = Orbit(target: middle, yaw: (size.x >= size.z) == (r.aspect >= 1) ? 0 : .pi / 2, pitch: 1.5, distance: reach)
            // The eye almost in the middle of the room: turning then looks around.
            case .inside: r.orbit = Orbit(target: SIMD3(middle.x, r.low.y + min(1.5, 0.6 * size.y), middle.z), yaw: 0, pitch: 0, distance: 0.05)
            }
        }

        /// The iPad was turned: fit the room again, unless the user has chosen a view.
        func refit() { if untouched, version != nil { go(to: preset) } }

        @objc private func turn(_ g: UIPanGestureRecognizer) {
            guard let r = renderer else { return }
            untouched = false
            let t = g.translation(in: g.view)
            g.setTranslation(.zero, in: g.view)
            // From inside the picture follows the finger, from outside the room does.
            let speed: Float = r.orbit.distance < 0.5 ? 0.003 : 0.006
            r.orbit.yaw -= speed * Float(t.x)
            r.orbit.pitch = min(1.55, max(-1.55, r.orbit.pitch + speed * Float(t.y)))
        }

        @objc private func move(_ g: UIPanGestureRecognizer) {
            guard let r = renderer, let view = g.view else { return }
            untouched = false
            let t = g.translation(in: view)
            g.setTranslation(.zero, in: view)
            let metres = 2 * tan(Orbit.fieldOfView / 2) * max(0.7, r.orbit.distance) / Float(max(1, view.bounds.height))
            r.orbit.target += metres * (-Float(t.x) * r.orbit.right + Float(t.y) * r.orbit.up)
        }

        @objc private func pinch(_ g: UIPinchGestureRecognizer) {
            guard let r = renderer else { return }
            untouched = false
            r.orbit.distance = min(60, max(0.05, r.orbit.distance / Float(g.scale)))
            g.scale = 1
        }

        @objc private func reset(_ g: UITapGestureRecognizer) { go(to: preset) }

        func gestureRecognizer(_ g: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith other: UIGestureRecognizer) -> Bool {
            !(g is UITapGestureRecognizer) && !(other is UITapGestureRecognizer)
        }
    }
}
