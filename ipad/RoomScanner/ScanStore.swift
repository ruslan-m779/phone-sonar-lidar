import Foundation

/// Saved scans in the app's Documents folder: NAME.ply, NAME.json and NAME_poses.csv.
struct SavedScan: Identifiable, Hashable {
    var name: String
    var info: ScanInfo
    var id: String { name }
    static let folder = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    var cloud: URL { Self.folder.appendingPathComponent(name + ".ply") }
    var files: [URL] { [cloud, Self.folder.appendingPathComponent(name + ".json"), Self.folder.appendingPathComponent(name + "_poses.csv")] }

    static func == (a: SavedScan, b: SavedScan) -> Bool { a.name == b.name }
    func hash(into hasher: inout Hasher) { hasher.combine(name) }

    static func all() -> [SavedScan] {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let files = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        return files.filter { $0.pathExtension == "json" }.compactMap { url in
            guard let data = try? Data(contentsOf: url), let info = try? decoder.decode(ScanInfo.self, from: data) else { return nil }
            return SavedScan(name: url.deletingPathExtension().lastPathComponent, info: info)
        }.sorted { $0.info.startedAt > $1.info.startedAt }
    }

    static func save(_ result: ScanResult) throws -> SavedScan {
        let format = DateFormatter()
        format.locale = Locale(identifier: "en_US_POSIX")
        format.dateFormat = "yyyyMMdd_HHmmss"
        let scan = SavedScan(name: "room_" + format.string(from: result.info.startedAt), info: result.info)
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try PLY.data(result.points).write(to: scan.files[0], options: .atomic)
        try result.poses.write(to: scan.files[2], atomically: true, encoding: .utf8)
        // Last, because a scan is listed as soon as its JSON file exists.
        try encoder.encode(result.info).write(to: scan.files[1], options: .atomic)
        return scan
    }

    func delete() { for f in files { try? FileManager.default.removeItem(at: f) } }
}
