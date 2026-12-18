import Foundation

/// A file's repository-relative path is also its location inside the installed model.
struct ModelTransferFile: Codable {
    let path: String
    let url: URL
    let size: Int64?
    let revision: String?

    static func validPath(_ path: String) -> Bool {
        !path.contains("\\") && path.split(separator: "/", omittingEmptySubsequences: false)
            .allSatisfy { !$0.isEmpty && $0 != "." && $0 != ".." }
    }

    static func manifest(repo: String, source: ModelSource, catalogRepo: String) async throws -> [Self] {
        func json<T: Decodable>(_ url: URL, _ type: T.Type) async throws -> T {
            let (data, response) = try await URLSession.shared.data(from: url)
            guard (response as? HTTPURLResponse)?.statusCode == 200 else { throw ModelScopeError.invalidResponse }
            return try JSONDecoder().decode(type, from: data)
        }

        struct HubListing: Decodable {
            struct File: Decodable { let rfilename: String; let size: Int64? }
            let sha: String
            let siblings: [File]
        }

        if source == .huggingFace {
            let host = URL(string: "https://huggingface.co")!
            let listing = try await json(host.appendingPathComponent("api/models/\(repo)/revision/main")
                .appending(queryItems: [.init(name: "blobs", value: "true")]), HubListing.self)
            let base = host.appendingPathComponent("\(repo)/resolve/\(listing.sha)")
            return try listing.siblings.filter { $0.rfilename.contains(".") }.map { file in
                guard validPath(file.rfilename) else { throw ModelScopeError.invalidData }
                return Self(path: file.rfilename, url: base.appendingPathComponent(file.rfilename),
                            size: file.size, revision: listing.sha)
            }
        }

        let base = URL(string: "https://modelscope.cn/api/v1/models")!.appendingPathComponent(catalogRepo)
        var roots = [""], visited = Set<String>(), result: [Self] = []
        while let root = roots.popLast() {
            try Task.checkCancellation()
            guard visited.insert(root).inserted else { throw ModelScopeError.invalidData }
            let listURL = base.appendingPathComponent("repo/files").appending(queryItems: [
                .init(name: "Root", value: root), .init(name: "Revision", value: "master")])
            let files = try await json(listURL, ModelResponse.self).data.files
            for file in files {
                guard validPath(file.path), file.size >= 0 || file.type == "tree" else { throw ModelScopeError.invalidData }
                if file.type == "tree" { roots.append(file.path); continue }
                guard file.type == "blob" else { continue }
                let url: URL
                if source == .modeler {
                    url = URL(string: "https://modelers.cn/coderepo/web/v1/file")!
                        .appendingPathComponent("\(repo)/main/media/\(file.path)")
                } else {
                    url = base.appendingPathComponent("repo").appending(queryItems: [
                        .init(name: "Revision", value: file.revision.isEmpty ? "master" : file.revision),
                        .init(name: "FilePath", value: file.path)])
                }
                result.append(Self(path: file.path, url: url, size: Int64(file.size), revision: file.revision))
            }
        }
        return result
    }
}
