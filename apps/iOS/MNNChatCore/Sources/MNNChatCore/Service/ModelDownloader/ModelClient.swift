//
//  ModelClient.swift
//  MNNLLMiOS
//
//  Created by 游薪渝(揽清) on 2025/7/4.
//

import Foundation
/// Loads the catalog and starts system-managed model downloads.
class ModelClient {
    static let shared = ModelClient()
    private let AliCDNURL = "https://meta.alicdn.com/data/mnn/apis/model_market.json"

    /// ModelScope determines membership and dates. The older index supplies optional
    /// translations, capability tags and verified repository IDs for other download sources.
    func getModelInfo() async throws -> TBDataResponse {
        let cache = try FileManager.default.url(for: .cachesDirectory, in: .userDomainMask,
                                               appropriateFor: nil, create: true)
            .appendingPathComponent("MNNModelMarket", isDirectory: true)
        let market = ModelScopeMarket(session: .shared,
                                      seedURL: Bundle.module.url(forResource: "ModelScopeFormats", withExtension: "json"),
                                      cacheDirectory: cache)
        async let labels = catalogLabels(cache: cache)
        let repositories = try await market.models()
        let curated = await labels
        var byID: [String: ModelInfo] = [:]
        for model in curated?.models ?? [] {
            if let id = model.sources?["ModelScope"] { byID[id] = model }
        }
        let models = repositories.map { repo -> ModelInfo in
            let label = byID[repo.id]
            var sources = label?.sources ?? [:]
            sources["ModelScope"] = repo.id
            let tags = (repo.tasks ?? []) + (repo.tags ?? []).compactMap {
                $0.hasPrefix("custom_tag:") ? String($0.dropFirst("custom_tag:".count)) : nil
            }
            var model = ModelInfo(modelName: repo.name, tags: label?.tags ?? tags,
                                  categories: label?.categories ?? repo.tasks, size_gb: label?.size_gb,
                                  file_size: repo.file_size.map(Double.init) ?? label?.file_size,
                                  vendor: label?.vendor, sources: sources, tagTranslations: label?.tagTranslations)
            model.catalogUpdatedAt = repo.updatedAt
            return model
        }
        return TBDataResponse(tagTranslations: curated?.tagTranslations ?? [:], quickFilterTags: curated?.quickFilterTags,
                              models: models, metadata: nil)
    }

    private func catalogLabels(cache: URL) async -> TBDataResponse? {
        let file = cache.appendingPathComponent("labels.json")
        let request = URLRequest(url: URL(string: AliCDNURL)!, timeoutInterval: 6)
        if let (data, response) = try? await URLSession.shared.data(for: request),
           (response as? HTTPURLResponse)?.statusCode == 200,
           let labels = try? JSONDecoder().decode(TBDataResponse.self, from: data) {
            try? FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
            try? data.write(to: file, options: .atomic)
            return labels
        }
        guard let data = try? Data(contentsOf: file) else { return nil }
        return try? JSONDecoder().decode(TBDataResponse.self, from: data)
    }

    func downloadModel(model: ModelInfo, progress: @escaping (Double) -> Void) async throws {
        try await BackgroundModelDownloads.shared.run(model, progress: progress)
    }

    @MainActor
    func cancelDownload(for modelId: String) async {
        if let name = modelId.split(separator: "/").last {
            let downloads = BackgroundModelDownloads.shared
            let job = downloads.jobs.values.first { $0.repo == modelId || $0.name == name }
            if let job { downloads.pause(job.name) }
        }
    }

    @MainActor
    func discardPartialDownload(for model: ModelInfo) async {
        BackgroundModelDownloads.shared.discard(model.modelName)
        let fileManager = FileManager.default
        guard let documents = fileManager.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
        let downloads = documents.appendingPathComponent(".downloads", isDirectory: true)
        let prefix = "model_\(model.id.stableHash)_"
        for name in (try? fileManager.contentsOfDirectory(atPath: downloads.path)) ?? [] where name.hasPrefix(prefix) {
            try? fileManager.removeItem(at: downloads.appendingPathComponent(name))
        }
        guard model.vendor != "Local", !ModelStorageManager.shared.isModelDownloaded(model.modelName) else { return }
        try? fileManager.removeItem(atPath: model.localPath)
    }

}

/// NetworkError - Enumeration of network-related errors
///
/// This enum defines the various error conditions that can occur during
/// network operations and model downloads.
///
/// Error Cases:
/// - invalidResponse: HTTP response is invalid or has non-200 status code
/// - invalidData: Data received is corrupted or cannot be decoded
/// - downloadFailed: Download operation failed due to network or file system issues
/// - unknown: Unexpected error occurred during network operation
enum NetworkError: Error {
    case invalidResponse
    case invalidData
    case downloadFailed
    case unknown
}
