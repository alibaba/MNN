import Combine
import Foundation
import UIKit

@MainActor
public final class ModelDownloadAppDelegate: NSObject, UIApplicationDelegate {
    public func application(_ application: UIApplication, didFinishLaunchingWithOptions options: [UIApplication.LaunchOptionsKey: Any]? = nil) -> Bool {
        BackgroundModelDownloads.shared.connect()
        return true
    }

    public func application(_ application: UIApplication, handleEventsForBackgroundURLSession identifier: String,
                            completionHandler: @escaping () -> Void) {
        let downloads = BackgroundModelDownloads.shared
        guard identifier == downloads.identifier else { completionHandler(); return }
        downloads.backgroundCompletion = completionHandler
        downloads.connect()
    }
}

/// One system session owns all the files. Only the small manifest and completion ledger live in the app.
@MainActor
final class BackgroundModelDownloads: NSObject, @preconcurrency URLSessionDownloadDelegate {
    static let shared = BackgroundModelDownloads()
    let identifier = (Bundle.main.bundleIdentifier ?? "MNNChat") + ".model-downloads.v1"
    var backgroundCompletion: (() -> Void)?
    let changes = PassthroughSubject<String, Never>()
    enum Phase: String, Codable { case active, paused, failed }
    struct Job: Codable {
        let token: UUID
        let name: String
        let repo: String
        let catalogRepo: String
        let source: String
        var files: [ModelTransferFile] = []
        var complete: Set<Int> = []
        var phase = Phase.active
        var folder: URL { URL(fileURLWithPath: ModelInfo(modelName: name).localPath, isDirectory: true) }
        func key(_ index: Int) -> String { "\(token.uuidString)/\(index)" }
    }

    private let ledger = "MNN.backgroundModelJobs.v1"
    private(set) var jobs: [String: Job] = [:]
    private var tasks: [String: URLSessionDownloadTask] = [:]
    private var preparing: [String: Task<Void, Never>] = [:]
    private var bytes: [String: Int64] = [:]
    private var expected: [String: Int64] = [:]
    private var retries: [String: Int] = [:]
    private var lastNotification: [String: Date] = [:]
    private var waiters: [String: [CheckedContinuation<Void, Error>]] = [:]
    private var callbacks: [String: (Double) -> Void] = [:]
    private var connected = false
    private var connecting: Task<Void, Never>?
    private lazy var session: URLSession = {
        let config = URLSessionConfiguration.background(withIdentifier: identifier)
        config.isDiscretionary = false
        config.sessionSendsLaunchEvents = true
        config.httpMaximumConnectionsPerHost = 3
        return URLSession(configuration: config, delegate: self, delegateQueue: .main)
    }()

    override init() {
        super.init()
        if let data = UserDefaults.standard.data(forKey: ledger),
           let stored = try? JSONDecoder().decode([String: Job].self, from: data) { jobs = stored }
    }

    func connect() {
        guard !connected, connecting == nil else { return }
        connecting = Task {
            let existing = await session.allTasks
            for case let task as URLSessionDownloadTask in existing {
                guard let (job, index) = entry(task), !job.complete.contains(index) else { task.cancel(); continue }
                let key = job.key(index)
                tasks[key] = task
                bytes[key] = max(0, task.countOfBytesReceived)
                expected[key] = max(0, task.countOfBytesExpectedToReceive)
                if job.phase != .active, task.state == .running { task.suspend() }
            }
            connected = true
            connecting = nil
            for job in Array(jobs.values) where job.phase == .active { schedule(job) }
        }
    }

    func run(_ model: ModelInfo, progress: @escaping (Double) -> Void) async throws {
        connect()
        let name = model.modelName
        guard ModelTransferFile.validPath(name), !name.contains("/"), model.vendor != "Local",
              !jobs.values.contains(where: { $0.name != name && $0.phase == .active }) else { throw ModelScopeError.invalidData }
        var job = jobs[name] ?? Job(token: UUID(), name: name, repo: model.id,
                                    catalogRepo: model.sources?["ModelScope"] ?? model.id, source: model.downloadSource.rawValue)
        job.phase = .active
        jobs[name] = job
        persist()
        callbacks[name] = progress
        try await withCheckedThrowingContinuation { continuation in
            waiters[name, default: []].append(continuation)
            publish(job, force: true)
            if connected { schedule(job) }
        }
    }

    private func schedule(_ job: Job) {
        if !job.files.isEmpty {
            for index in job.files.indices where !job.complete.contains(index) {
                let key = job.key(index)
                let task = tasks[key] ?? session.downloadTask(with: job.files[index].url)
                task.taskDescription = key
                task.countOfBytesClientExpectsToReceive = job.files[index].size ?? NSURLSessionTransferSizeUnknown
                tasks[key] = task
                if task.state == .suspended { task.resume() }
            }
            publish(job, force: true)
            finishIfReady(job)
            return
        }
        guard preparing[job.name] == nil else { return }
        let assertion = UIApplication.shared.beginBackgroundTask(withName: "Prepare model download") {
            self.preparing[job.name]?.cancel()
        }
        preparing[job.name] = Task {
            defer { if assertion != .invalid { UIApplication.shared.endBackgroundTask(assertion) } }
            do {
                let files = try await ModelTransferFile.manifest(repo: job.repo, source: ModelSource(rawValue: job.source) ?? .modelScope, catalogRepo: job.catalogRepo)
                try Task.checkCancellation()
                guard !files.isEmpty, Set(files.map(\.path)).count == files.count else { throw ModelScopeError.invalidData }
                guard var current = jobs[job.name], current.token == job.token, current.phase == .active else { return }
                current.files = files
                // Reuse whole files already verified by the previous ModelScope downloader.
                let storage = ModelDownloadStorage()
                if job.source == ModelSource.modelScope.rawValue {
                    for (i, file) in files.enumerated() {
                        let dest = job.folder.appendingPathComponent(file.path)
                        guard let size = file.size, let revision = file.revision,
                              storage.isFileDownloaded(ModelFile(type: "blob", name: dest.lastPathComponent, path: file.path,
                                                                  size: Int(size), revision: revision), at: dest.deletingLastPathComponent().path)
                        else { continue }
                        current.complete.insert(i)
                    }
                }
                jobs[job.name] = current
                preparing[job.name] = nil
                persist()
                schedule(current)
            } catch {
                // A pause or discard can already have started a new attempt.
                if !Task.isCancelled || preparing[job.name]?.isCancelled == true {
                    preparing[job.name] = nil
                    if jobs[job.name]?.phase == .active { fail(job, error) }
                }
            }
        }
    }

    func progress(_ job: Job) -> Double {
        var done = 0.0, total = 0.0
        for (i, file) in job.files.enumerated() {
            let key = job.key(i)
            let size = Double(max(1, file.size ?? expected[key] ?? 1))
            total += size
            done += job.complete.contains(i) ? size : min(size, Double(bytes[key] ?? 0))
        }
        return total == 0 ? 0 : min(done / total, 0.9999)
    }

    func pause(_ name: String) {
        guard var job = jobs[name] else { return }
        job.phase = .paused
        jobs[name] = job
        preparing.removeValue(forKey: name)?.cancel()
        for i in job.files.indices {
            if let task = tasks[job.key(i)], task.state == .running { task.suspend() }
        }
        persist()
        resolve(name, .failure(ModelScopeError.downloadCancelled))
        publish(job, force: true)
    }

    func discard(_ name: String) {
        guard let job = jobs.removeValue(forKey: name) else { return }
        preparing.removeValue(forKey: name)?.cancel()
        cleanTasks(job)
        persist()
        resolve(name, .failure(ModelScopeError.downloadCancelled))
        changes.send(name)
    }

    private func cleanTasks(_ job: Job) {
        for i in job.files.indices {
            let key = job.key(i)
            tasks.removeValue(forKey: key)?.cancel()
            bytes[key] = nil
            expected[key] = nil
            retries[key] = nil
        }
        lastNotification[job.name] = nil
    }

    private func resolve(_ name: String, _ result: Result<Void, Error>) {
        callbacks[name] = nil
        for waiter in waiters.removeValue(forKey: name) ?? [] { waiter.resume(with: result) }
    }

    private func persist() {
        if let data = try? JSONEncoder().encode(jobs) { UserDefaults.standard.set(data, forKey: ledger) }
    }

    private func publish(_ job: Job, force: Bool = false) {
        let now = Date()
        guard force || now.timeIntervalSince(lastNotification[job.name] ?? .distantPast) >= 0.2 else { return }
        lastNotification[job.name] = now
        callbacks[job.name]?(progress(job))
        changes.send(job.name)
    }

    private func fail(_ original: Job, _ error: Error) {
        guard var job = jobs[original.name], job.token == original.token else { return }
        job.phase = .failed
        jobs[job.name] = job
        for i in job.files.indices {
            if let task = tasks[job.key(i)], task.state == .running { task.suspend() }
        }
        persist()
        resolve(job.name, .failure(error))
        publish(job, force: true)
    }

    private func finishIfReady(_ job: Job) {
        guard !job.files.isEmpty, job.complete.count == job.files.count else { return }
        do {
            try ModelConfigManager(modelPath: job.folder.path).applyDownloadedModelDefaults()
            ModelStorageManager.shared.markModelAsDownloaded(job.name)
            jobs[job.name] = nil
            persist()
            cleanTasks(job)
            resolve(job.name, .success(()))
            changes.send(job.name)
        } catch { fail(job, error) }
    }

    private func entry(_ task: URLSessionTask) -> (Job, Int)? {
        guard let key = task.taskDescription else { return nil }
        let parts = key.split(separator: "/")
        guard parts.count == 2, let id = UUID(uuidString: String(parts[0])), let i = Int(parts[1]),
              let job = jobs.values.first(where: { $0.token == id }), job.files.indices.contains(i) else { return nil }
        return (job, i)
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64,
                    totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64) {
        guard let (job, i) = entry(downloadTask) else { return }
        bytes[job.key(i)] = totalBytesWritten
        expected[job.key(i)] = totalBytesExpectedToWrite
        publish(job)
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        guard let (original, index) = entry(downloadTask), !original.complete.contains(index) else { return }
        var job = original
        do {
            guard (downloadTask.response as? HTTPURLResponse)?.statusCode == 200 else { throw ModelScopeError.invalidResponse }
            let file = job.files[index]
            if let expected = file.size {
                let actual = try location.resourceValues(forKeys: [.fileSizeKey]).fileSize
                guard actual.map(Int64.init) == expected else { throw ModelScopeError.invalidData }
            }
            let target = job.folder.appendingPathComponent(file.path)
            let fm = FileManager.default
            try fm.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            if fm.fileExists(atPath: target.path) {
                _ = try fm.replaceItemAt(target, withItemAt: location)
            } else { try fm.moveItem(at: location, to: target) }
            job.complete.insert(index)
            jobs[job.name] = job
            tasks[job.key(index)] = nil
            persist()
            publish(job, force: true)
            finishIfReady(job)
        } catch {
            tasks[job.key(index)] = nil
            bytes[job.key(index)] = nil
            fail(job, error)
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard let error, let (job, index) = entry(task), !job.complete.contains(index) else { return }
        let key = job.key(index)
        guard tasks[key] == nil || tasks[key]?.taskIdentifier == task.taskIdentifier else { return }
        tasks[key] = nil
        bytes[key] = nil
        if job.phase == .active, (retries[key] ?? 0) < 2, (error as? URLError)?.code != .cancelled {
            retries[key, default: 0] += 1
            let resume = (error as NSError).userInfo[NSURLSessionDownloadTaskResumeData] as? Data
            let next = resume.map(session.downloadTask(withResumeData:)) ?? session.downloadTask(with: job.files[index].url)
            next.taskDescription = key
            tasks[key] = next
            next.resume()
        } else if job.phase == .active { fail(job, error) }
    }

    func urlSessionDidFinishEvents(forBackgroundURLSession session: URLSession) {
        let completion = backgroundCompletion
        backgroundCompletion = nil
        completion?()
    }
}
