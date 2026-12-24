import Foundation

/// A download that ended early. With `resumeData` the next attempt continues where this one stopped.
struct DownloadStopped: LocalizedError {
    let resumeData: Data?
    let message: String

    var errorDescription: String? { message }
}

/// Downloads one file at a time per call. Cancelling the calling task stops the transfer and throws `DownloadStopped`.
final class ModelDownloader: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    private struct Transfer {
        let target: URL
        let progress: @Sendable (Int64) -> Void
        let continuation: CheckedContinuation<Void, Error>
        var failure: DownloadStopped?
    }

    private var session: URLSession!
    private let lock = NSLock()
    private var transfers: [Int: Transfer] = [:]

    init(configuration: URLSessionConfiguration = .default) {
        super.init()
        session = URLSession(configuration: configuration, delegate: self, delegateQueue: nil)
    }

    /// The session keeps its delegate alive until it is told to stop.
    func invalidate() { session.invalidateAndCancel() }

    /// Moves the finished file to `target`. `progress` gets the bytes received so far.
    func download(
        _ url: URL, resumeData: Data? = nil, to target: URL, progress: @escaping @Sendable (Int64) -> Void
    ) async throws {
        let task = resumeData.map(session.downloadTask(withResumeData:)) ?? session.downloadTask(with: url)
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                lock.withLock {
                    transfers[task.taskIdentifier] = Transfer(target: target, progress: progress, continuation: continuation)
                }
                task.resume()
                // `onCancel` may have run before the task started.
                if Task.isCancelled { task.cancel { _ in } }
            }
        } onCancel: {
            // The resume data also arrives in `didCompleteWithError`.
            task.cancel { _ in }
        }
    }

    func urlSession(
        _ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64
    ) {
        lock.withLock { transfers[downloadTask.taskIdentifier]?.progress }?(totalBytesWritten)
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        guard let target = lock.withLock({ transfers[downloadTask.taskIdentifier]?.target }) else { return }
        var failure: DownloadStopped?
        let status = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? 200
        if !(200..<300).contains(status) {
            failure = DownloadStopped(resumeData: nil, message: "The server answered with error \(status).")
        } else {
            do {
                // The system deletes `location` as soon as this method returns.
                try FileManager.default.moveItem(at: location, to: target)
            } catch {
                failure = DownloadStopped(resumeData: nil, message: error.localizedDescription)
            }
        }
        lock.withLock { transfers[downloadTask.taskIdentifier]?.failure = failure }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard let transfer = lock.withLock({ transfers.removeValue(forKey: task.taskIdentifier) }) else { return }
        if let error = error as NSError? {
            let resumeData = error.userInfo[NSURLSessionDownloadTaskResumeData] as? Data
            transfer.continuation.resume(
                throwing: DownloadStopped(resumeData: resumeData, message: error.localizedDescription))
        } else if let failure = transfer.failure {
            transfer.continuation.resume(throwing: failure)
        } else {
            transfer.continuation.resume()
        }
    }
}
