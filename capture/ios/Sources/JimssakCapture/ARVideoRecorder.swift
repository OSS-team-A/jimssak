#if os(iOS)
import ARKit
import AVFoundation
import CoreMedia
import CoreVideo
import Dispatch
import Foundation
import simd

/// A capture session owned by the iOS app. Keep one instance until stop completes.
///
/// On LiDAR devices the recorder also saves ARKit's smoothed scene depth (meters) and its
/// confidence map for recorded frames under `depth/`, and writes sidecar schema 2.
public final class ARVideoRecorder: NSObject, ARSessionDelegate {
    public let session = ARSession()
    private let queue = DispatchQueue(label: "com.jimssak.arkit-recorder")
    private var take: Take?
    private var captureFailure: Error?
    private var finishing = false

    /// True while the current recording saves LiDAR depth maps.
    public private(set) var isRecordingDepth = false

    /// Whether this device can record LiDAR depth (iPhone/iPad Pro with a LiDAR scanner).
    public static var supportsDepth: Bool {
        ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth)
    }

    #if arch(arm64)
    private static let depthFormat = "float16le"
    private static let depthExtension = "f16"
    #else
    private static let depthFormat = "float32le"
    private static let depthExtension = "f32"
    #endif

    public enum RecordingError: Error {
        case unsupportedDevice, missingCameraPermission, alreadyRecording, invalidRotation
        case noFrames, formatChanged, writerFailed, interrupted, trackingReset, outputExists
        case invalidDepthInterval
    }

    private struct Frame: Encodable {
        let frame_index: Int
        let timestamp_us: Int64
        let camera_to_world: [[Float]]
        let intrinsics: [[Float]]
        // Optional values are left out of the JSON when nil.
        let depth_file: String?
        let confidence_file: String?
        let depth_size_px: [Int]?
    }

    private struct Metadata: Encodable {
        let schema_version: Int
        let video_file = "capture.mov"
        let video_id: String
        let image_size_px: [Int]
        let pixel_rotation_ccw: Int
        let depth_format: String?
        let frames: [Frame]
    }

    private final class Take {
        let directory: URL
        let rotation: Int
        let depthEvery: Int
        let id = UUID().uuidString
        var writer: AVAssetWriter?
        var adaptor: AVAssetWriterInputPixelBufferAdaptor?
        var size: [Int] = []
        var timestamp: TimeInterval?
        var frames: [Frame] = []
        // Depth files are written on their own queue so the camera callback never waits on disk.
        let io = DispatchQueue(label: "com.jimssak.arkit-depth-writer")
        let pendingWrites = DispatchGroup()
        var ioError: Error?  // accessed only on `io`

        init(directory: URL, rotation: Int, depthEvery: Int) {
            self.directory = directory
            self.rotation = rotation
            self.depthEvery = depthEvery
        }

        var recordsDepth: Bool { depthEvery > 0 }
    }

    public override init() {
        super.init()
        session.delegate = self
        session.delegateQueue = queue
    }

    /// Record native camera pixels. Specify a fixed quarter-turn count for later viewing.
    /// Call from outside the session's delegate queue, after camera permission is granted.
    ///
    /// - Parameter depthEveryNthFrame: save the LiDAR depth of every n-th recorded frame
    ///   (1 = all, 2 = about 30 maps per second). 0 or a device without LiDAR records no depth.
    public func start(
        in directory: URL, pixelRotationCCW: Int = 0, depthEveryNthFrame: Int = 2
    ) throws {
        try queue.sync {
            guard take == nil, !finishing else { throw RecordingError.alreadyRecording }
            guard ARWorldTrackingConfiguration.isSupported else {
                throw RecordingError.unsupportedDevice
            }
            guard AVCaptureDevice.authorizationStatus(for: .video) == .authorized else {
                throw RecordingError.missingCameraPermission
            }
            guard (0...3).contains(pixelRotationCCW) else { throw RecordingError.invalidRotation }
            guard depthEveryNthFrame >= 0 else { throw RecordingError.invalidDepthInterval }
            guard !FileManager.default.fileExists(atPath: directory.path) else {
                throw RecordingError.outputExists
            }
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
            let depthEvery = Self.supportsDepth ? depthEveryNthFrame : 0
            if depthEvery > 0 {
                try FileManager.default.createDirectory(
                    at: directory.appendingPathComponent("depth"), withIntermediateDirectories: false
                )
            }
            captureFailure = nil
            take = Take(directory: directory, rotation: pixelRotationCCW, depthEvery: depthEvery)
            isRecordingDepth = depthEvery > 0
            let configuration = ARWorldTrackingConfiguration()
            configuration.worldAlignment = .gravity
            if depthEvery > 0 {
                configuration.frameSemantics.insert(.smoothedSceneDepth)
            }
            session.run(configuration, options: [.resetTracking, .removeExistingAnchors])
        }
    }

    /// Returns the folder only after both the movie and JSON have been finalized.
    public func stop(completion: @escaping (Result<URL, Error>) -> Void) {
        queue.async {
            guard let take = self.take else {
                self.deliver(.failure(self.captureFailure ?? RecordingError.noFrames), completion)
                return
            }
            self.take = nil
            self.isRecordingDepth = false
            self.session.pause()
            guard let writer = take.writer, let adaptor = take.adaptor, !take.frames.isEmpty else {
                take.writer?.cancelWriting()
                self.deliver(.failure(RecordingError.noFrames), completion)
                return
            }
            self.finishing = true
            adaptor.assetWriterInput.markAsFinished()
            writer.finishWriting {
                // Write camera.json only after every depth file is on disk.
                take.pendingWrites.notify(queue: self.queue) {
                    self.finishing = false
                    do {
                        guard writer.status == .completed else {
                            throw writer.error ?? RecordingError.writerFailed
                        }
                        if let error = take.io.sync(execute: { take.ioError }) { throw error }
                        let hasDepth = take.frames.contains { $0.depth_file != nil }
                        let metadata = Metadata(
                            schema_version: hasDepth ? 2 : 1,
                            video_id: take.id, image_size_px: take.size,
                            pixel_rotation_ccw: take.rotation,
                            depth_format: hasDepth ? Self.depthFormat : nil, frames: take.frames
                        )
                        let data = try JSONEncoder().encode(metadata)
                        try data.write(
                            to: take.directory.appendingPathComponent("camera.json"), options: .atomic
                        )
                        self.deliver(.success(take.directory), completion)
                    } catch {
                        self.deliver(.failure(error), completion)
                    }
                }
            }
        }
    }

    public func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard let take else { return }
        switch frame.camera.trackingState {
        case .normal: break
        case .limited(.relocalizing):
            fail(RecordingError.trackingReset)
            return
        default: return
        }
        do {
            try append(frame, to: take)
        } catch {
            fail(error)
        }
    }

    public func sessionWasInterrupted(_ session: ARSession) {
        fail(RecordingError.interrupted)
    }

    public func session(_ session: ARSession, didFailWithError error: Error) {
        fail(error)
    }

    private func append(_ frame: ARFrame, to take: Take) throws {
        let image = frame.capturedImage
        let size = [CVPixelBufferGetWidth(image), CVPixelBufferGetHeight(image)]
        if take.writer == nil {
            let writer = try AVAssetWriter(
                outputURL: take.directory.appendingPathComponent("capture.mov"), fileType: .mov
            )
            let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
                AVVideoCodecKey: AVVideoCodecType.h264,
                AVVideoWidthKey: size[0], AVVideoHeightKey: size[1],
                AVVideoCompressionPropertiesKey: [AVVideoAllowFrameReorderingKey: false],
            ])
            input.expectsMediaDataInRealTime = true
            let adaptor = AVAssetWriterInputPixelBufferAdaptor(
                assetWriterInput: input,
                sourcePixelBufferAttributes: [
                    kCVPixelBufferPixelFormatTypeKey as String: CVPixelBufferGetPixelFormatType(image),
                    kCVPixelBufferWidthKey as String: size[0],
                    kCVPixelBufferHeightKey as String: size[1],
                ]
            )
            guard writer.canAdd(input) else { throw RecordingError.writerFailed }
            writer.add(input)
            guard writer.startWriting() else { throw writer.error ?? RecordingError.writerFailed }
            writer.startSession(atSourceTime: .zero)
            take.writer = writer
            take.adaptor = adaptor
            take.size = size
        }
        let cameraSize = frame.camera.imageResolution
        guard take.size == size, Int(cameraSize.width) == size[0],
              Int(cameraSize.height) == size[1] else {
            throw RecordingError.formatChanged
        }
        if let writer = take.writer, writer.status == .failed {
            throw writer.error ?? RecordingError.writerFailed
        }
        guard let adaptor = take.adaptor, adaptor.assetWriterInput.isReadyForMoreMediaData else {
            return
        }
        let origin = take.timestamp ?? frame.timestamp
        let timestamp = Int64(((frame.timestamp - origin) * 1_000_000).rounded())
        if let previous = take.frames.last, timestamp <= previous.timestamp_us { return }
        let presentationTime = CMTime(value: timestamp, timescale: 1_000_000)
        guard adaptor.append(image, withPresentationTime: presentationTime) else {
            throw take.writer?.error ?? RecordingError.writerFailed
        }
        take.timestamp = origin
        let pose = frame.camera.transform
        let k = frame.camera.intrinsics
        let index = take.frames.count
        var depthFile: String?
        var confidenceFile: String?
        var depthSize: [Int]?
        if take.recordsDepth, index % take.depthEvery == 0,
           let depth = frame.smoothedSceneDepth ?? frame.sceneDepth,
           let copied = Self.copyDepth(depth) {
            let digits = String(index)
            let name = "depth/" + String(repeating: "0", count: max(0, 6 - digits.count)) + digits
            let file = "\(name).\(Self.depthExtension)"
            write(copied.depth, to: file, in: take)
            depthFile = file
            depthSize = copied.size
            if let confidence = copied.confidence {
                let confidenceName = "\(name).conf"
                write(confidence, to: confidenceName, in: take)
                confidenceFile = confidenceName
            }
        }
        take.frames.append(Frame(
            frame_index: index, timestamp_us: timestamp,
            camera_to_world: (0..<4).map { row in (0..<4).map { pose[$0][row] } },
            intrinsics: (0..<3).map { row in (0..<3).map { k[$0][row] } },
            depth_file: depthFile, confidence_file: confidenceFile, depth_size_px: depthSize
        ))
    }

    private func write(_ data: Data, to name: String, in take: Take) {
        take.pendingWrites.enter()
        take.io.async {
            defer { take.pendingWrites.leave() }
            guard take.ioError == nil else { return }
            do {
                try data.write(to: take.directory.appendingPathComponent(name))
            } catch {
                take.ioError = error
            }
        }
    }

    /// Copies ARKit depth (meters, row-major, native sensor orientation like `capturedImage`)
    /// and its confidence map (0 low, 1 medium, 2 high) without row padding.
    private static func copyDepth(
        _ depth: ARDepthData
    ) -> (depth: Data, confidence: Data?, size: [Int])? {
        let map = depth.depthMap
        guard CVPixelBufferGetPixelFormatType(map) == kCVPixelFormatType_DepthFloat32 else {
            return nil
        }
        let width = CVPixelBufferGetWidth(map)
        let height = CVPixelBufferGetHeight(map)
        CVPixelBufferLockBaseAddress(map, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(map) else { return nil }
        let rowBytes = CVPixelBufferGetBytesPerRow(map)
        #if arch(arm64)
        var values = [Float16](repeating: 0, count: width * height)
        #else
        var values = [Float32](repeating: 0, count: width * height)
        #endif
        for y in 0..<height {
            let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: Float32.self)
            for x in 0..<width {
                let meters = row[x]
                #if arch(arm64)
                values[y * width + x] = meters.isFinite && meters > 0 ? Float16(meters) : 0
                #else
                values[y * width + x] = meters.isFinite && meters > 0 ? meters : 0
                #endif
            }
        }
        let depthData = values.withUnsafeBufferPointer { Data(buffer: $0) }

        var confidenceData: Data?
        if let confidence = depth.confidenceMap,
           CVPixelBufferGetPixelFormatType(confidence) == kCVPixelFormatType_OneComponent8,
           CVPixelBufferGetWidth(confidence) == width, CVPixelBufferGetHeight(confidence) == height {
            CVPixelBufferLockBaseAddress(confidence, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(confidence, .readOnly) }
            if let start = CVPixelBufferGetBaseAddress(confidence) {
                let stride = CVPixelBufferGetBytesPerRow(confidence)
                var bytes = Data(capacity: width * height)
                for y in 0..<height {
                    bytes.append(start.advanced(by: y * stride).assumingMemoryBound(to: UInt8.self),
                                 count: width)
                }
                confidenceData = bytes
            }
        }
        return (depthData, confidenceData, [width, height])
    }

    private func fail(_ error: Error) {
        guard let take else { return }
        take.writer?.cancelWriting()
        captureFailure = error
        self.take = nil
        isRecordingDepth = false
        session.pause()
    }

    private func deliver(_ result: Result<URL, Error>, _ reply: @escaping (Result<URL, Error>) -> Void) {
        DispatchQueue.main.async { reply(result) }
    }
}
#endif
