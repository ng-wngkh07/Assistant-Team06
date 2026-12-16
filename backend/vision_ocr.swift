import Foundation
import Vision
import ImageIO

private func fail(_ message: String, code: Int32 = 1) -> Never {
    if let data = (message + "\n").data(using: .utf8) {
        FileHandle.standardError.write(data)
    }
    exit(code)
}

let imageData = FileHandle.standardInput.readDataToEndOfFile()
guard !imageData.isEmpty else {
    fail("Empty image input")
}

guard let source = CGImageSourceCreateWithData(imageData as CFData, nil),
      let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil),
      cgImage.width > 0,
      cgImage.height > 0 else {
    fail("Failed to decode image data")
}

let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = false
request.automaticallyDetectsLanguage = true

let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
do {
    try handler.perform([request])
} catch {
    fail("Vision OCR request failed: \(error.localizedDescription)")
}

let observations = request.results ?? []
var lines: [[String: Any]] = []
lines.reserveCapacity(observations.count)

for observation in observations {
    guard let candidate = observation.topCandidates(1).first else {
        fail("Observation missing top candidate")
    }
    let confidence = Double(candidate.confidence)
    guard confidence.isFinite, confidence >= 0.0, confidence <= 1.0 else {
        fail("Invalid line confidence: \(candidate.confidence)")
    }
    let box = observation.boundingBox
    lines.append([
        "box": [box.minX, 1 - box.maxY, box.maxX, 1 - box.minY],
        "text": candidate.string,
        "confidence": confidence,
    ])
}

let payload: [String: Any] = [
    "engine": "apple_vision",
    "lines": lines,
]

do {
    let jsonData = try JSONSerialization.data(withJSONObject: payload, options: [])
    FileHandle.standardOutput.write(jsonData)
} catch {
    fail("Failed to serialize JSON output: \(error.localizedDescription)")
}
