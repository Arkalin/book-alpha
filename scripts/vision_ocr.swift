import CoreGraphics
import Foundation
import PDFKit
import Vision

struct Bookmark: Encodable {
    let page: Int
    let title: String
}

struct Recognition: Encodable {
    let text: String
    let confidence: Float
}

enum UsageError: Error {
    case invalidArguments, unreadablePDF, invalidPage, renderFailed, unsupportedLanguage
}

func output<T: Encodable>(_ value: T) throws {
    FileHandle.standardOutput.write(try JSONEncoder().encode(value))
}

func trimScanMargins(_ image: CGImage, in context: CGContext) -> CGImage {
    guard let data = context.data else { return image }
    let pixels = data.assumingMemoryBound(to: UInt8.self)
    let step = 2
    var columns = [Int](repeating: 0, count: (image.width + step - 1) / step)
    var firstRow = image.height
    var lastRow = -1
    // A large white PDF canvas can force Vision to downscale a small embedded scan.
    // Require multiple dark samples, leaving padding so punctuation survives cropping.
    for y in stride(from: 0, to: image.height, by: step) {
        let row = pixels + y * context.bytesPerRow
        var ink = 0
        for x in stride(from: 0, to: image.width, by: step) where row[x] < 225 {
            columns[x / step] += 1
            ink += 1
        }
        if ink >= 3 {
            firstRow = min(y, firstRow)
            lastRow = y
        }
    }
    guard lastRow >= firstRow, let left = columns.firstIndex(where: { $0 >= 3 }),
          let right = columns.lastIndex(where: { $0 >= 3 }) else { return image }
    let padding = 24
    let x = max(0, left * step - padding)
    let y = max(0, firstRow - padding)
    let width = min(image.width, (right + 1) * step + padding) - x
    let height = min(image.height, lastRow + step + padding) - y
    guard width * height < image.width * image.height * 3 / 4 else { return image }
    return image.cropping(to: CGRect(x: x, y: y, width: width, height: height)) ?? image
}

func renderPDF(_ path: String, pageNumber: Int, dpi: Int) throws -> CGImage {
    guard let document = PDFDocument(url: URL(fileURLWithPath: path)),
          !document.isEncrypted else { throw UsageError.unreadablePDF }
    guard pageNumber >= 1, pageNumber <= document.pageCount,
          let page = document.page(at: pageNumber - 1)?.pageRef else { throw UsageError.invalidPage }
    let crop = page.getBoxRect(.cropBox)
    let swapAxes = page.rotationAngle % 180 != 0
    let scale = CGFloat(dpi) / 72
    let width = ceil((swapAxes ? crop.height : crop.width) * scale)
    let height = ceil((swapAxes ? crop.width : crop.height) * scale)
    // Bound allocations before converting untrusted page dimensions to integers.
    guard width >= 1, height >= 1, width * height <= 25_000_000,
          let context = CGContext(data: nil, width: Int(width), height: Int(height),
                                  bitsPerComponent: 8, bytesPerRow: 0,
                                  space: CGColorSpaceCreateDeviceGray(),
                                  bitmapInfo: CGImageAlphaInfo.none.rawValue)
    else { throw UsageError.renderFailed }
    let rect = CGRect(x: 0, y: 0, width: width, height: height)
    context.setFillColor(gray: 1, alpha: 1)
    context.fill(rect)
    context.concatenate(page.getDrawingTransform(.cropBox, rect: rect, rotate: 0, preserveAspectRatio: true))
    context.clip(to: crop)
    context.drawPDFPage(page)
    guard let image = context.makeImage() else { throw UsageError.renderFailed }
    return trimScanMargins(image, in: context)
}

func recognize(_ handler: VNImageRequestHandler, languages: String) throws {
    guard ["zh-Hans,en-US", "en-US"].contains(languages) else {
        throw UsageError.unsupportedLanguage
    }
    let request = VNRecognizeTextRequest()
    request.revision = VNRecognizeTextRequest.currentRevision
    request.recognitionLevel = .accurate
    request.recognitionLanguages = languages.components(separatedBy: ",")
    request.usesLanguageCorrection = false
    guard Set(request.recognitionLanguages).isSubset(of: Set(try request.supportedRecognitionLanguages())) else {
        throw UsageError.unsupportedLanguage
    }
    try handler.perform([request])
    let lines = (request.results ?? []).compactMap { $0.topCandidates(1).first }
    let confidence = lines.isEmpty ? 0 : lines.map(\.confidence).reduce(0, +) / Float(lines.count)
    try output(Recognition(text: lines.map(\.string).joined(separator: "\n"), confidence: confidence))
}

func run(_ args: [String]) throws {
    switch args.first {
    case "revision" where args.count == 1:
        print(VNRecognizeTextRequest.currentRevision)
    case "outline" where args.count == 2:
        guard let document = PDFDocument(url: URL(fileURLWithPath: args[1])),
              !document.isEncrypted else { throw UsageError.unreadablePDF }
        var bookmarks: [Bookmark] = []
        func visit(_ bookmark: PDFOutline, parents: [String], depth: Int) {
            guard depth < 32, bookmarks.count < 100_000 else { return }
            let title = bookmark.label?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let hierarchy = title.isEmpty ? parents : parents + [title]
            if let page = bookmark.destination?.page ?? (bookmark.action as? PDFActionGoTo)?
                .destination.page, !title.isEmpty {
                let index = document.index(for: page)
                if index >= 0 && index < document.pageCount {
                    bookmarks.append(Bookmark(page: index + 1, title: hierarchy.joined(separator: " / ")))
                }
            }
            for index in 0..<bookmark.numberOfChildren {
                if let child = bookmark.child(at: index) {
                    visit(child, parents: hierarchy, depth: depth + 1)
                }
            }
        }
        if let root = document.outlineRoot {
            for index in 0..<root.numberOfChildren {
                if let child = root.child(at: index) { visit(child, parents: [], depth: 0) }
            }
        }
        try output(bookmarks)
    case "recognize" where args.count == 3:
        try recognize(VNImageRequestHandler(url: URL(fileURLWithPath: args[1])), languages: args[2])
    case "recognize-pdf" where args.count == 5:
        guard let page = Int(args[2]), let dpi = Int(args[3]), (96...300).contains(dpi) else {
            throw UsageError.invalidArguments
        }
        let image = try renderPDF(args[1], pageNumber: page, dpi: dpi)
        try recognize(VNImageRequestHandler(cgImage: image), languages: args[4])
    default:
        throw UsageError.invalidArguments
    }
}

do {
    try run(Array(CommandLine.arguments.dropFirst()))
} catch {
    FileHandle.standardError.write(Data("Vision helper failed: \(error)\n".utf8))
    exit(EXIT_FAILURE)
}
