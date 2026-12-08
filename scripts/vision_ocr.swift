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
    case invalidArguments, unreadablePDF, unsupportedLanguage
}

func output<T: Encodable>(_ value: T) throws {
    FileHandle.standardOutput.write(try JSONEncoder().encode(value))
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
        guard ["zh-Hans,en-US", "en-US"].contains(args[2]) else {
            throw UsageError.unsupportedLanguage
        }
        let request = VNRecognizeTextRequest()
        request.revision = VNRecognizeTextRequest.currentRevision
        request.recognitionLevel = .accurate
        request.recognitionLanguages = args[2].components(separatedBy: ",")
        request.usesLanguageCorrection = false
        guard Set(request.recognitionLanguages).isSubset(of: Set(try request.supportedRecognitionLanguages())) else {
            throw UsageError.unsupportedLanguage
        }
        try VNImageRequestHandler(url: URL(fileURLWithPath: args[1])).perform([request])
        let lines = (request.results ?? []).compactMap { $0.topCandidates(1).first }
        let confidence = lines.isEmpty ? 0 : lines.map(\.confidence).reduce(0, +) / Float(lines.count)
        try output(Recognition(text: lines.map(\.string).joined(separator: "\n"), confidence: confidence))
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
