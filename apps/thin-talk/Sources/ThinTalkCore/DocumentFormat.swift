import Foundation

/// The kinds of document Astro never changes: those `read` turns into plain
/// text (`DocumentTextReader`), and the other office documents that writing
/// text over would spoil the same way.
///
/// `read` turns a Word file or a PDF into its words, and that is all a model
/// ever sees of it: not the fonts, headings, pictures, tables or comments.
/// Writing those words back would replace the person's document with plain
/// text under the same name, which Word or Preview can no longer open as it
/// was. Changing such a document faithfully needs the document's own
/// structure, which Astro does not have, so the file tools refuse before the
/// person is asked anything and the model gives the changed words in its
/// reply instead, for the person to put into the document themselves.
public enum DocumentFormat {
  /// The file name extensions, each with the name a person knows it by.
  private static let plainNameByFileExtension: [String: String] = [
    "pdf": "a PDF",
    "docx": "a Word document", "doc": "a Word document", "dotx": "a Word template",
    "rtf": "a rich text document", "rtfd": "a rich text document",
    "odt": "an OpenDocument text", "ods": "an OpenDocument spreadsheet", "odp": "an OpenDocument presentation",
    "pages": "a Pages document", "numbers": "a Numbers spreadsheet", "key": "a Keynote presentation",
    "xlsx": "an Excel spreadsheet", "xls": "an Excel spreadsheet",
    "pptx": "a PowerPoint presentation", "ppt": "a PowerPoint presentation",
    "epub": "an ebook",
  ]

  /// The plain name of the document a path names, or nil when it names no
  /// such document and may be written as text.
  public static func plainName(ofDocumentAt fileURL: URL) -> String? {
    plainNameByFileExtension[fileURL.pathExtension.lowercased()]
  }

  /// Why a change to the file is refused, in words the model can act on; nil
  /// when the file may be changed.
  public static func reasonNotToChange(_ location: WorkFolder.Location) -> String? {
    guard let documentName = plainName(ofDocumentAt: location.fileURL) else { return nil }
    return "\(location.displayedPath) is \(documentName). Astro reads documents like this as plain text but cannot change them"
      + " without spoiling them, so nothing was changed. Do not try another tool or a command to change it."
      + " Give the person the changed words in your reply instead, so they can put them into the document themselves."
  }
}
