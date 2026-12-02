import Foundation

/// Why a settings file could not be edited in place.
public enum JSONCTextError: Error, Equatable, Sendable {
  /// The text is not a JSON object, or it ends before a value does.
  case unreadable
  /// A step of the path names something that is not an object or an array.
  case unexpectedShape(key: String)
}

/// A JSON settings file edited as text, so everything the person wrote stays
/// exactly as they wrote it.
///
/// Coding tools let people keep comments and trailing commas in their
/// settings ("JSONC"). Reading such a file into a dictionary and writing it
/// back would drop the comments and reorder the keys, which is not ours to
/// do to someone else's file. This finds where one value sits in the text
/// and changes only that span.
public struct JSONCText: Sendable {
  private let characters: [Character]

  /// One member of an object: its key and where its value sits.
  private struct Member {
    let key: String
    let valueRange: Range<Int>
  }

  public init(_ text: String) throws {
    characters = Array(text)
    let rootStart = skipTrivia(from: 0)
    guard rootStart < characters.count, characters[rootStart] == "{" else { throw JSONCTextError.unreadable }
    _ = try skipValue(from: rootStart)
  }

  /// The text of the value at a path of object keys, or nil when any step is
  /// missing.
  public func valueText(atPath keyPath: [String]) throws -> String? {
    guard let valueRange = try valueRange(atPath: keyPath) else { return nil }
    return String(characters[valueRange])
  }

  /// The texts of an array's elements, or nil when there is no value at the
  /// path.
  public func arrayElementTexts(atPath keyPath: [String]) throws -> [String]? {
    guard let arrayRange = try valueRange(atPath: keyPath) else { return nil }
    guard characters[arrayRange.lowerBound] == "[" else { throw JSONCTextError.unexpectedShape(key: keyPath.last ?? "") }
    return try scanArray(at: arrayRange.lowerBound).elementRanges.map { String(characters[$0]) }
  }

  /// The file with the value at a path replaced, or added when it is not
  /// there. Objects missing along the way are created.
  public func settingValue(atPath keyPath: [String], to valueText: String) throws -> String {
    if let existingRange = try valueRange(atPath: keyPath) {
      return replacing(existingRange, with: valueText)
    }
    // Walk down as far as the file goes, then add the rest under the deepest
    // object that is already there.
    var parentStart = skipTrivia(from: 0)
    var missingKeys = keyPath[...]
    while let nextKey = missingKeys.first, let member = try scanObject(at: parentStart).members.first(where: { $0.key == nextKey }) {
      guard characters[member.valueRange.lowerBound] == "{" else { throw JSONCTextError.unexpectedShape(key: nextKey) }
      parentStart = member.valueRange.lowerBound
      missingKeys = missingKeys.dropFirst()
    }
    let depth = keyPath.count - missingKeys.count + 1
    let addedMember = Self.memberText(keys: Array(missingKeys), valueText: valueText, depth: depth)
    let hasMembers = try !scanObject(at: parentStart).members.isEmpty
    let closingIndent = String(repeating: "  ", count: depth - 1)
    let insertedText = hasMembers ? "\n\(addedMember)," : "\n\(addedMember)\n\(closingIndent)"
    // Always added right after the opening brace and never in place of what
    // is between the braces: an object with no members can still hold a
    // comment the person wrote.
    return replacing(parentStart + 1..<parentStart + 1, with: insertedText)
  }

  /// The file with one more element at the front of the array at a path.
  /// The front, because a trailing comma or a comment after the last element
  /// would make the end the harder place to stay valid.
  public func prependingArrayElement(atPath keyPath: [String], elementText: String) throws -> String {
    guard let arrayRange = try valueRange(atPath: keyPath), characters[arrayRange.lowerBound] == "[" else {
      throw JSONCTextError.unexpectedShape(key: keyPath.last ?? "")
    }
    let hasElements = try !scanArray(at: arrayRange.lowerBound).elementRanges.isEmpty
    let insertionPoint = arrayRange.lowerBound + 1
    return replacing(insertionPoint..<insertionPoint, with: hasElements ? "\(elementText), " : elementText)
  }

  private static func memberText(keys: [String], valueText: String, depth: Int) -> String {
    let indent = String(repeating: "  ", count: depth)
    guard let firstKey = keys.first else { return "" }
    if keys.count == 1 {
      return "\(indent)\"\(firstKey)\": \(valueText)"
    }
    let nestedMember = memberText(keys: Array(keys.dropFirst()), valueText: valueText, depth: depth + 1)
    return "\(indent)\"\(firstKey)\": {\n\(nestedMember)\n\(indent)}"
  }

  private func replacing(_ replacedRange: Range<Int>, with newText: String) -> String {
    String(characters[..<replacedRange.lowerBound]) + newText + String(characters[replacedRange.upperBound...])
  }

  private func valueRange(atPath keyPath: [String]) throws -> Range<Int>? {
    var valueStart = skipTrivia(from: 0)
    var foundRange = valueStart..<(try skipValue(from: valueStart))
    for key in keyPath {
      guard characters[valueStart] == "{" else { throw JSONCTextError.unexpectedShape(key: key) }
      guard let member = try scanObject(at: valueStart).members.first(where: { $0.key == key }) else { return nil }
      foundRange = member.valueRange
      valueStart = member.valueRange.lowerBound
    }
    return foundRange
  }

  /// An object's members and the position just past its closing brace.
  private func scanObject(at objectStart: Int) throws -> (members: [Member], end: Int) {
    var foundMembers: [Member] = []
    var position = skipTrivia(from: objectStart + 1)
    while position < characters.count, characters[position] != "}" {
      guard characters[position] == "\"" else { throw JSONCTextError.unreadable }
      let keyEnd = try skipString(from: position)
      let key = String(characters[position + 1..<keyEnd - 1])
      position = skipTrivia(from: keyEnd)
      guard position < characters.count, characters[position] == ":" else { throw JSONCTextError.unreadable }
      let valueStart = skipTrivia(from: position + 1)
      let valueEnd = try skipValue(from: valueStart)
      foundMembers.append(Member(key: key, valueRange: valueStart..<valueEnd))
      position = skipSeparator(from: valueEnd)
    }
    guard position < characters.count else { throw JSONCTextError.unreadable }
    return (foundMembers, position + 1)
  }

  /// An array's elements and the position just past its closing bracket.
  private func scanArray(at arrayStart: Int) throws -> (elementRanges: [Range<Int>], end: Int) {
    var foundRanges: [Range<Int>] = []
    var position = skipTrivia(from: arrayStart + 1)
    while position < characters.count, characters[position] != "]" {
      let elementEnd = try skipValue(from: position)
      foundRanges.append(position..<elementEnd)
      position = skipSeparator(from: elementEnd)
    }
    guard position < characters.count else { throw JSONCTextError.unreadable }
    return (foundRanges, position + 1)
  }

  /// Past the comma after a value, when there is one, and what follows it.
  private func skipSeparator(from position: Int) -> Int {
    let afterValue = skipTrivia(from: position)
    guard afterValue < characters.count, characters[afterValue] == "," else { return afterValue }
    return skipTrivia(from: afterValue + 1)
  }

  /// The position just past the value that starts here.
  private func skipValue(from valueStart: Int) throws -> Int {
    guard valueStart < characters.count else { throw JSONCTextError.unreadable }
    switch characters[valueStart] {
    case "\"":
      return try skipString(from: valueStart)
    case "{":
      return try scanObject(at: valueStart).end
    case "[":
      return try scanArray(at: valueStart).end
    default:
      var position = valueStart
      while position < characters.count, !Self.literalEnders.contains(characters[position]) {
        position += 1
      }
      guard position > valueStart else { throw JSONCTextError.unreadable }
      return position
    }
  }

  private static let literalEnders: Set<Character> = [",", "}", "]", " ", "\n", "\r", "\r\n", "\t", "/"]

  private func skipString(from quotePosition: Int) throws -> Int {
    var position = quotePosition + 1
    while position < characters.count {
      if characters[position] == "\\" {
        position += 2
      } else if characters[position] == "\"" {
        return position + 1
      } else {
        position += 1
      }
    }
    throw JSONCTextError.unreadable
  }

  /// Past whitespace and both kinds of comment.
  private func skipTrivia(from startPosition: Int) -> Int {
    var position = startPosition
    while position < characters.count {
      let character = characters[position]
      let nextCharacter: Character? = position + 1 < characters.count ? characters[position + 1] : nil
      if character.isWhitespace {
        position += 1
      } else if character == "/", nextCharacter == "/" {
        while position < characters.count, characters[position] != "\n" {
          position += 1
        }
      } else if character == "/", nextCharacter == "*" {
        position += 2
        while position + 1 < characters.count, !(characters[position] == "*" && characters[position + 1] == "/") {
          position += 1
        }
        position = min(position + 2, characters.count)
      } else {
        break
      }
    }
    return position
  }
}
