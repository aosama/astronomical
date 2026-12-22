import Foundation
import XCTest

@testable import ThinTalkCanvas

final class SessionBridgeOperationContractTests: XCTestCase {
  private let packageDirectoryURL = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent()
    .deletingLastPathComponent()
    .deletingLastPathComponent()

  func test_should_match_every_typescript_session_bridge_op_in_swift() throws {
    let typeScriptSourceURL = packageDirectoryURL
      .appendingPathComponent("web/src/bridge/SessionBridgeOp.ts")
    let typeScriptSource = try String(contentsOf: typeScriptSourceURL, encoding: .utf8)
    let typeScriptOperations = try parseTypeScriptEnumValues(in: typeScriptSource)
    let swiftOperations = Set(SessionBridgeOperation.allCases.map(\.rawValue))

    XCTAssertFalse(typeScriptOperations.isEmpty)
    XCTAssertEqual(
      swiftOperations,
      typeScriptOperations,
      "SessionBridgeOperation in Swift and SessionBridgeOp in TypeScript must list the exact same wire operations"
    )
  }

  func test_should_reject_unknown_session_bridge_operation_names() {
    XCTAssertNil(SessionBridgeOperation(rawValue: ""))
    XCTAssertNil(SessionBridgeOperation(rawValue: "unknownBridgeOperation"))
  }

  func test_should_route_every_session_bridge_operation_to_an_execution_lane() {
    var storeQueueOperationsCount = 0
    for bridgeOperation in SessionBridgeOperation.allCases where bridgeOperation.executionLane == .storeQueue {
      storeQueueOperationsCount += 1
    }
    XCTAssertEqual(storeQueueOperationsCount, 12)
  }

  private func parseTypeScriptEnumValues(in sourceText: String) throws -> Set<String> {
    let enumValuePattern = try NSRegularExpression(pattern: #"=\s*"([A-Za-z0-9_]+)""#)
    let fullRange = NSRange(sourceText.startIndex..<sourceText.endIndex, in: sourceText)
    var extractedValues: Set<String> = []
    for enumValueMatch in enumValuePattern.matches(in: sourceText, range: fullRange) {
      if let valueRange = Range(enumValueMatch.range(at: 1), in: sourceText) {
        extractedValues.insert(String(sourceText[valueRange]))
      }
    }
    return extractedValues
  }
}
