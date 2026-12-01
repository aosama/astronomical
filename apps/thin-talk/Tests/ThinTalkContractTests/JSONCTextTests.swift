import ThinTalkCore
import XCTest

final class JSONCTextTests: XCTestCase {
  private let commentedSettings = """
    {
      // my favourite theme
      "theme": "dark", /* keep */
      "plugins": [
        "first-plugin", // trailing comma follows
      ],
      "nested": { "inner": { "value": 1 } },
    }

    """

  func test_should_add_an_array_element_and_keep_every_comment_and_comma() throws {
    let editedSettings = try JSONCText(commentedSettings).prependingArrayElement(atPath: ["plugins"], elementText: "\"new-plugin\"")
    XCTAssertEqual(editedSettings, commentedSettings.replacingOccurrences(of: "[\n", with: "[\"new-plugin\", \n"))
    XCTAssertEqual(try JSONCText(editedSettings).arrayElementTexts(atPath: ["plugins"]), ["\"new-plugin\"", "\"first-plugin\""])
  }

  func test_should_fill_an_empty_array_without_a_comma() throws {
    let editedSettings = try JSONCText(#"{"plugins": []}"#).prependingArrayElement(atPath: ["plugins"], elementText: "\"only\"")
    XCTAssertEqual(editedSettings, #"{"plugins": ["only"]}"#)
  }

  func test_should_replace_an_existing_value_and_nothing_else() throws {
    let editedSettings = try JSONCText(commentedSettings).settingValue(atPath: ["nested", "inner", "value"], to: "2")
    XCTAssertEqual(editedSettings, commentedSettings.replacingOccurrences(of: "\"value\": 1", with: "\"value\": 2"))
  }

  func test_should_add_a_missing_member_with_the_objects_it_needs() throws {
    let editedSettings = try JSONCText(commentedSettings).settingValue(atPath: ["nested", "fresh", "deep"], to: "true")
    let editedDocument = try JSONCText(editedSettings)
    XCTAssertEqual(try editedDocument.valueText(atPath: ["nested", "fresh", "deep"]), "true")
    XCTAssertEqual(try editedDocument.valueText(atPath: ["nested", "inner", "value"]), "1")
    XCTAssertTrue(editedSettings.contains("// my favourite theme"))
  }

  func test_should_build_strict_json_when_starting_from_an_empty_object() throws {
    let editedSettings = try JSONCText("{}\n").settingValue(atPath: ["providers", "astronomical"], to: #"{"models": []}"#)
    let parsedSettings = try JSONSerialization.jsonObject(with: Data(editedSettings.utf8)) as? [String: [String: [String: [String]]]]
    XCTAssertEqual(parsedSettings, ["providers": ["astronomical": ["models": []]]])
  }

  func test_should_keep_a_comment_in_an_object_that_has_no_members_yet() throws {
    let editedSettings = try JSONCText("{ /* add providers here */ }").settingValue(atPath: ["providers"], to: "{}")
    XCTAssertTrue(editedSettings.contains("/* add providers here */"))
    XCTAssertEqual(try JSONCText(editedSettings).valueText(atPath: ["providers"]), "{}")
  }

  func test_should_read_and_edit_a_file_with_windows_line_endings() throws {
    let windowsSettings = "{\r\n  \"plugins\": [\r\n    \"a\"\r\n  ],\r\n  \"n\": 1\r\n}\r\n"
    let settings = try JSONCText(windowsSettings)
    XCTAssertEqual(try settings.valueText(atPath: ["n"]), "1")
    XCTAssertEqual(try JSONCText(try settings.prependingArrayElement(atPath: ["plugins"], elementText: "\"b\"")).arrayElementTexts(atPath: ["plugins"]), ["\"b\"", "\"a\""])
  }

  func test_should_not_mistake_brackets_or_comment_marks_inside_strings() throws {
    let trickySettings = #"{"note": "a } ] // \" not a comment", "plugins": ["x"]}"#
    XCTAssertEqual(try JSONCText(trickySettings).arrayElementTexts(atPath: ["plugins"]), ["\"x\""])
  }

  func test_should_report_a_missing_value_as_nil() throws {
    XCTAssertNil(try JSONCText(commentedSettings).valueText(atPath: ["absent", "deeper"]))
    XCTAssertNil(try JSONCText(commentedSettings).arrayElementTexts(atPath: ["absent"]))
  }

  func test_should_refuse_text_that_is_not_a_whole_object() {
    for unreadableText in ["", "[1, 2]", #"{"open": ["#, #"{"key" "missing colon"}"#, #"{"unterminated": "text}"#] {
      XCTAssertThrowsError(try JSONCText(unreadableText), unreadableText) { thrownError in
        XCTAssertEqual(thrownError as? JSONCTextError, .unreadable)
      }
    }
  }

  func test_should_refuse_to_step_into_or_extend_something_of_the_wrong_shape() throws {
    let settings = try JSONCText(commentedSettings)
    XCTAssertThrowsError(try settings.settingValue(atPath: ["theme", "shade"], to: "1")) { thrownError in
      XCTAssertEqual(thrownError as? JSONCTextError, .unexpectedShape(key: "shade"))
    }
    XCTAssertThrowsError(try settings.prependingArrayElement(atPath: ["theme"], elementText: "1"))
    XCTAssertThrowsError(try settings.arrayElementTexts(atPath: ["nested"]))
  }
}
