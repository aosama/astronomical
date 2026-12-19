import Foundation
import XCTest

@testable import ThinTalkCore

final class WebPageAddressGuardTests: XCTestCase {
  func test_should_refuse_addresses_on_this_mac_or_the_local_network() {
    let insideAddresses = [
      "http://localhost:3000/", "http://LOCALHOST./", "http://dev.localhost/", "http://printer.local/", "http://router/",
      "http://nas.home.arpa/", "http://127.0.0.1/", "http://127.8.9.10/", "http://0.0.0.0/", "http://10.0.0.5/",
      "http://172.16.0.1/", "http://172.31.255.255/", "http://192.168.1.1/admin", "http://169.254.169.254/latest/meta-data/",
      "http://100.64.0.1/", "http://224.0.0.1/", "http://255.255.255.255/", "http://[::1]/", "http://[::]/", "http://[fe80::1]/",
      "http://[fd12:3456::1]/", "http://[ff02::1]/", "http://[::ffff:127.0.0.1]/", "http://[::ffff:192.168.0.1]/",
      "http://[64:ff9b::a00:1]/", "http://2130706433/",
    ]
    for insideAddress in insideAddresses {
      let reason = WebPageAddressGuard.reasonNotToOpen(URL(string: insideAddress)!)
      XCTAssertNotNil(reason, "\(insideAddress) must be refused")
      XCTAssertTrue(reason?.contains("public internet") ?? false, "\(insideAddress): \(reason ?? "")")
    }
  }

  func test_should_allow_public_addresses_written_out() {
    let publicAddresses = [
      "https://8.8.8.8/", "http://1.1.1.1/", "http://172.32.0.1/", "http://172.15.255.255/", "http://100.63.255.255/",
      "http://100.128.0.1/", "http://[2606:4700:4700::1111]/", "http://[::ffff:8.8.8.8]/", "http://[64:ff9b::808:808]/",
    ]
    for publicAddress in publicAddresses {
      XCTAssertNil(WebPageAddressGuard.reasonNotToOpen(URL(string: publicAddress)!), "\(publicAddress) must be allowed")
    }
  }

  func test_should_refuse_other_schemes_and_addresses_without_a_site() {
    XCTAssertEqual(WebPageAddressGuard.reasonNotToOpen(URL(string: "file:///etc/passwd")!), "Only http:// and https:// pages can be opened.")
    XCTAssertEqual(WebPageAddressGuard.reasonNotToOpen(URL(string: "ftp://example.com/")!), "Only http:// and https:// pages can be opened.")
    XCTAssertEqual(WebPageAddressGuard.reasonNotToOpen(URL(string: "http:///nothing")!), "That address names no site.")
  }

  func test_should_say_a_name_that_does_not_resolve_cannot_be_found() {
    let reason = WebPageAddressGuard.reasonNotToOpen(URL(string: "https://no-such-site.invalid/")!)
    XCTAssertTrue(reason?.contains("could not be found") ?? false, reason ?? "nil")
  }

  func test_should_treat_addresses_of_the_wrong_length_as_not_public() {
    XCTAssertFalse(WebPageAddressGuard.isPublic([]))
    XCTAssertFalse(WebPageAddressGuard.isPublic([8, 8, 8]))
    XCTAssertTrue(WebPageAddressGuard.isPublic([8, 8, 8, 8]))
  }

  func test_should_refuse_a_redirect_into_the_local_network_and_allow_a_public_redirect() async throws {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [RedirectStubURLProtocol.self]
    let session = URLSession(configuration: configuration)
    defer { session.invalidateAndCancel() }

    // Negative: a public page redirecting to link-local metadata must be refused.
    do {
      _ = try await BoundedHTTPDataLoader.load(
        request: URLRequest(url: URL(string: "https://1.1.1.1/redirect-to-local")!),
        using: session,
        maximumBytes: 4_096)
      XCTFail("redirect into link-local address must be refused")
    } catch let failure as BoundedHTTPDataLoader.Failure {
      XCTAssertTrue(failure.isRedirectRefusal, "expected redirect refusal, got: \(failure.message)")
      XCTAssertTrue(failure.message.contains("169.254.169.254"), failure.message)
    }

    // Positive: a public page redirecting to another public address succeeds.
    let response = try await BoundedHTTPDataLoader.load(
      request: URLRequest(url: URL(string: "https://1.1.1.1/redirect-to-public")!),
      using: session,
      maximumBytes: 4_096)
    XCTAssertEqual(response.httpResponse.statusCode, 200)
    XCTAssertEqual(String(decoding: response.data, as: UTF8.self), "public-target-ok")
  }

  func test_should_refuse_before_any_request_when_fetching_a_local_page() async {
    do {
      _ = try await WebPageFetcher().readableText(ofPageAt: URL(string: "http://127.0.0.1:9/")!)
      XCTFail("a local page must be refused")
    } catch {
      XCTAssertTrue("\(error)".contains("public internet"), "\(error)")
    }
  }
}

private final class RedirectStubURLProtocol: URLProtocol, @unchecked Sendable {
  override class func canInit(with request: URLRequest) -> Bool { true }
  override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

  override func startLoading() {
    guard let url = request.url, let client else { return }
    if url.path == "/redirect-to-local", let target = URL(string: "http://169.254.169.254/latest/meta-data/") {
      let response = HTTPURLResponse(
        url: url, statusCode: 302, httpVersion: "HTTP/1.1",
        headerFields: ["Location": target.absoluteString])!
      client.urlProtocol(self, wasRedirectedTo: URLRequest(url: target), redirectResponse: response)
      return
    }
    if url.path == "/redirect-to-public", let target = URL(string: "https://8.8.8.8/final") {
      let response = HTTPURLResponse(
        url: url, statusCode: 302, httpVersion: "HTTP/1.1",
        headerFields: ["Location": target.absoluteString])!
      client.urlProtocol(self, wasRedirectedTo: URLRequest(url: target), redirectResponse: response)
      return
    }
    let response = HTTPURLResponse(
      url: url, statusCode: 200, httpVersion: "HTTP/1.1",
      headerFields: ["Content-Type": "text/plain"])!
    client.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
    client.urlProtocol(self, didLoad: Data("public-target-ok".utf8))
    client.urlProtocolDidFinishLoading(self)
  }

  override func stopLoading() {}
}
