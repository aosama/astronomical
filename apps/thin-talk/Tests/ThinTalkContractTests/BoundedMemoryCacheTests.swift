import Foundation
import ThinTalkCore
import XCTest

final class BoundedMemoryCacheTests: XCTestCase {
  func test_should_promote_recently_looked_up_entries_and_evict_lru_at_entry_cap() {
    let cache = BoundedMemoryCache<String, String>(maximumEntries: 2, maximumBytes: 1_024)
    cache.store("alpha", for: "a", costBytes: 5)
    cache.store("beta", for: "b", costBytes: 4)
    // Touching "a" promotes it ahead of "b" so "b" is evicted next.
    XCTAssertEqual(cache.lookup("a"), "alpha")

    cache.store("gamma", for: "c", costBytes: 5)
    XCTAssertEqual(cache.count, 2)
    XCTAssertEqual(cache.lookup("a"), "alpha")
    XCTAssertNil(cache.lookup("b"))
    XCTAssertEqual(cache.lookup("c"), "gamma")
  }

  func test_should_evict_lru_entries_for_byte_budget_and_refuse_oversized_items() {
    let cache = BoundedMemoryCache<String, String>(maximumEntries: 10, maximumBytes: 100)
    cache.store("first", for: "k1", costBytes: 60)
    cache.store("second", for: "k2", costBytes: 60)
    XCTAssertNil(cache.lookup("k1"))
    XCTAssertEqual(cache.lookup("k2"), "second")
    XCTAssertEqual(cache.currentCostBytes, 60)

    // Oversized single entry must not be stored and must drop any older value for its key.
    cache.store("too-big", for: "k2", costBytes: 101)
    XCTAssertNil(cache.lookup("k2"))
    XCTAssertEqual(cache.currentCostBytes, 0)
  }

  func test_should_expire_entries_past_ttl_and_clear_all_entries() {
    final class MutableClock: @unchecked Sendable {
      var now = Date(timeIntervalSince1970: 1_000)
    }
    let clock = MutableClock()
    let cache = BoundedMemoryCache<String, String>(
      maximumEntries: 4,
      maximumBytes: 1_024,
      timeToLiveSeconds: 60,
      clock: { clock.now })

    cache.store("fresh", for: "k1", costBytes: 10)
    clock.now = clock.now.addingTimeInterval(30)
    XCTAssertEqual(cache.lookup("k1"), "fresh")

    clock.now = clock.now.addingTimeInterval(31)
    XCTAssertNil(cache.lookup("k1"))
    XCTAssertEqual(cache.count, 0)
    XCTAssertEqual(cache.currentCostBytes, 0)

    cache.store("one", for: "a", costBytes: 10)
    cache.store("two", for: "b", costBytes: 10)
    cache.clear()
    XCTAssertEqual(cache.count, 0)
    XCTAssertEqual(cache.currentCostBytes, 0)
  }
}
