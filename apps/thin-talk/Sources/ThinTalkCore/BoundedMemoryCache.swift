import Dispatch
import Foundation

/// Thread-safe, entry-capped and byte-capped true-LRU cache with optional TTL
/// and macOS memory-pressure eviction.
///
/// Replaces the ad-hoc FIFO dictionaries previously duplicated across
/// `DocumentTextReader`, `YouTubeTranscriptFetcher`, and `ArtifactSchemeHandler`.
/// Promoting entries on lookup ensures hot documents/transcripts stay resident
/// while `maximumBytes` prevents large extracted texts from pinning unified GPU RAM.
public final class BoundedMemoryCache<Key: Hashable & Sendable, Value: Sendable>: @unchecked Sendable {
  private struct StoredEntry {
    let value: Value
    let costBytes: Int
    let storedAt: Date
  }

  private let lock = NSLock()
  private let maximumEntries: Int
  private let maximumBytes: Int
  private let timeToLiveSeconds: TimeInterval?
  private let clock: @Sendable () -> Date
  private var entriesByKey: [Key: StoredEntry] = [:]
  private var recencyOrder: [Key] = []
  private var totalCostBytes = 0
  private var memoryPressureSource: (any DispatchSourceMemoryPressure)?

  public init(
    maximumEntries: Int,
    maximumBytes: Int,
    timeToLiveSeconds: TimeInterval? = nil,
    evictsOnMemoryPressure: Bool = false,
    clock: @escaping @Sendable () -> Date = Date.init
  ) {
    self.maximumEntries = max(1, maximumEntries)
    self.maximumBytes = max(1, maximumBytes)
    self.timeToLiveSeconds = timeToLiveSeconds
    self.clock = clock
    if evictsOnMemoryPressure {
      installMemoryPressureListener()
    }
  }

  deinit {
    memoryPressureSource?.cancel()
  }

  public var count: Int {
    lock.withLock { entriesByKey.count }
  }

  public var currentCostBytes: Int {
    lock.withLock { totalCostBytes }
  }

  /// Looks up `key`, evicting it if expired and promoting it to most-recently-used on hit.
  public func lookup(_ key: Key) -> Value? {
    lock.lock()
    defer { lock.unlock() }
    guard let entry = entriesByKey[key] else { return nil }
    if isExpired(entry, now: clock()) {
      removeUnlocked(key)
      return nil
    }
    promoteUnlocked(key)
    return entry.value
  }

  /// Stores `value` with its estimated byte cost, evicting least-recently-used
  /// entries until both entry count and byte budget are respected. Entries whose
  /// own cost exceeds `maximumBytes` are not cached.
  public func store(_ value: Value, for key: Key, costBytes: Int) {
    let normalizedCost = max(0, costBytes)
    guard normalizedCost <= maximumBytes else {
      lock.withLock { removeUnlocked(key) }
      return
    }
    let now = clock()
    lock.lock()
    defer { lock.unlock() }
    pruneExpiredUnlocked(now: now)
    removeUnlocked(key)
    entriesByKey[key] = StoredEntry(value: value, costBytes: normalizedCost, storedAt: now)
    recencyOrder.append(key)
    totalCostBytes += normalizedCost
    evictOverflowUnlocked()
  }

  public func clear() {
    lock.withLock {
      entriesByKey.removeAll(keepingCapacity: false)
      recencyOrder.removeAll(keepingCapacity: false)
      totalCostBytes = 0
    }
  }

  private func isExpired(_ entry: StoredEntry, now: Date) -> Bool {
    guard let timeToLiveSeconds else { return false }
    return now.timeIntervalSince(entry.storedAt) > timeToLiveSeconds
  }

  private func pruneExpiredUnlocked(now: Date) {
    guard timeToLiveSeconds != nil else { return }
    let expiredKeys = entriesByKey.compactMap { key, entry in
      isExpired(entry, now: now) ? key : nil
    }
    for expiredKey in expiredKeys {
      removeUnlocked(expiredKey)
    }
  }

  private func promoteUnlocked(_ key: Key) {
    if let existingIndex = recencyOrder.firstIndex(of: key) {
      recencyOrder.remove(at: existingIndex)
    }
    recencyOrder.append(key)
  }

  private func removeUnlocked(_ key: Key) {
    if let removedEntry = entriesByKey.removeValue(forKey: key) {
      totalCostBytes = max(0, totalCostBytes - removedEntry.costBytes)
    }
    recencyOrder.removeAll { $0 == key }
  }

  private func evictOverflowUnlocked() {
    while recencyOrder.count > maximumEntries || totalCostBytes > maximumBytes {
      guard let leastRecentlyUsedKey = recencyOrder.first else { break }
      removeUnlocked(leastRecentlyUsedKey)
    }
  }

  private func installMemoryPressureListener() {
    let pressureSource = DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical], queue: .global(qos: .utility))
    pressureSource.setEventHandler { [weak self] in
      self?.clear()
    }
    pressureSource.resume()
    memoryPressureSource = pressureSource
  }
}
