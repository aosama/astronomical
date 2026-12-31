import Foundation

private let maximumDaemonResponseByteCount = 1_048_576
private let maximumMlxMemoryUpdateTimeoutSeconds: TimeInterval = 120

protocol DaemonClient: Sendable {
  func fetchStatus() async throws -> DaemonStatusDocument
  func reloadConfiguration() async throws -> ConfigurationReloadResult
  func requestShutdown() async throws
  func updateMaximumMlxMemoryGigabytes(_ maximumMlxMemoryGigabytes: UInt64?) async throws -> String
  func updateMenuBarSetting(_ menuBarSwitch: MenuBarSwitch, isOn: Bool) async throws
  func updateNeuralEnginePrefillMode(isEnabled: Bool, modelIdentifier: String?) async throws -> String
  func updateNeuralEnginePrefillMode(_ mode: String, modelIdentifier: String?) async throws -> String
  func healthIsAvailable() async -> Bool
  func expectedInstanceIsHealthy() async -> Bool
  func modelsAreAvailable() async -> Bool
}

extension DaemonClient {
  func modelsAreAvailable() async -> Bool { false }
  func updateMaximumMlxMemoryGigabytes(_ maximumMlxMemoryGigabytes: UInt64?) async throws -> String {
    throw DaemonClientError.serverRejected("Maximum model RAM control is unavailable")
  }
  func updateMenuBarSetting(_ menuBarSwitch: MenuBarSwitch, isOn: Bool) async throws {
    throw DaemonClientError.serverRejected("The menu bar setting is unavailable")
  }
  func updateNeuralEnginePrefillMode(isEnabled: Bool, modelIdentifier: String?) async throws -> String {
    throw DaemonClientError.serverRejected("Neural Engine prefill control is unavailable")
  }
  func updateNeuralEnginePrefillMode(_ mode: String, modelIdentifier: String?) async throws -> String {
    try await updateNeuralEnginePrefillMode(isEnabled: mode != "off", modelIdentifier: modelIdentifier)
  }

  func expectedInstanceIsHealthy() async -> Bool {
    guard await healthIsAvailable() else { return false }
    guard let statusDocument = try? await fetchStatus() else { return false }
    return statusDocument.status == "ready"
      && statusDocument.workerRuntimeFeatureConfigurationApplied
      && statusDocument.configuration?.isEffective == true
  }

  /// Whether the engine answering on this app's address is another install's.
  /// The direct download and the App Store version use one address and keep
  /// their files apart, so with both installed the second to start meets the
  /// first one's engine. That is not a failed start, and waiting for it to
  /// become "ready" would never end.
  func anotherInstallIsAnswering() async -> Bool {
    do {
      _ = try await fetchStatus()
      return false
    } catch let clientError as DaemonClientError {
      return clientError.namesAnotherInstall
    } catch {
      return false
    }
  }
}

struct LocalDaemonClient: DaemonClient {
  private let applicationIdentity: ApplicationIdentity
  private let urlSession: URLSession

  init(
    applicationIdentity: ApplicationIdentity = .current(),
    urlSession: URLSession = .shared
  ) {
    self.applicationIdentity = applicationIdentity
    self.urlSession = urlSession
  }

  func fetchStatus() async throws -> DaemonStatusDocument {
    let responseBody = try await request(path: "/v1/status", method: "GET", acceptedStatusCodes: [200])
    return try validateExpectedInstance(responseBody: responseBody)
  }

  private func validateExpectedInstance(responseBody: Data) throws -> DaemonStatusDocument {
    let statusDocument = try JSONDecoder().decode(DaemonStatusDocument.self, from: responseBody)
    guard let connectedChannel = statusDocument.application?.channel else {
      // A menu cannot safely control a process until the process proves which
      // isolated state and endpoint contract it owns.
      throw DaemonClientError.wrongInstance(
        expected: applicationIdentity.channel.runtimeInstanceName,
        connected: DaemonClientError.unidentifiedInstanceLabel)
    }
    guard connectedChannel == applicationIdentity.channel.runtimeInstanceName else {
      throw DaemonClientError.wrongInstance(
        expected: applicationIdentity.channel.runtimeInstanceName, connected: connectedChannel)
    }
    guard statusDocument.application?.stateDirectory == applicationIdentity.expectedServerStateDirectory else {
      let connectedStateDirectory: String
      if let stateDirectory = statusDocument.application?.stateDirectory {
        connectedStateDirectory = stateDirectory
      } else {
        connectedStateDirectory = "unidentified"
      }
      throw DaemonClientError.wrongStateDirectory(
        expected: applicationIdentity.expectedServerStateDirectory,
        connected: connectedStateDirectory)
    }
    return statusDocument
  }

  func reloadConfiguration() async throws -> ConfigurationReloadResult {
    _ = try await fetchStatus()
    let responseBody = try await request(
      path: "/v1/config/reload", method: "POST", acceptedStatusCodes: [200, 202]
    )
    return try JSONDecoder().decode(ConfigurationReloadResult.self, from: responseBody)
  }

  func requestShutdown() async throws {
    _ = try await fetchStatus()
    _ = try await request(path: "/v1/control/shutdown", method: "POST", acceptedStatusCodes: [202])
  }

  func updateMaximumMlxMemoryGigabytes(_ maximumMlxMemoryGigabytes: UInt64?) async throws -> String {
    _ = try await fetchStatus()
    let requestBody = try JSONEncoder().encode(
      MaximumMlxMemoryRequest(maximumMlxMemoryGigabytes: maximumMlxMemoryGigabytes))
    let responseBody = try await request(
      path: "/v1/config/maximum-mlx-memory", method: "PUT", requestBody: requestBody,
      acceptedStatusCodes: [200, 202], timeoutInterval: maximumMlxMemoryUpdateTimeoutSeconds)
    return try JSONDecoder().decode(ConfigurationReloadResult.self, from: responseBody).message
  }

  /// Saves the choice in config.json through the engine, so Observatory's Settings page
  /// and this popover always show the same stored value.
  func updateMenuBarSetting(_ menuBarSwitch: MenuBarSwitch, isOn: Bool) async throws {
    _ = try await fetchStatus()
    let requestBody = try JSONSerialization.data(withJSONObject: [menuBarSwitch.rawValue: isOn])
    _ = try await request(
      path: "/v1/config/menu-bar", method: "PUT", requestBody: requestBody,
      acceptedStatusCodes: [200])
  }

  /// Saves `chunking.neural_engine_prefill_mode` (`"off"`, `"thermal_offload"`, or
  /// `"concurrent_overlap"`) in `config.json` through the engine so Observatory and the menu bar
  /// always agree.
  func updateNeuralEnginePrefillMode(
    isEnabled: Bool,
    modelIdentifier: String?
  ) async throws -> String {
    try await updateNeuralEnginePrefillMode(
      isEnabled ? "thermal_offload" : "off", modelIdentifier: modelIdentifier)
  }

  func updateNeuralEnginePrefillMode(
    _ mode: String,
    modelIdentifier: String?
  ) async throws -> String {
    _ = try await fetchStatus()
    var payload: [String: Any] = [
      "neural_engine_prefill_mode": mode
    ]
    if let modelIdentifier, !modelIdentifier.isEmpty {
      payload["model_id"] = modelIdentifier
    }
    let requestBody = try JSONSerialization.data(withJSONObject: payload)
    let responseBody = try await request(
      path: "/v1/config/neural-engine-prefill", method: "PUT", requestBody: requestBody,
      acceptedStatusCodes: [200], timeoutInterval: 30)
    if let decoded = try? JSONSerialization.jsonObject(with: responseBody) as? [String: Any],
      let reloadHttpStatus = decoded["reload_http_status"] as? Int,
      reloadHttpStatus == 409
    {
      return "Saved. Applies once the current request finishes."
    }
    switch mode {
    case "concurrent_overlap":
      return "Neural Engine concurrent overlap turned on."
    case "thermal_offload":
      return "Neural Engine thermal offload turned on."
    default:
      return "Neural Engine prefill turned off."
    }
  }

  func healthIsAvailable() async -> Bool {
    // Lifecycle decisions only need to know whether this channel's endpoint is
    // occupied. Every control operation separately verifies channel identity.
    (try? await request(path: "/health", method: "GET", acceptedStatusCodes: [200])) != nil
  }

  func modelsAreAvailable() async -> Bool {
    guard let responseBody = try? await request(
      path: "/v1/models", method: "GET", acceptedStatusCodes: [200]
    ), let modelsDocument = try? JSONDecoder().decode(ModelsDocument.self, from: responseBody)
    else { return false }
    return !modelsDocument.data.isEmpty
  }

  private func request(
    path: String,
    method: String,
    requestBody: Data? = nil,
    acceptedStatusCodes: Set<Int>,
    timeoutInterval: TimeInterval = 2
  ) async throws -> Data {
    let endpointURL = try applicationIdentity.endpointURL(path: path)
    var daemonRequest = URLRequest(url: endpointURL)
    daemonRequest.httpMethod = method
    daemonRequest.httpBody = requestBody
    if requestBody != nil { daemonRequest.setValue("application/json", forHTTPHeaderField: "Content-Type") }
    daemonRequest.timeoutInterval = timeoutInterval
    let (responseBody, response) = try await urlSession.data(for: daemonRequest)
    guard responseBody.count <= maximumDaemonResponseByteCount else {
      throw DaemonClientError.responseTooLarge
    }
    guard let httpResponse = response as? HTTPURLResponse else {
      throw DaemonClientError.unexpectedResponse
    }
    guard acceptedStatusCodes.contains(httpResponse.statusCode) else {
      let serverMessage = try? JSONDecoder().decode(ConfigurationReloadResult.self, from: responseBody)
      if let serverMessage {
        throw DaemonClientError.serverRejected(serverMessage.message)
      }
      throw DaemonClientError.serverRejected(
        "Server returned HTTP \(httpResponse.statusCode)"
      )
    }
    return responseBody
  }
}

private struct ModelsDocument: Decodable {
  let data: [ModelIdentity]
}

private struct ModelIdentity: Decodable {
  let id: String
}

struct ConfigurationReloadResult: Decodable, Equatable {
  let message: String
  let workerRestartCompleted: Bool
  let workerRuntimeFeatureConfiguration: WorkerRuntimeFeatureConfiguration?
  let restApiRestartRequired: Bool?
  let candidateGeneration: String?
  let effectiveGeneration: String?

  init(
    message: String,
    workerRestartCompleted: Bool = false,
    workerRuntimeFeatureConfiguration: WorkerRuntimeFeatureConfiguration? = nil,
    restApiRestartRequired: Bool? = nil,
    candidateGeneration: String? = nil,
    effectiveGeneration: String? = nil
  ) {
    self.message = message
    self.workerRestartCompleted = workerRestartCompleted
    self.workerRuntimeFeatureConfiguration = workerRuntimeFeatureConfiguration
    self.restApiRestartRequired = restApiRestartRequired
    self.candidateGeneration = candidateGeneration
    self.effectiveGeneration = effectiveGeneration
  }

  enum CodingKeys: String, CodingKey {
    case message
    case workerRestartCompleted = "worker_restart_completed"
    case workerRuntimeFeatureConfiguration = "worker_runtime_feature_configuration"
    case restApiRestartRequired = "rest_api_restart_required"
    case candidateGeneration = "candidate_generation"
    case effectiveGeneration = "effective_generation"
  }

  init(from decoder: Decoder) throws {
    let container = try decoder.container(keyedBy: CodingKeys.self)
    message = try container.decode(String.self, forKey: .message)
    let decodedWorkerRestartCompleted = try container.decodeIfPresent(
      Bool.self, forKey: .workerRestartCompleted)
    if let decodedWorkerRestartCompleted {
      workerRestartCompleted = decodedWorkerRestartCompleted
    } else {
      workerRestartCompleted = false
    }
    workerRuntimeFeatureConfiguration = try container.decodeIfPresent(
      WorkerRuntimeFeatureConfiguration.self, forKey: .workerRuntimeFeatureConfiguration)
    restApiRestartRequired = try container.decodeIfPresent(Bool.self, forKey: .restApiRestartRequired)
    candidateGeneration = try container.decodeIfPresent(String.self, forKey: .candidateGeneration)
    effectiveGeneration = try container.decodeIfPresent(String.self, forKey: .effectiveGeneration)
  }
}

private struct MaximumMlxMemoryRequest: Encodable {
  let maximumMlxMemoryGigabytes: UInt64?

  enum CodingKeys: String, CodingKey { case maximumMlxMemoryGigabytes = "maximum_mlx_memory_gb" }
}

/// The menu bar switches stored in config.json's `menu_bar` section, named as the file names them.
enum MenuBarSwitch: String, CaseIterable, Sendable {
  case progressAndSpeed = "show_progress_and_speed"
  case technicalDetails = "show_technical_details"
}

enum DaemonClientError: LocalizedError {
  case invalidEndpoint
  case responseTooLarge
  case unexpectedResponse
  case serverRejected(String)
  case wrongInstance(expected: String, connected: String)
  case wrongStateDirectory(expected: String, connected: String)

  /// True when an Astronomical engine answered and said it is not this
  /// app's. An answer that names no channel is some other program on the
  /// address, which quitting another copy of Astronomical would not fix.
  var namesAnotherInstall: Bool {
    switch self {
    case let .wrongInstance(_, connected): connected != DaemonClientError.unidentifiedInstanceLabel
    case .wrongStateDirectory: true
    case .invalidEndpoint, .responseTooLarge, .unexpectedResponse, .serverRejected: false
    }
  }

  static let unidentifiedInstanceLabel = "unidentified"

  var errorDescription: String? {
    switch self {
    case .invalidEndpoint: "The local server address is invalid"
    case .responseTooLarge: "The server control response was too large"
    case .unexpectedResponse: "The server returned an invalid response"
    case let .serverRejected(serverMessage): serverMessage
    case let .wrongInstance(expected, connected):
      "Expected the \(expected) server, but the \(connected) instance answered"
    case let .wrongStateDirectory(expected, connected):
      "Expected server state \(expected), but the connected instance reported \(connected)"
    }
  }
}
