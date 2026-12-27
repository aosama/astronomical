// Decodes the live local client summary projected on `GET /v1/status` (#3319).
// Keeps OS-verified process attribution separate from self-reported HTTP
// `User-Agent` headers so spoofed headers never masquerade as a verified app.

import Foundation

extension DaemonStatusDocument {
  struct VerifiedClientProcess: Codable, Equatable {
    let pid: UInt32
    let processName: String
    let executableName: String
    let executablePath: String?
    let parentAppName: String?

    enum CodingKeys: String, CodingKey {
      case pid
      case processName = "process_name"
      case executableName = "executable_name"
      case executablePath = "executable_path"
      case parentAppName = "parent_app_name"
    }
  }

  struct ActiveClientSummary: Codable, Equatable {
    let activityIdentifier: UInt64
    let verifiedProcess: VerifiedClientProcess?
    let userAgent: String?
    let transport: String
    let endpoint: String
    let modelIdentifier: String?
    let elapsedMilliseconds: UInt64

    enum CodingKeys: String, CodingKey {
      case activityIdentifier = "activity_id"
      case verifiedProcess = "verified_process"
      case userAgent = "user_agent"
      case transport
      case endpoint
      case modelIdentifier = "model_id"
      case elapsedMilliseconds = "elapsed_ms"
    }

    /// Concise single-line label for the Menu Bar popover's `Client` row.
    /// Shows only OS-verified process attribution (or a transport fallback when
    /// a short-lived peer closed before lookup), never elevating self-reported
    /// `User-Agent` headers as verified identity.
    var popoverLabel: String {
      if let verifiedProcess {
        let verifiedDisplayName =
          nonEmptyString(verifiedProcess.parentAppName)
          ?? nonEmptyString(verifiedProcess.executableName)
          ?? nonEmptyString(verifiedProcess.processName)
          ?? "Local process"
        return "\(verifiedDisplayName) (PID \(verifiedProcess.pid))"
      }
      return transport == "unix_ipc" ? "Unix socket" : "HTTP loopback"
    }
  }
}

private func nonEmptyString(_ candidate: String?) -> String? {
  guard let trimmed = candidate?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmed.isEmpty
  else {
    return nil
  }
  return trimmed
}
