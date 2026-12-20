import Foundation
import ThinTalkCore
import XCTest

final class VoiceActivityDetectorTests: XCTestCase {
  private func sineSamples(count: Int, amplitude: Float, frequencyHz: Float = 440.0) -> [Float] {
    (0..<count).map { sampleIndex in
      amplitude * sin(2.0 * .pi * frequencyHz * Float(sampleIndex) / 16_000.0)
    }
  }

  func test_should_preserve_pre_roll_on_speech_onset_and_commit_after_trailing_silence() {
    var detector = VoiceActivityDetector()
    // Subtle non-zero pre-roll (below speech threshold) right before speech onset.
    let preRollMarker = [Float](repeating: 0.001, count: 4_800)
    let idleEvents = detector.ingest(preRollMarker)
    XCTAssertEqual(idleEvents.count, 1)
    XCTAssertFalse(detector.isCapturingUtterance)

    // 400 ms of clear speech triggers onset (150 ms confirmation) and keeps capturing.
    let spokenSamples = sineSamples(count: 6_400, amplitude: 0.12)
    let speechEvents = detector.ingest(spokenSamples)
    XCTAssertTrue(speechEvents.contains(.speechStarted))
    XCTAssertTrue(detector.isCapturingUtterance)

    // 700 ms of trailing silence commits the utterance including the pre-roll window.
    let trailingSilence = [Float](repeating: 0.0, count: 11_200)
    let commitEvents = detector.ingest(trailingSilence)
    XCTAssertFalse(detector.isCapturingUtterance)
    let committedUtterances = commitEvents.compactMap { event -> [Float]? in
      guard case .utteranceCommitted(let samples) = event else { return nil }
      return samples
    }
    XCTAssertEqual(committedUtterances.count, 1)
    let committedSamples = committedUtterances[0]
    // 4,800-sample pre-roll window (including 2,560 onset sub-frames) + remaining
    // 3,840 spoken samples + 11,200 trailing silence = 19,840 samples total.
    XCTAssertEqual(committedSamples.count, 19_840)
    XCTAssertEqual(committedSamples[0], 0.001, accuracy: 0.0001)
  }

  func test_should_discard_brief_clicks_and_quiet_hum_without_committing() {
    var detector = VoiceActivityDetector()
    // 60 ms loud click (< 150 ms onset confirmation) followed by silence.
    let clickEvents = detector.ingest(sineSamples(count: 960, amplitude: 0.25))
    XCTAssertFalse(clickEvents.contains(.speechStarted))
    XCTAssertFalse(detector.isCapturingUtterance)

    // 1 second of quiet background hum below minimum speech threshold.
    let humEvents = detector.ingest(sineSamples(count: 16_000, amplitude: 0.001))
    XCTAssertFalse(humEvents.contains(.speechStarted))
    XCTAssertTrue(humEvents.allSatisfy { event in
      if case .utteranceCommitted = event { return false }
      return true
    })
  }

  func test_should_suppress_capture_and_emit_zero_level_while_muted() {
    var detector = VoiceActivityDetector()
    _ = detector.ingest(sineSamples(count: 4_800, amplitude: 0.15))
    XCTAssertTrue(detector.isCapturingUtterance)

    detector.setMuted(true)
    XCTAssertTrue(detector.isMuted)
    XCTAssertFalse(detector.isCapturingUtterance)
    XCTAssertNil(detector.commitCurrentUtterance())

    let mutedEvents = detector.ingest(sineSamples(count: 8_000, amplitude: 0.2))
    XCTAssertEqual(mutedEvents, [.levelChanged(0)])
    XCTAssertFalse(detector.isCapturingUtterance)
  }

  func test_should_ignore_low_speaker_bleed_and_trigger_barge_in_on_sustained_speech_while_assistant_speaks() {
    var detector = VoiceActivityDetector()
    detector.setAssistantSpeaking(true)

    // Moderate residual speaker bleed (RMS ~0.021: above normal 0.0095, below barge-in 0.035).
    let bleedEvents = detector.ingest(sineSamples(count: 6_400, amplitude: 0.03))
    XCTAssertFalse(bleedEvents.contains(.bargeInDetected))
    XCTAssertFalse(bleedEvents.contains(.speechStarted))
    XCTAssertTrue(detector.isAssistantSpeaking)

    // Sustained human interruption (RMS ~0.071 for 350 ms >= 250 ms barge-in confirmation).
    let interruptEvents = detector.ingest(sineSamples(count: 5_600, amplitude: 0.1))
    let bargeInIndex = interruptEvents.firstIndex(of: .bargeInDetected)
    let speechStartedIndex = interruptEvents.firstIndex(of: .speechStarted)
    XCTAssertNotNil(bargeInIndex)
    XCTAssertNotNil(speechStartedIndex)
    if let bargeInIndex, let speechStartedIndex {
      XCTAssertLessThan(bargeInIndex, speechStartedIndex)
    }
    XCTAssertFalse(detector.isAssistantSpeaking)
    XCTAssertTrue(detector.isCapturingUtterance)

    // Trailing silence commits the interrupting speech so the user's words are transcribed.
    let commitEvents = detector.ingest([Float](repeating: 0.0, count: 11_200))
    let didCommit = commitEvents.contains { event in
      if case .utteranceCommitted = event { return true }
      return false
    }
    XCTAssertTrue(didCommit)
  }

  func test_should_flush_active_utterance_immediately_on_commit_current_utterance() {
    var detector = VoiceActivityDetector()
    XCTAssertNil(detector.commitCurrentUtterance())

    _ = detector.ingest(sineSamples(count: 4_800, amplitude: 0.15))
    XCTAssertTrue(detector.isCapturingUtterance)

    let flushedSamples = detector.commitCurrentUtterance()
    XCTAssertNotNil(flushedSamples)
    XCTAssertGreaterThanOrEqual(flushedSamples?.count ?? 0, AudioPCMPackaging.minimumDurationSamples)
    XCTAssertFalse(detector.isCapturingUtterance)
    XCTAssertNil(detector.commitCurrentUtterance())
  }

  func test_should_auto_commit_at_maximum_utterance_duration_boundary() {
    let shortCapConfig = VoiceActivityConfiguration(
      preRollSamples: 1_600,
      normalOnsetConfirmationSamples: 1_600,
      trailingSilenceCommitSamples: 8_000,
      maximumUtteranceSamples: 8_000)
    var detector = VoiceActivityDetector(configuration: shortCapConfig)

    let continuousSpeech = sineSamples(count: 8_000, amplitude: 0.12)
    let events = detector.ingest(continuousSpeech)
    let committedUtterances = events.compactMap { event -> [Float]? in
      guard case .utteranceCommitted(let samples) = event else { return nil }
      return samples
    }
    XCTAssertEqual(committedUtterances.count, 1)
    XCTAssertEqual(committedUtterances[0].count, 8_000)
    XCTAssertFalse(detector.isCapturingUtterance)
  }

  func test_should_freeze_noise_floor_reject_post_speech_reverb_tail_and_detect_normal_reply_after_tail() {
    var detector = VoiceActivityDetector()
    let baselineNoiseFloor = detector.noiseFloorRms
    detector.setAssistantSpeaking(true)

    // 4 seconds of sustained post-AEC speaker bleed (~0.021 RMS: above normal 0.0095, below barge-in 0.035).
    for _ in 0..<20 {
      _ = detector.ingest(sineSamples(count: 3_200, amplitude: 0.03))
    }
    XCTAssertEqual(detector.noiseFloorRms, baselineNoiseFloor, accuracy: 0.00001)

    // Assistant finishes speaking: 300 ms of decaying room reverb (~0.021 RMS) must NOT re-trigger self-echo.
    detector.setAssistantSpeaking(false)
    let reverbTailEvents = detector.ingest(sineSamples(count: 4_800, amplitude: 0.03))
    XCTAssertFalse(reverbTailEvents.contains(.speechStarted))
    XCTAssertFalse(detector.isCapturingUtterance)
    XCTAssertEqual(detector.noiseFloorRms, baselineNoiseFloor, accuracy: 0.00001)

    // 100 ms of quiet air drains the remaining 50 ms (800 samples) of the 350 ms tail guard,
    // after which soft casual speech (RMS ~0.014) triggers cleanly.
    _ = detector.ingest([Float](repeating: 0.0, count: 1_600))
    let replyEvents = detector.ingest(sineSamples(count: 4_800, amplitude: 0.02))
    XCTAssertTrue(replyEvents.contains(.speechStarted))
    XCTAssertTrue(detector.isCapturingUtterance)
  }

  func test_should_handle_empty_non_finite_unmute_and_short_commit_edges() {
    var detector = VoiceActivityDetector()
    XCTAssertTrue(detector.ingest([]).isEmpty)

    // Non-finite samples must not poison noiseFloorRms or trigger false onset.
    let nonFiniteEvents = detector.ingest([.nan, .infinity, -.infinity, 0.0])
    XCTAssertEqual(nonFiniteEvents, [.levelChanged(0)])
    XCTAssertTrue(detector.noiseFloorRms.isFinite)

    // Muting then unmuting recovers normal speech capture.
    detector.setMuted(true)
    _ = detector.ingest(sineSamples(count: 4_800, amplitude: 0.2))
    detector.setMuted(false)
    let eventsAfterUnmute = detector.ingest(sineSamples(count: 4_800, amplitude: 0.12))
    XCTAssertTrue(eventsAfterUnmute.contains(.speechStarted))

    // Too-short active capture returns nil on manual commit and resets cleanly.
    var shortDetector = VoiceActivityDetector(
      configuration: VoiceActivityConfiguration(
        preRollSamples: 640,
        normalOnsetConfirmationSamples: 640))
    _ = shortDetector.ingest(sineSamples(count: 640, amplitude: 0.15))
    XCTAssertTrue(shortDetector.isCapturingUtterance)
    XCTAssertNil(shortDetector.commitCurrentUtterance())
    XCTAssertFalse(shortDetector.isCapturingUtterance)
  }

  func test_should_adapt_to_elevated_ambient_room_floor_without_false_onset_and_commit_spoken_greeting() {
    let higherAmbientConfig = VoiceActivityConfiguration(initialNoiseFloorRms: 0.015)
    var detector = VoiceActivityDetector(configuration: higherAmbientConfig)

    // 1 second of steady 0.018 RMS ambient fan noise stays below 0.045 onset threshold and adapts floor up.
    let ambientEvents = detector.ingest(sineSamples(count: 16_000, amplitude: 0.025))
    XCTAssertFalse(ambientEvents.contains(.speechStarted))
    XCTAssertFalse(detector.isCapturingUtterance)
    XCTAssertGreaterThan(detector.noiseFloorRms, 0.015)

    // Spoken "Hello" (~0.10 RMS for 400 ms) followed by 700 ms back at 0.018 RMS ambient floor commits cleanly.
    let greetingEvents = detector.ingest(sineSamples(count: 6_400, amplitude: 0.14))
    XCTAssertTrue(greetingEvents.contains(.speechStarted))
    let hangoverEvents = detector.ingest(sineSamples(count: 11_200, amplitude: 0.025))
    let committedCount = hangoverEvents.filter { event in
      if case .utteranceCommitted = event { return true }
      return false
    }.count
    XCTAssertEqual(committedCount, 1)
    XCTAssertFalse(detector.isCapturingUtterance)
  }

  func test_should_enforce_exact_onset_boundary_zero_preroll_and_clear_unconfirmed_tail_spike_at_guard_expiry() {
    var boundaryDetector = VoiceActivityDetector(
      configuration: VoiceActivityConfiguration(preRollSamples: 0, normalOnsetConfirmationSamples: 3_200))
    // 3,199 samples (1 sample short of 3,200 confirmation) must not start utterance capture.
    _ = boundaryDetector.ingest([Float](repeating: 0.08, count: 3_199))
    XCTAssertFalse(boundaryDetector.isCapturingUtterance)
    let crossedEvents = boundaryDetector.ingest([0.08])
    XCTAssertTrue(crossedEvents.contains(.speechStarted))

    // Unconfirmed barge-in spike during the last sub-frames of postSpeechTailGuardSamples
    // must reset when the tail guard reaches 0 so 1 quiet decay sub-frame cannot trigger self-echo.
    var tailDetector = VoiceActivityDetector(
      configuration: VoiceActivityConfiguration(
        normalOnsetConfirmationSamples: 3_200,
        bargeInOnsetConfirmationSamples: 4_000,
        postSpeechTailGuardSamples: 3_200))
    tailDetector.setAssistantSpeaking(true)
    tailDetector.setAssistantSpeaking(false)
    // 3,200 samples >= bargeIn threshold drains the tail guard while staying below 4,000 barge-in confirmation.
    let tailSpikeEvents = tailDetector.ingest(sineSamples(count: 3_200, amplitude: 0.08))
    XCTAssertFalse(tailSpikeEvents.contains(.speechStarted))
    // Next 320-sample sub-frame at mild ~0.028 RMS must start from 0 pending samples, not 3,200.
    let postGuardDecayEvents = tailDetector.ingest(sineSamples(count: 320, amplitude: 0.04))
    XCTAssertFalse(postGuardDecayEvents.contains(.speechStarted))
    XCTAssertFalse(tailDetector.isCapturingUtterance)
  }

  func test_should_capture_soft_single_word_hello_and_reject_sub_threshold_murmur_under_default_configuration() throws {
    // Negative: sustained 500 ms sub-threshold breath (~0.0085 RMS < 0.0095 floor) stays idle.
    var murmurDetector = VoiceActivityDetector()
    let murmurEvents = murmurDetector.ingest(sineSamples(count: 8_000, amplitude: 0.012))
    XCTAssertFalse(murmurEvents.contains(.speechStarted))
    XCTAssertFalse(murmurDetector.isCapturingUtterance)

    // Positive + Boundary: in a quiet room, 50 ms breathy "h" aspirate (~0.004 RMS), 7 sub-frames
    // (2,240 samples) of soft ~0.0113 RMS vowel stays unconfirmed, 8th sub-frame (2,560 >= 2,400)
    // confirms onset, 100 ms soft ~0.007 RMS trailing vowel holds continuation hysteresis, and 700 ms silence commits.
    var helloDetector = VoiceActivityDetector()
    _ = helloDetector.ingest([Float](repeating: 0.004, count: 800))
    let sevenSubFrames = helloDetector.ingest(sineSamples(count: 2_240, amplitude: 0.016))
    XCTAssertFalse(sevenSubFrames.contains(.speechStarted))
    let eighthSubFrame = helloDetector.ingest(sineSamples(count: 320, amplitude: 0.016))
    XCTAssertTrue(eighthSubFrame.contains(.speechStarted))
    _ = helloDetector.ingest(sineSamples(count: 1_600, amplitude: 0.010))
    let commitEvents = helloDetector.ingest([Float](repeating: 0.0, count: 11_200))
    let committedUtterances = commitEvents.compactMap { event -> [Float]? in
      guard case .utteranceCommitted(let samples) = event else { return nil }
      return samples
    }
    XCTAssertEqual(committedUtterances.count, 1)
    let firstCommitted = try XCTUnwrap(committedUtterances.first)
    XCTAssertEqual(firstCommitted[0], 0.004, accuracy: 0.0001)
  }
}
