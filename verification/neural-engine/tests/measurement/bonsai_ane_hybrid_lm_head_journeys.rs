//! Same-sitting A-B-A benchmark and logit parity verification for the optional
//! hybrid Metal GPU 2-bit ternary tied LM head (`#3481`) against pure-ANE
//! `output_head.mlmodelc` on a real 24-layer Ternary-Bonsai-2-2B bundle.

use std::error::Error;
use std::time::Instant;

use astronomical_neural_engine_research::numerical_comparison::compare_values;
use bonsai_ane::{BonsaiAneLoadOptions, LoadedBonsaiAneModel, load_bonsai_ane_bundle_with_options};
use serial_test::serial;
use test_harness::test_run::TestRunContext;

use super::bonsai_ane_bundle_journeys::{AneTimedReply, run_timed_reply, warm_up_bundle};
use crate::support::bonsai_gpu_reference::BonsaiGpuReference;
use crate::support::bonsai_tokenizer::BonsaiTokenizer;

const LOG_LABEL: &str = "bonsai-hybrid-lm-head";
const QUESTION: &str = "Using the code above, write a Python function total_weight_kilograms(parcels) that returns the sum of the weights of a list of Parcel objects. Reply with the code only.";
const MINIMUM_PARITY_COSINE: f64 = 0.9999;

fn median_decode_tps_and_ms(reply: &AneTimedReply) -> (f64, f64) {
    if reply.decode_token_seconds.is_empty() {
        return (0.0, 0.0);
    }
    let mut sorted_ms: Vec<f64> = reply
        .decode_token_seconds
        .iter()
        .map(|secs| secs * 1_000.0)
        .collect();
    sorted_ms.sort_by(f64::total_cmp);
    let median_ms = sorted_ms[sorted_ms.len() / 2];
    (1_000.0 / median_ms, median_ms)
}

fn measure_isolated_head_medians(
    model: &mut LoadedBonsaiAneModel,
) -> Result<(f64, f64), Box<dyn Error>> {
    let mut metal_isolated_ms = Vec::with_capacity(64);
    let mut ane_isolated_ms = Vec::with_capacity(64);
    model.stack.set_prefer_metal_lm_head(true);
    for _ in 0..64 {
        let started = Instant::now();
        model.stack.predict_head_from_last_step(1)?;
        metal_isolated_ms.push(started.elapsed().as_secs_f64() * 1_000.0);
    }
    model.stack.set_prefer_metal_lm_head(false);
    for _ in 0..64 {
        let started = Instant::now();
        model.stack.predict_head_from_last_step(1)?;
        ane_isolated_ms.push(started.elapsed().as_secs_f64() * 1_000.0);
    }
    metal_isolated_ms.sort_by(f64::total_cmp);
    ane_isolated_ms.sort_by(f64::total_cmp);
    Ok((ane_isolated_ms[32], metal_isolated_ms[32]))
}

fn verify_hybrid_head_parity(
    prompt_1548: &[u32],
    ane_1548: &AneTimedReply,
    metal_1548: &AneTimedReply,
) -> Result<(), Box<dyn Error>> {
    let head_parity = compare_values(&ane_1548.prompt_end_logits, &metal_1548.prompt_end_logits)?;
    assert_eq!(head_parity.non_finite_candidate_count, 0);
    assert!(
        head_parity.cosine_similarity >= MINIMUM_PARITY_COSINE,
        "Metal vs ANE head cosine {:.6} < {MINIMUM_PARITY_COSINE}",
        head_parity.cosine_similarity
    );

    let gpu = BonsaiGpuReference::load();
    let gpu_ref = gpu.reply_reference(prompt_1548, &[]);
    let gpu_vs_metal = compare_values(&gpu_ref.prompt_end_logits, &metal_1548.prompt_end_logits)?;
    let gpu_vs_ane = compare_values(&gpu_ref.prompt_end_logits, &ane_1548.prompt_end_logits)?;
    let top1_head_matches = ane_1548
        .greedy_tokens
        .iter()
        .zip(metal_1548.greedy_tokens.iter())
        .filter(|(a, b)| a == b)
        .count();
    eprintln!(
        "[{LOG_LABEL}] parity (1548-tok): Metal-vs-ANE cos={:.6} (non_finite={}, top1={}/{}) | Metal-vs-GPU cos={:.6} | ANE-vs-GPU cos={:.6}",
        head_parity.cosine_similarity,
        head_parity.non_finite_candidate_count,
        top1_head_matches,
        ane_1548
            .greedy_tokens
            .len()
            .min(metal_1548.greedy_tokens.len()),
        gpu_vs_metal.cosine_similarity,
        gpu_vs_ane.cosine_similarity,
    );
    assert_eq!(gpu_vs_metal.non_finite_candidate_count, 0);
    assert!(
        gpu_vs_metal.cosine_similarity >= MINIMUM_PARITY_COSINE,
        "Metal head vs GPU cosine {:.6} < {MINIMUM_PARITY_COSINE}",
        gpu_vs_metal.cosine_similarity
    );
    Ok(())
}

#[test]
#[ignore = "needs Apple Silicon ANE + Metal GPU, source Bonsai checkpoint, and packaged bundle"]
#[serial(neural_engine)]
fn should_benchmark_bonsai_hybrid_metal_lm_head_against_pure_ane_and_gpu()
-> Result<(), Box<dyn Error>> {
    let context = TestRunContext::current();
    let bundle_dir = context.required_reference_artifact_path();
    let mut model = load_bonsai_ane_bundle_with_options(
        &bundle_dir,
        None,
        BonsaiAneLoadOptions {
            enable_hybrid_metal_lm_head: true,
        },
    )?;
    assert!(
        model.stack.uses_metal_lm_head(),
        "hybrid Metal LM head should attach cleanly on macOS Apple Silicon"
    );

    let tokenizer = BonsaiTokenizer::load();
    let prompt_1548 = tokenizer.fixture_question_tokens(QUESTION, 3 * 512);
    let prompt_5000 = tokenizer.fixture_question_tokens(QUESTION, 5_000);
    let prompt_65 = tokenizer.fixture_question_tokens(QUESTION, 64);
    for use_metal in [false, true] {
        model.stack.set_prefer_metal_lm_head(use_metal);
        warm_up_bundle(&mut model, &prompt_1548)?;
    }

    model.stack.set_prefer_metal_lm_head(false);
    let ane_65_a = run_timed_reply(&mut model, &tokenizer, &prompt_65, false)?;
    let ane_1548 = run_timed_reply(&mut model, &tokenizer, &prompt_1548, true)?;
    let ane_5000 = run_timed_reply(&mut model, &tokenizer, &prompt_5000, false)?;

    model.stack.set_prefer_metal_lm_head(true);
    let metal_65 = run_timed_reply(&mut model, &tokenizer, &prompt_65, false)?;
    let metal_1548 = run_timed_reply(&mut model, &tokenizer, &prompt_1548, true)?;
    let metal_5000 = run_timed_reply(&mut model, &tokenizer, &prompt_5000, false)?;

    model.stack.set_prefer_metal_lm_head(false);
    let ane_65_b = run_timed_reply(&mut model, &tokenizer, &prompt_65, false)?;
    let (ane_iso_ms, metal_iso_ms) = measure_isolated_head_medians(&mut model)?;

    let (ane_65_a_tps, ane_65_a_ms) = median_decode_tps_and_ms(&ane_65_a);
    let (metal_65_tps, metal_65_ms) = median_decode_tps_and_ms(&metal_65);
    let (ane_65_b_tps, ane_65_b_ms) = median_decode_tps_and_ms(&ane_65_b);
    let (ane_1548_tps, ane_1548_ms) = median_decode_tps_and_ms(&ane_1548);
    let (metal_1548_tps, metal_1548_ms) = median_decode_tps_and_ms(&metal_1548);
    let (ane_5000_tps, ane_5000_ms) = median_decode_tps_and_ms(&ane_5000);
    let (metal_5000_tps, metal_5000_ms) = median_decode_tps_and_ms(&metal_5000);

    eprintln!(
        "[{LOG_LABEL}] isolated head median (64 calls): ANE={ane_iso_ms:.3}ms | Metal={metal_iso_ms:.3}ms | delta={:+.3}ms",
        ane_iso_ms - metal_iso_ms,
    );
    eprintln!(
        "[{LOG_LABEL}] 65-tok   | ANE-A: {ane_65_a_tps:.1} tok/s ({ane_65_a_ms:.2}ms) | Metal: {metal_65_tps:.1} tok/s ({metal_65_ms:.2}ms) | ANE-B: {ane_65_b_tps:.1} tok/s ({ane_65_b_ms:.2}ms)"
    );
    eprintln!(
        "[{LOG_LABEL}] 1548-tok | ANE: prefill={:.0} dec={ane_1548_tps:.1} ({ane_1548_ms:.2}ms) | Metal: prefill={:.0} dec={metal_1548_tps:.1} ({metal_1548_ms:.2}ms)",
        prompt_1548.len() as f64 / ane_1548.prompt_seconds,
        prompt_1548.len() as f64 / metal_1548.prompt_seconds,
    );
    eprintln!(
        "[{LOG_LABEL}] 5004-tok | ANE: prefill={:.0} dec={ane_5000_tps:.1} ({ane_5000_ms:.2}ms) | Metal: prefill={:.0} dec={metal_5000_tps:.1} ({metal_5000_ms:.2}ms)",
        prompt_5000.len() as f64 / ane_5000.prompt_seconds,
        prompt_5000.len() as f64 / metal_5000.prompt_seconds,
    );

    verify_hybrid_head_parity(&prompt_1548, &ane_1548, &metal_1548)
}
