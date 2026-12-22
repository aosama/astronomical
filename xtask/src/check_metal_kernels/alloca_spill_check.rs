//! Static thread-memory `alloca` spill detector for compiled Metal AIR LLVM IR.
//!
//! Apple's offline Metal compiler (`xcrun -sdk macosx metal -S -O2`) promotes
//! scalar locals and statically-indexed register arrays into SSA registers.
//! Any large array `alloca` that survives `-O2` forces thread-local device
//! memory spilling on Apple Silicon GPUs, which silently collapses memory
//! bandwidth without breaking numerical exactness (issue #3430).

/// Default maximum total array `alloca` bytes permitted in a single compiled
/// `-O2` Metal AIR function for all new and clean kernels.
pub(crate) const MAX_THREAD_MEMORY_ARRAY_ALLOCA_BYTES: usize = 128;

/// Monotone ratchet ceilings for pre-existing kernels whose `-O2` AIR
/// currently retains larger array `alloca`s. No listed kernel may grow above
/// its recorded ceiling, and no new kernel may be added here.
const GRANDFATHERED_KERNEL_ALLOCA_BUDGETS: &[(&str, usize)] = &[
    ("astro_family_qwen4_flash_next_hc_decode_norm_down", 184),
    (
        "astro_family_qwen4_flash_next_indexer_block_scores_direct",
        288,
    ),
    (
        "astro_family_qwen4_flash_next_sparse_block_sdpa_prefill",
        400,
    ),
    (
        "astro_family_qwen4_flash_next_sparse_block_sdpa_prefill_nax",
        176,
    ),
    ("astro_family_qwen_model_core_gated_delta_chunk_wy_nax", 136),
    ("astro_family_qwen_model_core_gated_delta_sequence", 1840),
    (
        "astro_family_qwen_model_core_gated_delta_sequence_checkpoints",
        1840,
    ),
    ("astro_family_qwen_model_core_gated_delta_tree", 192),
    ("astro_family_qwen_model_core_moe_decode_gate_up", 560),
    ("astro_family_qwen_model_core_moe_decode_gate_up_topk", 688),
    ("astro_family_qwen_model_core_moe_decode_shared_down", 208),
    ("astro_family_qwen_model_core_moe_softmax_topk", 272),
    (
        "astro_family_qwen_model_core_quantized_kv_prefill_sdpa",
        416,
    ),
    (
        "astro_family_qwen_model_core_quantized_kv_tree_attention_partials",
        176,
    ),
    (
        "astro_family_qwen_model_core_row_exact_tree_attention_one_row_partials",
        256,
    ),
    (
        "astro_family_qwen_model_core_row_exact_tree_attention_partials",
        640,
    ),
    ("astro_primitive_register_ordered_prefill_matmul_2bit", 320),
    ("astro_primitive_register_ordered_prefill_matmul_4bit", 320),
    ("astro_primitive_row_batched_matmul_4bit", 194),
    ("astro_primitive_softmax_pool_index_keys", 160),
    (
        "astro_primitive_sorted_expert_gate_up_swiglu_2bit_token_rows",
        256,
    ),
    (
        "astro_primitive_sorted_expert_gate_up_swiglu_4bit_8bit_token_rows",
        256,
    ),
    (
        "astro_primitive_sorted_expert_gate_up_swiglu_4bit_token_rows",
        256,
    ),
    (
        "astro_primitive_sorted_expert_gate_up_swiglu_5bit_token_rows",
        256,
    ),
    (
        "astro_primitive_sorted_expert_gate_up_swiglu_6bit_token_rows",
        256,
    ),
    (
        "astro_primitive_sorted_expert_gate_up_swiglu_8bit_4bit_token_rows",
        256,
    ),
    (
        "astro_primitive_sorted_expert_gate_up_swiglu_8bit_token_rows",
        256,
    ),
    ("astro_primitive_sorted_expert_matmul_4bit", 288),
    ("astro_primitive_sorted_expert_matmul_4bit_token_rows", 288),
    ("astro_primitive_sorted_expert_tiled_matmul_2bit", 256),
    ("astro_primitive_sorted_expert_tiled_matmul_4bit", 256),
    ("astro_primitive_sorted_expert_tiled_matmul_5bit", 256),
    ("astro_primitive_sorted_expert_tiled_matmul_6bit", 256),
    ("astro_primitive_sorted_expert_tiled_matmul_8bit", 256),
    ("astro_primitive_vocabulary_top_k", 160),
    ("astro_primitive_vocabulary_top_k_chunks", 160),
    ("astro_primitive_vocabulary_top_k_merge", 160),
];

/// Returns the thread-memory array `alloca` byte ceiling for a compile job
/// whose description begins with the registered kernel name.
pub(crate) fn array_alloca_budget_for_job(job_description: &str) -> usize {
    let kernel_name = job_description.split_whitespace().next().unwrap_or("");
    GRANDFATHERED_KERNEL_ALLOCA_BUDGETS
        .iter()
        .find_map(|(listed_name, budget_bytes)| {
            (*listed_name == kernel_name).then_some(*budget_bytes)
        })
        .unwrap_or(MAX_THREAD_MEMORY_ARRAY_ALLOCA_BYTES)
}

/// One surviving array `alloca` instruction found in optimized AIR LLVM IR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ThreadMemoryAllocaFinding {
    pub(crate) function_name: String,
    pub(crate) instruction_line: String,
    pub(crate) estimated_bytes: usize,
}

/// Scans textual `-O2` Metal AIR LLVM IR for surviving array `alloca`
/// instructions whose size (or per-function sum) exceeds `max_allowed_bytes`.
pub(crate) fn find_oversized_thread_memory_allocas(
    air_ir_text: &str,
    max_allowed_bytes: usize,
) -> Vec<ThreadMemoryAllocaFinding> {
    let mut findings = Vec::new();
    let mut current_function = String::from("<top-level>");
    let mut function_findings: Vec<ThreadMemoryAllocaFinding> = Vec::new();
    let mut function_total_bytes = 0usize;

    for raw_line in air_ir_text.lines() {
        let trimmed_line = raw_line.trim();
        if let Some(function_name) = parse_ir_function_header(trimmed_line) {
            flush_function_findings(
                &mut findings,
                &mut function_findings,
                function_total_bytes,
                max_allowed_bytes,
            );
            current_function = function_name;
            function_total_bytes = 0;
            continue;
        }
        if trimmed_line == "}" {
            flush_function_findings(
                &mut findings,
                &mut function_findings,
                function_total_bytes,
                max_allowed_bytes,
            );
            function_total_bytes = 0;
            continue;
        }
        if let Some(array_bytes) = parse_array_alloca_bytes(trimmed_line) {
            function_total_bytes = function_total_bytes.saturating_add(array_bytes);
            function_findings.push(ThreadMemoryAllocaFinding {
                function_name: current_function.clone(),
                instruction_line: trimmed_line.to_owned(),
                estimated_bytes: array_bytes,
            });
        }
    }
    flush_function_findings(
        &mut findings,
        &mut function_findings,
        function_total_bytes,
        max_allowed_bytes,
    );
    findings
}

fn flush_function_findings(
    all_findings: &mut Vec<ThreadMemoryAllocaFinding>,
    function_findings: &mut Vec<ThreadMemoryAllocaFinding>,
    function_total_bytes: usize,
    max_allowed_bytes: usize,
) {
    if function_total_bytes > max_allowed_bytes {
        all_findings.append(function_findings);
    } else {
        function_findings.clear();
    }
}

fn parse_ir_function_header(trimmed_line: &str) -> Option<String> {
    if !trimmed_line.starts_with("define ") {
        return None;
    }
    let after_at = trimmed_line.split_once('@')?.1;
    let raw_name = after_at.split('(').next()?.trim();
    Some(raw_name.trim_matches('"').to_owned())
}

/// Parses an LLVM IR array `alloca` line (for example
/// `%4 = alloca [64 x float], align 4`) and returns its byte size.
pub(crate) fn parse_array_alloca_bytes(trimmed_line: &str) -> Option<usize> {
    let after_alloca = trimmed_line.split_once("= alloca ")?.1.trim_start();
    let type_text = extract_leading_llvm_type(after_alloca)?;
    if !type_text.starts_with('[') {
        return None;
    }
    llvm_type_size_bytes(type_text)
}

/// Extracts the leading type token before the first top-level comma (such as
/// `[64 x float]` in `[64 x float], align 4, addrspace(5)`).
fn extract_leading_llvm_type(after_alloca: &str) -> Option<&str> {
    let mut bracket_depth = 0usize;
    let mut angle_depth = 0usize;
    let mut brace_depth = 0usize;
    for (byte_index, byte_value) in after_alloca.bytes().enumerate() {
        match byte_value {
            b'[' => bracket_depth += 1,
            b']' => bracket_depth = bracket_depth.saturating_sub(1),
            b'<' => angle_depth += 1,
            b'>' => angle_depth = angle_depth.saturating_sub(1),
            b'{' => brace_depth += 1,
            b'}' => brace_depth = brace_depth.saturating_sub(1),
            b',' if bracket_depth == 0 && angle_depth == 0 && brace_depth == 0 => {
                let candidate = after_alloca[..byte_index].trim();
                return (!candidate.is_empty()).then_some(candidate);
            }
            _ => {}
        }
    }
    let candidate = after_alloca.trim();
    (!candidate.is_empty()).then_some(candidate)
}

/// Computes the byte size of an LLVM IR scalar, vector, or nested array type.
fn llvm_type_size_bytes(type_text: &str) -> Option<usize> {
    let trimmed = type_text.trim();
    if let Some(inner_array) = trimmed
        .strip_prefix('[')
        .and_then(|without_open_bracket| without_open_bracket.strip_suffix(']'))
    {
        let (count_text, element_type_text) = inner_array.split_once(" x ")?;
        let element_count: usize = count_text.trim().parse().ok()?;
        let element_bytes = llvm_type_size_bytes(element_type_text)?;
        return element_count.checked_mul(element_bytes);
    }
    if let Some(inner_vector) = trimmed
        .strip_prefix('<')
        .and_then(|without_open_angle| without_open_angle.strip_suffix('>'))
    {
        let (lane_count_text, element_type_text) = inner_vector.split_once(" x ")?;
        let lane_count: usize = lane_count_text.trim().parse().ok()?;
        let element_bytes = llvm_type_size_bytes(element_type_text)?;
        return lane_count.checked_mul(element_bytes);
    }
    scalar_llvm_type_bytes(trimmed)
}

fn scalar_llvm_type_bytes(trimmed_type: &str) -> Option<usize> {
    if trimmed_type.ends_with('*') || trimmed_type == "ptr" {
        return Some(8);
    }
    match trimmed_type {
        "i1" | "i8" => Some(1),
        "i16" | "half" | "bfloat" => Some(2),
        "i32" | "float" => Some(4),
        "i64" | "double" => Some(8),
        "i128" => Some(16),
        _ => None,
    }
}

pub(crate) fn format_spill_violation(
    findings: &[ThreadMemoryAllocaFinding],
    max_allowed_bytes: usize,
) -> String {
    let total_bytes: usize = findings.iter().map(|finding| finding.estimated_bytes).sum();
    let mut lines = vec![format!(
        "optimized -O2 Metal AIR contains {total_bytes} bytes of thread-memory array alloca (limit: {max_allowed_bytes} bytes):"
    )];
    for finding in findings {
        lines.push(format!(
            "  in @{}: {} ({} bytes)",
            finding.function_name, finding.instruction_line, finding.estimated_bytes
        ));
    }
    lines.join("\n")
}
