use super::alloca_spill_check::{
    MAX_THREAD_MEMORY_ARRAY_ALLOCA_BYTES, array_alloca_budget_for_job,
    find_oversized_thread_memory_allocas, format_spill_violation, parse_array_alloca_bytes,
};

#[test]
fn should_apply_default_budget_to_new_kernels_and_ratchet_budget_to_grandfathered_kernels() {
    assert_eq!(
        array_alloca_budget_for_job("astro_primitive_brand_new_kernel instantiation 1 metal4.0"),
        MAX_THREAD_MEMORY_ARRAY_ALLOCA_BYTES
    );
    assert_eq!(
        array_alloca_budget_for_job("astro_primitive_vocabulary_top_k instantiation 1 metal4.0"),
        MAX_THREAD_MEMORY_ARRAY_ALLOCA_BYTES
    );
    assert_eq!(
        array_alloca_budget_for_job(
            "astro_primitive_softmax_pool_index_keys instantiation 1 metal4.0"
        ),
        160
    );
}

#[test]
fn should_accept_register_only_ir_and_scalar_allocas_with_zero_findings() {
    let register_only_ir = r#"
define void @astro_test_kernel(float addrspace(1)* %out) {
entry:
  %scalar = alloca float, align 4
  %small = alloca [16 x float], align 4
  ret void
}
"#;
    let findings = find_oversized_thread_memory_allocas(
        register_only_ir,
        MAX_THREAD_MEMORY_ARRAY_ALLOCA_BYTES,
    );
    assert!(findings.is_empty());
}

#[test]
fn should_accept_array_alloca_at_exact_byte_boundary_and_reject_one_byte_over() {
    let boundary_ir = r#"
define void @boundary_kernel() {
entry:
  %buf = alloca [32 x float], align 4
  ret void
}
"#;
    assert!(find_oversized_thread_memory_allocas(boundary_ir, 128).is_empty());

    let over_boundary_ir = r#"
define void @over_boundary_kernel() {
entry:
  %buf = alloca [32 x float], align 4
  %extra = alloca [1 x i8], align 1
  ret void
}
"#;
    let findings = find_oversized_thread_memory_allocas(over_boundary_ir, 128);
    assert_eq!(findings.len(), 2);
    assert_eq!(findings[0].function_name, "over_boundary_kernel");
    assert_eq!(findings[0].estimated_bytes, 128);
    assert_eq!(findings[1].estimated_bytes, 1);
}

#[test]
fn should_detect_nested_and_vector_array_allocas_exceeding_budget() {
    let spilling_ir = r#"
define void @spilling_kernel() {
entry:
  %nested = alloca [8 x [16 x half]], align 2, addrspace(5)
  %vecs = alloca [16 x <4 x float>], align 16
  ret void
}
"#;
    let findings = find_oversized_thread_memory_allocas(spilling_ir, 128);
    assert_eq!(findings.len(), 2);
    assert_eq!(findings[0].estimated_bytes, 256);
    assert_eq!(findings[1].estimated_bytes, 256);

    let message = format_spill_violation(&findings, 128);
    assert!(message.contains("512 bytes"));
    assert!(message.contains("@spilling_kernel"));
}

#[test]
fn should_parse_array_alloca_bytes_and_ignore_non_array_lines() {
    assert_eq!(
        parse_array_alloca_bytes("%4 = alloca [64 x float], align 4"),
        Some(256)
    );
    assert_eq!(
        parse_array_alloca_bytes("%4 = alloca [16 x bfloat], align 2, addrspace(5)"),
        Some(32)
    );
    assert_eq!(parse_array_alloca_bytes("%4 = alloca float, align 4"), None);
    assert_eq!(
        parse_array_alloca_bytes("store float 0.0, float* %out"),
        None
    );
}
