//! Unit tests for native `[in_proj_qkv; in_proj_z; in_proj_b; in_proj_a]`
//! row offsets in `qwen35-moe`.

use super::NativeLinearAttentionLayout;

#[test]
fn should_compute_native_qkv_z_b_a_offsets_when_all_four_combined() {
    let layout = NativeLinearAttentionLayout::all_four([4096, 2048, 32, 32]);
    assert!(layout.is_all_four_combined);
    assert_eq!(layout.output_gate_row_offset(), 4096);
    assert_eq!(layout.update_rate_row_offset(), 6144);
    assert_eq!(layout.decay_interval_row_offset(), 6176);
}

#[test]
fn should_compute_split_rate_offsets_when_quantization_differs() {
    let layout = NativeLinearAttentionLayout::split([1024, 512], [8, 8]);
    assert!(!layout.is_all_four_combined);
    assert_eq!(layout.output_gate_row_offset(), 1024);
    assert_eq!(layout.update_rate_row_offset(), 0);
    assert_eq!(layout.decay_interval_row_offset(), 8);
}

#[test]
fn should_handle_zero_width_boundary_offsets() {
    let layout = NativeLinearAttentionLayout::all_four([0, 0, 0, 0]);
    assert_eq!(layout.output_gate_row_offset(), 0);
    assert_eq!(layout.update_rate_row_offset(), 0);
    assert_eq!(layout.decay_interval_row_offset(), 0);
}
