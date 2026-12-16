//! Paired 12-round A/B verdicts comparing composed vs fused DFlash2 grouped
//! dynamic causal convolution across one full 5-layer drafter round (20 stage
//! calls: 5 layers x 2 sublayers x 2 stages) at both real DFlash2 drafter
//! widths: dense 27B (`H=5120`, `L=8`, `K=2`, `GS=16`) and MoE 35B-A3B
//! (`H=2048`, `L=8`, `K=2`, `GS=16`) (issue #2656).
//!
//! Run with `cargo measure grouped-dynamic-conv-verdict`. No model; seconds.

use std::path::Path;

use mlx_bridge::{MlxArray, MlxDtype};
use mlx_performance_profiler::{MeasuredJob, ReportLocation, compare_jobs};
use model_primitives::grouped_dynamic_convolution::{
    GroupedDynamicConvolutionInputs, GroupedDynamicConvolutionKernel, grouped_dynamic_convolution,
};
use model_serving::speculative_decoding::dflash_drafter::GroupedConvolutionShape;
use model_serving::speculative_decoding::dflash_drafter::grouped_dynamic_convolution::convolve_stage_composed;
use runtime_integration::MlxRuntime;
use serial_test::serial;

use super::k_row_verify_cost::initialize_runtime;
use super::verdict_text::metric_text;

const REPORT_SUBDIRECTORY: &str = "grouped-dynamic-conv-verdict";
const DRAFTER_LAYER_COUNT: usize = 5;
const SUBLAYERS_PER_LAYER: usize = 2;
const BLOCK_ROWS: i32 = 8;
const KERNEL_SIZE: i32 = 2;
const GROUP_SIZE: i32 = 16;

struct SublayerConvolutionFixture {
    stage0_rows: MlxArray,
    stage1_rows: MlxArray,
    predicted_kernels: MlxArray,
    base_kernel: MlxArray,
}

struct ConvolutionRoundPass<'fixture> {
    name: &'static str,
    use_fused_kernel: bool,
    runtime: &'fixture MlxRuntime,
    kernel: &'fixture GroupedDynamicConvolutionKernel,
    shape: GroupedConvolutionShape,
    sublayers: &'fixture [SublayerConvolutionFixture],
}

impl MeasuredJob for ConvolutionRoundPass<'_> {
    fn name(&self) -> &str {
        self.name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let mut outputs = Vec::with_capacity(self.sublayers.len() * 2);
        for sublayer in self.sublayers {
            for (stage, rows) in [(0, &sublayer.stage0_rows), (1, &sublayer.stage1_rows)] {
                let convolved = if self.use_fused_kernel {
                    grouped_dynamic_convolution(
                        self.runtime,
                        self.kernel,
                        &GroupedDynamicConvolutionInputs {
                            rows,
                            predicted_kernels: &sublayer.predicted_kernels,
                            base_kernel: &sublayer.base_kernel,
                            stage,
                            kernel_size: self.shape.kernel_size,
                            group_size: self.shape.group_size,
                        },
                    )
                } else {
                    convolve_stage_composed(
                        self.runtime,
                        rows,
                        &sublayer.predicted_kernels,
                        &sublayer.base_kernel,
                        stage,
                        &self.shape,
                    )
                }
                .map_err(|conv_error| conv_error.to_string())?;
                outputs.push(convolved);
            }
        }
        Ok(outputs)
    }
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure grouped-dynamic-conv-verdict"]
#[serial]
fn should_give_a_verdict_on_fused_grouped_dynamic_convolution_at_dflash2_shapes() {
    let runtime = initialize_runtime();
    let kernel = GroupedDynamicConvolutionKernel::declare().expect("kernel declares");
    let report_directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(REPORT_SUBDIRECTORY);
    std::fs::create_dir_all(&report_directory).expect("report directory builds");

    for (shape_index, (label, channel_count)) in [
        ("dense_27b_drafter_h5120", 5_120),
        ("moe_35b_drafter_h2048", 2_048),
    ]
    .into_iter()
    .enumerate()
    {
        let shape = GroupedConvolutionShape {
            channel_count,
            kernel_size: KERNEL_SIZE,
            group_size: GROUP_SIZE,
        };
        let sublayers = build_sublayer_fixtures(&runtime, shape_index as u64, shape);
        let mut composed = ConvolutionRoundPass {
            name: "composed_grouped_dynamic_conv",
            use_fused_kernel: false,
            runtime: &runtime,
            kernel: &kernel,
            shape,
            sublayers: &sublayers,
        };
        let mut fused = ConvolutionRoundPass {
            name: "fused_grouped_dynamic_conv",
            use_fused_kernel: true,
            runtime: &runtime,
            kernel: &kernel,
            shape,
            sublayers: &sublayers,
        };
        let comparison = compare_jobs(
            &mut composed,
            &mut fused,
            ReportLocation {
                title: "DFlash2 grouped dynamic convolution: composed vs fused",
                directory: &report_directory,
                file_base: label,
            },
        )
        .expect("comparison succeeds");
        assert_eq!(
            comparison.largest_output_difference, 0.0,
            "{label}: fused grouped dynamic convolution must be bit-identical to composed"
        );
        eprintln!(
            "[grouped-dynamic-conv-verdict] {label} (20 stages): job {} | GPU {} | host submission {} | max_abs_diff={:.2e}",
            metric_text(&comparison.job_wall, "fused"),
            metric_text(&comparison.gpu_span, "fused"),
            metric_text(&comparison.host_submission, "fused"),
            comparison.largest_output_difference,
        );
    }
    eprintln!(
        "[grouped-dynamic-conv-verdict] status=success pages={}",
        report_directory.display()
    );
}

fn build_sublayer_fixtures(
    runtime: &MlxRuntime,
    shape_index: u64,
    shape: GroupedConvolutionShape,
) -> Vec<SublayerConvolutionFixture> {
    let sublayer_count = DRAFTER_LAYER_COUNT * SUBLAYERS_PER_LAYER;
    let predicted_width = 2 * shape.kernel_size * shape.group_count();
    let mut fixtures = Vec::with_capacity(sublayer_count);
    for sublayer_index in 0..sublayer_count {
        let seed_base = 2_656 + shape_index * 1_000 + sublayer_index as u64 * 4;
        let stage0_rows = random_bf16(
            runtime,
            &[1, BLOCK_ROWS, shape.channel_count],
            1.0,
            seed_base,
        );
        let stage1_rows = random_bf16(
            runtime,
            &[1, BLOCK_ROWS, shape.channel_count],
            1.0,
            seed_base + 1,
        );
        let predicted_kernels = random_bf16(
            runtime,
            &[1, BLOCK_ROWS, predicted_width],
            0.25,
            seed_base + 2,
        );
        let base_kernel = random_bf16(
            runtime,
            &[2, shape.kernel_size, shape.channel_count],
            0.5,
            seed_base + 3,
        );
        runtime
            .evaluate_arrays(&[&stage0_rows, &stage1_rows, &predicted_kernels, &base_kernel])
            .expect("fixture tensors materialize");
        fixtures.push(SublayerConvolutionFixture {
            stage0_rows,
            stage1_rows,
            predicted_kernels,
            base_kernel,
        });
    }
    fixtures
}

fn random_bf16(runtime: &MlxRuntime, shape: &[i32], std_dev: f32, seed: u64) -> MlxArray {
    let key = runtime.random_key(seed).expect("random key builds");
    runtime
        .random_normal(shape, MlxDtype::BFloat16, 0.0, std_dev, &key)
        .expect("random bf16 tensor builds")
}
