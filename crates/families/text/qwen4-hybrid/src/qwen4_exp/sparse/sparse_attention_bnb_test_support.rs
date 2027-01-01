//! Shared test fixtures and parity helpers for QSA convex branch-and-bound
//! decode/verify (`Q <= 8`) and dual-ball prefill (`Q > 8`) GPU unit tests.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};

use super::{QsaBranchAndBoundInputs, build_superblock_pyramid_for_prefix};
use crate::qwen4_exp::sparse_attention_kernels::SparseAttentionKernels;
use crate::qwen4_exp::sparse_attention_proof::proven_sparse_attention_kernels;

pub(in crate::qwen4_exp::sparse) fn bnb_test_runtime_and_kernels(
    memory_gib: usize,
    cache_mib: usize,
) -> (MlxRuntime, SparseAttentionKernels) {
    let runtime = bnb_test_runtime(memory_gib, cache_mib);
    let kernels = proven_sparse_attention_kernels(&runtime)
        .expect("startup proof runs")
        .expect("sparse attention kernels enabled");
    (runtime, kernels)
}

pub(in crate::qwen4_exp::sparse) fn bnb_test_runtime(
    memory_gib: usize,
    cache_mib: usize,
) -> MlxRuntime {
    let limits = MlxMemoryLimits::new(memory_gib * 1_073_741_824, cache_mib * 1_048_576)
        .expect("valid limits");
    MlxRuntime::initialize(limits).expect("MLX runtime initializes")
}

pub(in crate::qwen4_exp::sparse) fn build_periodic_tie_block_keys(
    runtime: &MlxRuntime,
    block_count: i32,
    period_blocks: usize,
    (pattern_stride, frequency): (usize, f32),
) -> MlxArray {
    let mut raw_keys = Vec::with_capacity(block_count as usize * 128);
    for block_index in 0..block_count as usize {
        let pattern_id = block_index % period_blocks;
        for dim_index in 0..128_usize {
            raw_keys
                .push(((pattern_id * pattern_stride + dim_index) as f32 * frequency).cos() * 0.5);
        }
    }
    runtime
        .astype(
            &runtime
                .array_from_f32(&raw_keys, &[1, 1, block_count, 128])
                .expect("raw tie keys"),
            MlxDtype::BFloat16,
        )
        .expect("bf16 tie keys")
}

pub(in crate::qwen4_exp::sparse) struct BnbParityCase<'a> {
    pub(in crate::qwen4_exp::sparse) queries: &'a MlxArray,
    pub(in crate::qwen4_exp::sparse) block_keys: &'a MlxArray,
    pub(in crate::qwen4_exp::sparse) complete_counts: &'a MlxArray,
    pub(in crate::qwen4_exp::sparse) block_count: i32,
    pub(in crate::qwen4_exp::sparse) kept_count: i32,
}

impl<'a> BnbParityCase<'a> {
    pub(in crate::qwen4_exp::sparse) const fn new(
        queries: &'a MlxArray,
        block_keys: &'a MlxArray,
        complete_counts: &'a MlxArray,
        block_count: i32,
        kept_count: i32,
    ) -> Self {
        Self {
            queries,
            block_keys,
            complete_counts,
            block_count,
            kept_count,
        }
    }

    pub(in crate::qwen4_exp::sparse) fn pyramid(
        &self,
        runtime: &MlxRuntime,
    ) -> (MlxArray, MlxArray) {
        build_superblock_pyramid_for_prefix(runtime, self.block_keys, self.block_count).unwrap()
    }

    pub(in crate::qwen4_exp::sparse) fn as_bnb_inputs<'p>(
        &self,
        (centroids, radii): (&'p MlxArray, &'p MlxArray),
    ) -> QsaBranchAndBoundInputs<'p>
    where
        'a: 'p,
    {
        QsaBranchAndBoundInputs::from_pyramid(
            (self.queries, self.block_keys, self.complete_counts),
            (centroids, radii),
            (
                self.block_count,
                self.kept_count,
                (128.0_f32).sqrt().recip(),
            ),
        )
    }

    pub(in crate::qwen4_exp::sparse) fn with_bnb_inputs<R>(
        &self,
        runtime: &MlxRuntime,
        check: impl FnOnce(&QsaBranchAndBoundInputs<'_>) -> R,
    ) -> R {
        let (centroids, radii) = self.pyramid(runtime);
        let bnb_inputs = self.as_bnb_inputs((&centroids, &radii));
        check(&bnb_inputs)
    }
}

pub(in crate::qwen4_exp::sparse) struct ZeroBnbFixture {
    queries: MlxArray,
    keys: MlxArray,
    centroids: MlxArray,
    radii: MlxArray,
    counts: MlxArray,
}

impl ZeroBnbFixture {
    pub(in crate::qwen4_exp::sparse) fn new(runtime: &MlxRuntime, query_count: i32) -> Self {
        let host_counts = vec![64_i32; query_count as usize];
        Self {
            queries: runtime
                .zeros(&[1, 4, query_count, 128], MlxDtype::BFloat16)
                .unwrap(),
            keys: runtime.zeros(&[1, 1, 64, 128], MlxDtype::BFloat16).unwrap(),
            centroids: runtime.zeros(&[1, 1, 2, 128], MlxDtype::Float32).unwrap(),
            radii: runtime.zeros(&[1, 1, 2, 1], MlxDtype::Float32).unwrap(),
            counts: runtime
                .array_from_i32(&host_counts, &[query_count])
                .unwrap(),
        }
    }

    pub(in crate::qwen4_exp::sparse) fn inputs(
        &self,
        kept_block_count: i32,
    ) -> QsaBranchAndBoundInputs<'_> {
        QsaBranchAndBoundInputs::from_pyramid(
            (&self.queries, &self.keys, &self.counts),
            (&self.centroids, &self.radii),
            (64, kept_block_count, 0.08838835),
        )
    }
}
