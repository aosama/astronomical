//! Opt-in and hardware-probed accelerator handles held beside a loaded Qwen3.5 /
//! Qwen4 model base (`Qwen3_5OptionalAccelerators`).

use mlx_bridge::MlxMetalKernel;

/// Faster paths a model turns on only after proving them on this machine.
/// The resident loader turns on the fused expert combination when its
/// capability probe passes; every other path starts off and runs MLX's own
/// kernels until something enables it.
#[derive(Debug, Default)]
pub struct Qwen3_5OptionalAccelerators {
    /// The multi-token-prediction head the checkpoint ships, Flash-Next's or
    /// a dense pack's; its arrays stay lazy until a request first drafts.
    pub mtp_head: Option<crate::model_math::mtp_head_kind::MtpHead>,
    /// The output head's rows a hosted head's drafts score, when the
    /// model's vocabulary holds the ranked code tokens.
    pub draft_vocabulary: Option<Box<crate::model_math::draft_vocabulary::DraftVocabulary>>,
    /// Three-bit coarse-to-exact draft output head used when `draft_vocabulary`
    /// is not hosted or disabled and the output head is 6-bit, 8-bit, or dense.
    pub coarse_draft_lm_head:
        Option<Box<crate::model_math::coarse_draft_lm_head::CoarseDraftLmHead>>,
    /// Tokenizer-backed shadow codec and contiguous ASCII digit base shared by
    /// request-scoped indexed suffix proposers (JSON/diff shadow automata &
    /// numeric progression drafting).
    pub suffix_shadow_resources: Option<crate::text::shadow_codec::SuffixShadowResources>,
    /// Opaque Flash-Next / Qwen 4 GPU kernel bundle (lane mixing, hyper-connection
    /// decode, sparse attention, quantized sparse attention); populated by
    /// `qwen4-flash-next` when serving a Flash-Next / Qwen 4 checkpoint.
    pub flash_next_accelerators:
        Option<Box<dyn crate::model_math::flash_next_attachments::FlashNextDebugSlot>>,
    /// Fused 1..16-row MoE decode and verification kernels (router GEMV,
    /// softmax+top-k, gate/up/SwiGLU, down+combine) with 1-expert offset-0
    /// views, enabled once `enable_fused_moe_decode` proves them on this GPU.
    pub fused_moe_decode_kernels:
        Option<crate::model_math::fused_moe_decode::FusedMoeDecodeKernels>,
    /// Extra zero-padding bytes added to align fused sibling projections to
    /// 64 output rows, so the memory governor counts them as core weights.
    pub fused_projection_padding_bytes: u64,
    /// Set during loading when experimental Neural Engine prefill is enabled so
    /// linear-attention output gates stay unfused for ANE prefill programs that
    /// attach after initial model loading finishes.
    pub reserve_linear_output_gate_for_neural_engine: bool,
    /// Opt-in engine for linear-attention output gates during prefill; `None`
    /// keeps them on the GPU.
    /// Whole dense MLP programs on the Neural Engine, one a decoder layer,
    /// attached once the opt-in prompt reading has built them (issue #161).
    pub neural_engine_mlp_prefill:
        Option<crate::neural_engine::neural_engine_mlp_prefill::NeuralEngineMlpPrefill>,
    pub output_gate_engine:
        Option<Box<dyn crate::model::output_gate_engine::LinearAttentionOutputGateEngine>>,
    /// Opt-in Apple Neural Engine Thermal Offload engine for `Mixer OUT`
    /// (`linear_attn.out_proj` + `self_attn.o_proj`) during prefill (#3661);
    /// `None` keeps all `Mixer OUT` projections on the GPU.
    pub mixer_out_engine:
        Option<Box<dyn crate::model::attention::mixer_out_engine::MixerOutEngine>>,
    /// Opt-in Apple Neural Engine concurrent-overlap engine for Qwen4's gated
    /// `Shared Expert` MLP (`40` layers, FP16) running behind GPU routed MoE
    /// during prefill (#3662).
    pub shared_expert_overlap_engine:
        Option<Box<dyn crate::model::attention::shared_expert_engine::SharedExpertOverlapEngine>>,
    /// Opt-in Apple Neural Engine engine for Qwen4 `Attention-IN` Thermal
    /// Offload (`40` layers) or concurrent `in_proj_z` overlap (`30` GDN
    /// layers) during prefill (#3662).
    pub attention_in_engine:
        Option<Box<dyn crate::model::attention::attention_in_engine::AttentionInEngine>>,
    /// Validated pre-baked Apple Neural Engine text-prefill sidecar discovered
    /// in the model folder (`astronomical-ane-prefill.json`, issue #3661).
    pub ane_prefill_sidecar: Option<crate::artifacts::ValidatedQwenAnePrefillSidecar>,
    /// Count of background ANE vision encodes currently in flight (#3689).
    /// Non-zero pauses text-prefill ANE slices so vision and text never
    /// contend on Apple `aned`.
    pub vision_in_flight_count: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// The DFlash drafter the engine hosts beside this model,
    /// when one that pairs with it is installed.
    pub draft_runtime:
        Option<Box<crate::draft_tree_decode::engine_draft_runtime::Qwen3_5SpeculativeDraftRuntime>>,
    /// What the engine's search for a drafter found, for status:
    /// drafting when `draft_runtime` holds one, otherwise why not. `None`
    /// until the engine has looked.
    pub draft_model_status: Option<ipc_protocol::DraftModelStatus>,
    /// Per-reply skip reason corresponding to `draft_model_status` when a
    /// paired drafter could not be used on this model (`KernelsUnavailable`
    /// or `DrafterUnavailable`); `None` when a drafter loaded or none pairs.
    pub draft_load_skip_reason: Option<ipc_protocol::DraftingSkipReason>,
    /// The register-ordered 4-bit matmul's kernels; set once
    /// `declare_register_ordered_kernels` has declared them for a drafter,
    /// and every dense projection converted since multiplies through them.
    pub register_ordered_matmul_kernels: Option<crate::row_batched_matmul::RowBatchedMatmulKernels>,
    /// The one-launch signed Hadamard rotation kernels (standalone and fused
    /// with register-ordered group sums), for a folded pack's rotated modules,
    /// once its probe on this GPU reproduced the composed rotation bit for
    /// bit; `None` keeps the composed three-launch route.
    pub signed_hadamard_rotation_kernel:
        Option<crate::model_math::signed_rotation_kernel::SignedRotationKernels>,
    /// The gated-delta recurrence over a draft tree's rows; set by
    /// `enable_draft_tree_verification`.
    pub gated_delta_tree_kernel: Option<mlx_bridge::MlxMetalKernel>,
    /// Prologue-fused lazy rank-`a` commit + DFS tree walk (`#3573`); set with
    /// the tree kernel.
    pub gated_delta_tree_fused_commit_kernel: Option<mlx_bridge::MlxMetalKernel>,
    /// Zero-shuffle rank-`a` delta fold kernel (`#3573`) for non-tree flush.
    pub gated_delta_fold_deltas_kernel: Option<mlx_bridge::MlxMetalKernel>,
    /// Selected Gated DeltaNet draft-tree state-commit policy (`#3591`).
    pub gated_delta_tree_commit_mode:
        crate::model_math::gated_delta_tree_commit_policy::GatedDeltaTreeCommitMode,
    /// Full attention for a draft tree's rows on the M5 matrix units, each
    /// row exact to its one-row step; set with the tree kernel when the
    /// target's attention shape fits it.
    pub row_exact_tree_attention_kernels:
        Option<crate::model_math::row_exact_tree_attention::RowExactTreeAttentionKernels>,
    /// Runs MLX's tree attention on float32 copies of its bf16 inputs, the
    /// exact reference, for measurements of how attention precision moves
    /// the drafted tokens a round keeps. Serving leaves it off.
    pub tree_attention_in_float32_for_measurement: bool,
    /// Builds a whole verify pass before the GPU starts on it, so a
    /// profiler handed the pass sees every kernel in it. Serving starts the
    /// GPU on each few layers while the next are built, and leaves it off.
    pub tree_pass_built_whole_for_measurement: bool,
    /// When set, every tree attention through the row-exact kernel also runs
    /// MLX's bf16 and float32 attention on the same inputs and records how
    /// many output elements each path's bf16 result differs from float32's.
    /// For measurements only: it evaluates every layer on the spot.
    pub tree_attention_error_record: Option<
        std::cell::RefCell<Vec<crate::model::tree_attention_measurement::TreeAttentionErrorCount>>,
    >,
    /// One Metal pass for the sorted routed-expert sum plus the gated shared
    /// expert on prompt chunks, bit for bit equal to the two-step path it
    /// replaces. The model keeps it when the GPU's capability probe passed
    /// and the sorted reduction is kept.
    pub sorted_expert_shared_combination_kernel: Option<MlxMetalKernel>,
    /// Astronomical's sorted-expert 4-bit matmul, which multiplies a prompt
    /// chunk's routed gate and up projections straight from the token rows,
    /// with MLX's bits and without the sorted copy of the rows. The model
    /// keeps it when the GPU's capability probe reproduced MLX's bits.
    pub sorted_expert_matmul_kernels:
        Option<crate::sorted_expert_matmul::SortedExpertMatmulKernels>,
    /// The tiled sorted-expert kernels: a prompt chunk's routed gate, up and
    /// their SwiGLU in one kernel from the token rows, then a tiled down, with
    /// MLX's bits. Kept when the GPU's capability probe reproduced them; they
    /// take precedence over the sorted-expert matmul above.
    pub sorted_expert_tiled_kernels: Option<crate::sorted_expert_matmul::TiledExpertKernels>,
    /// When set, prompt chunks take MLX's gate and up route although the
    /// kernels above are kept, so one loaded model can time both routes in
    /// interleaved rounds. For measurements only; serving leaves it unset.
    pub sorted_expert_matmul_paused_for_measurement: std::cell::Cell<bool>,
    /// Chunkwise parallel M5 NAX Gated DeltaNet prefill kernels (`T >= 64`),
    /// proven against the sequential kernel on this GPU at model load.
    pub gated_delta_chunkwise_nax_kernels:
        Option<crate::model_math::gated_delta_chunkwise_nax::GatedDeltaChunkwiseNaxKernels>,
    /// Pre-declared quantized `astro_decoder_state_cache` codec, FWHT-D, and
    /// width-invariant attention kernels (`INT8`, `K8V5`, `KV4`, issue #3176).
    pub quantized_kv_attention_kernels:
        Option<crate::model_math::quantized_kv_attention::QuantizedKvAttentionKernels>,
}
