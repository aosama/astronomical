//! Flash-Next / Qwen 4 Metal kernel bundles and SSD-backed n-gram table stored
//! in the opaque extension slots of [`Qwen3_5ModelBase`] (issue #3430).

use std::any::Any;
use std::sync::Arc;

use crate::qwen3_5_core::model::Qwen3_5ModelBase;
use crate::qwen3_5_core::model_math::flash_next_attachments::{
    FlashNextDebugSlot, FlashNextSyncSlot, GroupedRmsNormSpec,
};

use super::super::hc_decode_kernels::HcDecodeKernels;
use super::super::lane_mixing_kernels::LaneMixingKernels;
use super::super::ngram_table::NgramTable;
use super::super::sparse_attention_kernels::SparseAttentionKernels;
use super::super::sparse_attention_quantized_kernels::QuantizedSparseAttentionKernels;

/// Optional Flash-Next / Qwen 4 GPU kernel bundles attached to
/// `Qwen3_5ModelBase::optional_accelerators.flash_next_accelerators`.
#[derive(Debug, Default)]
pub struct FlashNextModelAccelerators {
    pub lane_mixing_kernels: Option<LaneMixingKernels>,
    pub hc_decode_kernels: Option<HcDecodeKernels>,
    pub sparse_attention_kernels: Option<SparseAttentionKernels>,
    pub quantized_sparse_attention_kernels: Option<QuantizedSparseAttentionKernels>,
}

impl FlashNextDebugSlot for FlashNextModelAccelerators {
    fn grouped_rms_norm_or_composed(
        &self,
        model: &Qwen3_5ModelBase,
        norm_input: &mlx_bridge::MlxArray,
        norm_scale: &mlx_bridge::MlxArray,
        spec: GroupedRmsNormSpec,
    ) -> Result<mlx_bridge::MlxArray, text_generation::execution_error::TextExecutionError> {
        crate::qwen4_exp::state::model_base_ext::Qwen4ModelRef(model).grouped_rms_norm_or_composed(
            norm_input,
            norm_scale,
            spec.group_width,
            spec.epsilon,
        )
    }

    fn precise_sigmoid_gate_or_composed(
        &self,
        model: &Qwen3_5ModelBase,
        normalized_output: &mlx_bridge::MlxArray,
        output_gate: &mlx_bridge::MlxArray,
    ) -> Result<mlx_bridge::MlxArray, text_generation::execution_error::TextExecutionError> {
        crate::qwen4_exp::state::model_base_ext::Qwen4ModelRef(model)
            .precise_sigmoid_gate_or_composed(normalized_output, output_gate)
    }

    fn record_forward_tokens(
        &self,
        model: &Qwen3_5ModelBase,
        request_decoder_state: &mut text_generation::RequestDecoderStateStack,
        token_ids: Vec<u32>,
    ) -> Result<(), text_generation::execution_error::TextExecutionError> {
        crate::qwen4_exp::state::model_base_ext::Qwen4ModelRef(model)
            .record_qwen4_exp_forward_tokens(request_decoder_state, token_ids)
    }

    fn decoder_layer_input(
        &self,
        model: &Qwen3_5ModelBase,
        embeddings: mlx_bridge::MlxArray,
    ) -> Result<mlx_bridge::MlxArray, text_generation::execution_error::TextExecutionError> {
        crate::qwen4_exp::state::model_base_ext::Qwen4ModelRef(model)
            .decoder_layer_input(embeddings)
    }

    fn embed_forward_tokens_with_host_ids(
        &self,
        model: &Qwen3_5ModelBase,
        token_indices: &mlx_bridge::MlxArray,
        host_token_ids: Option<&[u32]>,
        request_decoder_state: &mut text_generation::RequestDecoderStateStack,
    ) -> Result<mlx_bridge::MlxArray, text_generation::execution_error::TextExecutionError> {
        crate::qwen4_exp::state::model_base_ext::Qwen4ModelRef(model)
            .embed_forward_tokens_with_host_ids(
                token_indices,
                host_token_ids,
                request_decoder_state,
            )
    }
}

/// Typed accessors for Flash-Next accelerators and the SSD-backed n-gram table
/// hosted on [`Qwen3_5ModelBase`].
pub trait FlashNextModelAcceleratorsExt {
    fn flash_next_accelerators(&self) -> Option<&FlashNextModelAccelerators>;
    fn flash_next_accelerators_mut(&mut self) -> Option<&mut FlashNextModelAccelerators>;
    fn ensure_flash_next_accelerators_mut(&mut self) -> &mut FlashNextModelAccelerators;
    fn lane_mixing_kernels(&self) -> Option<&LaneMixingKernels>;
    fn hc_decode_kernels(&self) -> Option<&HcDecodeKernels>;
    fn sparse_attention_kernels(&self) -> Option<&SparseAttentionKernels>;
    fn quantized_sparse_kernels(&self) -> Option<&QuantizedSparseAttentionKernels>;
    fn ngram_table(&self) -> Option<&Arc<NgramTable>>;
    fn set_ngram_table(&mut self, table: Option<Arc<NgramTable>>);
}

impl FlashNextModelAcceleratorsExt for Qwen3_5ModelBase {
    fn flash_next_accelerators(&self) -> Option<&FlashNextModelAccelerators> {
        self.optional_accelerators
            .flash_next_accelerators
            .as_deref()
            .and_then(|slot| (slot as &dyn Any).downcast_ref::<FlashNextModelAccelerators>())
    }

    fn flash_next_accelerators_mut(&mut self) -> Option<&mut FlashNextModelAccelerators> {
        self.optional_accelerators
            .flash_next_accelerators
            .as_deref_mut()
            .and_then(|slot| (slot as &mut dyn Any).downcast_mut::<FlashNextModelAccelerators>())
    }

    fn ensure_flash_next_accelerators_mut(&mut self) -> &mut FlashNextModelAccelerators {
        let slot = self
            .optional_accelerators
            .flash_next_accelerators
            .get_or_insert_with(|| Box::new(FlashNextModelAccelerators::default()));
        (slot.as_mut() as &mut dyn Any)
            .downcast_mut::<FlashNextModelAccelerators>()
            .expect("flash_next_accelerators slot must hold FlashNextModelAccelerators")
    }

    fn lane_mixing_kernels(&self) -> Option<&LaneMixingKernels> {
        self.flash_next_accelerators()
            .and_then(|accelerators| accelerators.lane_mixing_kernels.as_ref())
    }

    fn hc_decode_kernels(&self) -> Option<&HcDecodeKernels> {
        self.flash_next_accelerators()
            .and_then(|accelerators| accelerators.hc_decode_kernels.as_ref())
    }

    fn sparse_attention_kernels(&self) -> Option<&SparseAttentionKernels> {
        self.flash_next_accelerators()
            .and_then(|accelerators| accelerators.sparse_attention_kernels.as_ref())
    }

    fn quantized_sparse_kernels(&self) -> Option<&QuantizedSparseAttentionKernels> {
        self.flash_next_accelerators()
            .and_then(|accelerators| accelerators.quantized_sparse_attention_kernels.as_ref())
    }

    fn ngram_table(&self) -> Option<&Arc<NgramTable>> {
        self.flash_next_ngram_table
            .as_deref()
            .and_then(|slot| (slot as &dyn Any).downcast_ref::<NgramTableSlot>())
            .map(|slot| &slot.0)
    }

    fn set_ngram_table(&mut self, table: Option<Arc<NgramTable>>) {
        self.flash_next_ngram_table = table.map(|arc_table| {
            let slot: Arc<dyn FlashNextSyncSlot> = Arc::new(NgramTableSlot(arc_table));
            slot
        });
    }
}

/// Installs Flash-Next accelerators, optional quantized sparse attention
/// kernels, and the SSD-backed n-gram table onto an assembled [`Qwen3_5ModelBase`].
pub fn install_flash_next_model_resources(
    base: &mut Qwen3_5ModelBase,
    ngram_table: Option<NgramTable>,
    quantized_sparse_attention_kernels: Option<QuantizedSparseAttentionKernels>,
) {
    if base.config.qwen4_exp_architecture().is_some() {
        let accelerators = base.ensure_flash_next_accelerators_mut();
        if let Some(sparse_kernels) = quantized_sparse_attention_kernels {
            accelerators.quantized_sparse_attention_kernels = Some(sparse_kernels);
        }
    }
    if let Some(table) = ngram_table {
        base.set_ngram_table(Some(Arc::new(table)));
    }
}

/// Wrapper storing `Arc<NgramTable>` inside `Arc<dyn FlashNextSyncSlot>` so
/// callers can borrow `&Arc<NgramTable>` directly without re-cloning.
#[derive(Debug)]
struct NgramTableSlot(Arc<NgramTable>);

impl FlashNextSyncSlot for NgramTableSlot {}
