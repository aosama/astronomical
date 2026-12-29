//! The shell's `astro_ssd_prompt_cache` bridge with a family state that
//! saves tensors of its own, and with one that saves nothing.

use std::any::Any;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use engine_core::astro_decoder_state_cache::{
    AstroDecoderStateCacheLayerLayout, AstroDecoderStateCacheTensorDtype,
    AstroDecoderStateCacheTensorLayout,
};
use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime, MlxRuntimeError};
use serial_test::file_serial;

use super::RequestDecoderStateStack;
use crate::astro_decoder_state_cache::AstroDecoderStateCacheLayout;
use crate::decoder_state::family_decoder_state::FamilyDecoderState;

const SEQUENCE_TENSOR: &str = "family.sequence";
const BOUNDARY_TENSOR: &str = "family.boundary";

/// A family state that saves one tensor of each kind and writes down the
/// restore steps it is asked to take.
struct RecordingFamilyState {
    restore_steps: Rc<RefCell<Vec<String>>>,
}

impl FamilyDecoderState for RecordingFamilyState {
    fn payload_byte_count(&self) -> u64 {
        0
    }

    fn append_evaluation_arrays<'state>(&'state self, _arrays: &mut Vec<&'state MlxArray>) {}

    fn snapshot(&self) -> Result<Box<dyn FamilyDecoderState>, MlxRuntimeError> {
        Ok(Box::new(Self {
            restore_steps: Rc::clone(&self.restore_steps),
        }))
    }

    fn astro_ssd_prompt_cache_sequence_tensors(
        &self,
        runtime: &MlxRuntime,
        block_start_tokens: usize,
        block_end_tokens: usize,
    ) -> Result<HashMap<String, MlxArray>, MlxRuntimeError> {
        let block_range = [block_start_tokens as f32, block_end_tokens as f32];
        Ok(HashMap::from([(
            SEQUENCE_TENSOR.to_owned(),
            runtime.array_from_f32(&block_range, &[2])?,
        )]))
    }

    fn astro_ssd_prompt_cache_boundary_tensors(
        &self,
        runtime: &MlxRuntime,
    ) -> Result<HashMap<String, MlxArray>, MlxRuntimeError> {
        Ok(HashMap::from([(
            BOUNDARY_TENSOR.to_owned(),
            runtime.array_from_f32(&[7.0], &[1])?,
        )]))
    }

    fn restore_astro_ssd_prompt_cache_sequence(
        &mut self,
        _runtime: &MlxRuntime,
        sequence_blocks: &[HashMap<String, MlxArray>],
        restored_token_count: usize,
    ) -> Result<(), MlxRuntimeError> {
        self.restore_steps.borrow_mut().push(format!(
            "sequence of {} blocks to {restored_token_count} tokens",
            sequence_blocks.len()
        ));
        Ok(())
    }

    fn absorb_astro_ssd_prompt_cache_boundary(
        &mut self,
        _runtime: &MlxRuntime,
        boundary_tensors: &HashMap<String, MlxArray>,
    ) -> Result<(), MlxRuntimeError> {
        self.restore_steps
            .borrow_mut()
            .push(format!("boundary of {} tensors", boundary_tensors.len()));
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(256 * 1024 * 1024, 256 * 1024 * 1024).expect("valid limits"),
    )
    .expect("the MLX runtime starts")
}

/// A stack with no layers of the shell's own, as a family that keeps all of
/// its request state itself has.
fn stack_without_shell_layers() -> RequestDecoderStateStack {
    let layout = AstroDecoderStateCacheLayout::new(Vec::new()).expect("an empty layout is valid");
    RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout(&layout)
        .expect("the stack builds")
}

fn attention_and_family_block(
    runtime: &MlxRuntime,
    sequence_marker: f32,
) -> HashMap<String, MlxArray> {
    HashMap::from([
        (
            "layer_0_attention.keys".to_owned(),
            runtime
                .zeros(&[1, 1, 8, 4], MlxDtype::Float32)
                .expect("keys"),
        ),
        (
            "layer_0_attention.values".to_owned(),
            runtime
                .zeros(&[1, 1, 8, 4], MlxDtype::Float32)
                .expect("values"),
        ),
        (
            SEQUENCE_TENSOR.to_owned(),
            runtime
                .array_from_f32(&[sequence_marker], &[1])
                .expect("family sequence"),
        ),
    ])
}

#[test]
#[file_serial]
fn should_extract_and_restore_family_tensors_in_order_or_reject_empty_block_restores() {
    let runtime = test_runtime();

    let bare_stack = stack_without_shell_layers();
    assert!(
        bare_stack
            .extract_astro_ssd_prompt_cache_kv_block_tensors(&runtime, 0, 8, 8)
            .expect("empty kv extract")
            .is_empty()
    );
    assert!(
        bare_stack
            .extract_astro_ssd_prompt_cache_recurrent_snapshot_tensors(&runtime)
            .expect("empty boundary extract")
            .is_empty()
    );

    let restore_steps = Rc::new(RefCell::new(Vec::new()));
    let mut stack = stack_without_shell_layers();
    stack.install_family_state(Box::new(RecordingFamilyState {
        restore_steps: Rc::clone(&restore_steps),
    }));

    let block_tensors = stack
        .extract_astro_ssd_prompt_cache_kv_block_tensors(&runtime, 8, 16, 8)
        .expect("the block extracts");
    assert_eq!(
        block_tensors[SEQUENCE_TENSOR]
            .to_vec_f32()
            .expect("readable"),
        vec![8.0, 16.0]
    );
    let extracted_boundary = stack
        .extract_astro_ssd_prompt_cache_recurrent_snapshot_tensors(&runtime)
        .expect("the boundary extracts");
    assert!(extracted_boundary.contains_key(BOUNDARY_TENSOR));

    assert!(
        stack
            .restore_full_attention_kv_concat(&runtime, &mut [], 16)
            .is_err()
    );
    assert!(restore_steps.borrow().is_empty());

    let mut two_blocks = vec![HashMap::new(), HashMap::new()];
    stack
        .restore_full_attention_kv_concat(&runtime, &mut two_blocks, 16)
        .expect("the blocks restore");
    let mut boundary_snapshot = HashMap::from([(
        BOUNDARY_TENSOR.to_owned(),
        runtime.array_from_f32(&[7.0], &[1]).expect("boundary"),
    )]);
    stack
        .absorb_astro_ssd_prompt_cache_recurrent_snapshot(&runtime, &mut boundary_snapshot)
        .expect("the boundary restores");
    assert_eq!(
        *restore_steps.borrow(),
        vec![
            "sequence of 2 blocks to 16 tokens".to_owned(),
            "boundary of 1 tensors".to_owned()
        ]
    );
}

#[test]
#[file_serial]
fn should_consume_attention_slices_per_layer_preserving_family_tensors_and_format_restore_errors() {
    let runtime = test_runtime();
    let restore_steps = Rc::new(RefCell::new(Vec::new()));
    let layout = AstroDecoderStateCacheLayout::new(vec![
        AstroDecoderStateCacheLayerLayout::AppendOnlyAttention {
            keys: AstroDecoderStateCacheTensorLayout::sequence(
                "attention.keys",
                AstroDecoderStateCacheTensorDtype::Float32,
                vec![1, 1, 0, 4],
                2,
            ),
            values: AstroDecoderStateCacheTensorLayout::sequence(
                "attention.values",
                AstroDecoderStateCacheTensorDtype::Float32,
                vec![1, 1, 0, 4],
                2,
            ),
            capacity_growth_tokens: 16,
        },
    ])
    .expect("valid single-layer attention layout");
    let mut stack = RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout(&layout)
        .expect("empty stack");
    stack.install_family_state(Box::new(RecordingFamilyState {
        restore_steps: Rc::clone(&restore_steps),
    }));
    let mut blocks = vec![
        attention_and_family_block(&runtime, 1.0),
        attention_and_family_block(&runtime, 2.0),
    ];

    stack
        .restore_full_attention_kv_concat(&runtime, &mut blocks, 16)
        .expect("per-layer restore succeeds");

    // Full-attention slices are removed as each layer materializes so peak
    // restore memory releases layer-by-layer; family tensors remain intact.
    for block in &blocks {
        assert!(!block.contains_key("layer_0_attention.keys"));
        assert!(!block.contains_key("layer_0_attention.values"));
        assert!(block.contains_key(SEQUENCE_TENSOR));
    }
    assert_eq!(
        *restore_steps.borrow(),
        vec!["sequence of 2 blocks to 16 tokens".to_owned()]
    );

    let bridge_error =
        crate::AstroSsdPromptCacheStateBridgeError::EvaluateRestoredAstroSsdPromptCacheState(
            MlxRuntimeError::ActiveMemoryLimitExceeded {
                active_memory_bytes: 28_000_000_000,
                attempted_allocation_bytes: 5_000_000_000,
                allowed_active_memory_bytes: 32_212_254_720,
            },
        );
    let rendered_error = bridge_error.to_string();
    assert!(rendered_error.contains(
        "failed to materialize restored qwen3.5-moe persistent astro SSD prompt cache state"
    ));
    assert!(rendered_error.contains("MLX active memory ceiling rejected allocation"));
}
