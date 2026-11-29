//! One `astro_decoder_state_cache` layer per visit. Messages and the block
//! bank are rebuilt inside the token, so they are not stored.

use engine_core::{
    AstroDecoderStateCacheLayerLayout, AstroDecoderStateCacheLayout,
    AstroDecoderStateCacheLayoutError, AstroDecoderStateCacheTensorDtype,
    AstroDecoderStateCacheTensorLayout,
};
use inkling2_recognition::InklingVisit;

use crate::text_configuration::InklingTextConfiguration;
use text_generation::decoder_state::tensor_roles::{
    ATTENTION_KEYS_TENSOR_ROLE, ATTENTION_VALUES_TENSOR_ROLE, VISIT_CONVOLUTION_TENSOR_ROLES,
};

/// The sizes of one visit's stored state.
pub struct VisitStateShape {
    pub sliding_window_tokens: usize,
    pub key_value_heads: usize,
    pub head_dimension: usize,
    pub hidden_size: usize,
    pub convolution_history_tokens: usize,
    pub full_attention_growth_tokens: usize,
}

/// Tokens a growing key or value slab gains at a time: the text shell's
/// step, so this family's slabs grow as every other text family's do.
const FULL_ATTENTION_GROWTH_TOKENS: usize = 256;

impl VisitStateShape {
    /// The sizes the pack's own configuration states.
    #[must_use]
    pub fn of(configuration: &InklingTextConfiguration) -> Self {
        Self {
            sliding_window_tokens: positive(configuration.sliding_window_tokens),
            key_value_heads: positive(configuration.key_value_head_count),
            head_dimension: positive(configuration.head_dimension),
            hidden_size: positive(configuration.hidden_size),
            // A kernel reads the current token and the ones before it.
            convolution_history_tokens: positive(configuration.convolution_kernel_tokens)
                .saturating_sub(1),
            full_attention_growth_tokens: FULL_ATTENTION_GROWTH_TOKENS,
        }
    }
}

/// The configuration only holds positive widths, so this never truncates.
fn positive(width: i32) -> usize {
    usize::try_from(width).unwrap_or(0)
}

pub fn visit_decoder_state_layout(
    visits: &[InklingVisit],
    shape: &VisitStateShape,
) -> Result<AstroDecoderStateCacheLayout, AstroDecoderStateCacheLayoutError> {
    let mut layers = Vec::with_capacity(visits.len());
    for visit in visits {
        layers.push(visit_layer(visit, shape));
    }
    AstroDecoderStateCacheLayout::new(layers)
}

fn visit_layer(visit: &InklingVisit, shape: &VisitStateShape) -> AstroDecoderStateCacheLayerLayout {
    let mut components = Vec::with_capacity(1 + VISIT_CONVOLUTION_TENSOR_ROLES.len());
    components.push(attention_layout(visit, shape));
    let key_width = shape.key_value_heads.saturating_mul(shape.head_dimension);
    push_ring(
        &mut components,
        VISIT_CONVOLUTION_TENSOR_ROLES[0],
        shape,
        key_width,
    );
    push_ring(
        &mut components,
        VISIT_CONVOLUTION_TENSOR_ROLES[1],
        shape,
        key_width,
    );
    push_ring(
        &mut components,
        VISIT_CONVOLUTION_TENSOR_ROLES[2],
        shape,
        shape.hidden_size,
    );
    push_ring(
        &mut components,
        VISIT_CONVOLUTION_TENSOR_ROLES[3],
        shape,
        shape.hidden_size,
    );
    AstroDecoderStateCacheLayerLayout::composite(components)
}

fn attention_layout(
    visit: &InklingVisit,
    shape: &VisitStateShape,
) -> AstroDecoderStateCacheLayerLayout {
    if visit.is_full_attention {
        let dimensions = vec![1, shape.key_value_heads, 0, shape.head_dimension];
        return AstroDecoderStateCacheLayerLayout::append_only_attention(
            AstroDecoderStateCacheTensorLayout::sequence(
                ATTENTION_KEYS_TENSOR_ROLE,
                AstroDecoderStateCacheTensorDtype::BFloat16,
                dimensions.clone(),
                2,
            ),
            AstroDecoderStateCacheTensorLayout::sequence(
                ATTENTION_VALUES_TENSOR_ROLE,
                AstroDecoderStateCacheTensorDtype::BFloat16,
                dimensions,
                2,
            ),
            shape.full_attention_growth_tokens,
        );
    }
    let dimensions = vec![
        1,
        shape.key_value_heads,
        shape.sliding_window_tokens,
        shape.head_dimension,
    ];
    AstroDecoderStateCacheLayerLayout::rotating_window_attention(
        AstroDecoderStateCacheTensorLayout::fixed(
            ATTENTION_KEYS_TENSOR_ROLE,
            AstroDecoderStateCacheTensorDtype::BFloat16,
            dimensions.clone(),
        ),
        AstroDecoderStateCacheTensorLayout::fixed(
            ATTENTION_VALUES_TENSOR_ROLE,
            AstroDecoderStateCacheTensorDtype::BFloat16,
            dimensions,
        ),
        shape.sliding_window_tokens,
    )
}

fn push_ring(
    components: &mut Vec<AstroDecoderStateCacheLayerLayout>,
    tensor_role: &str,
    shape: &VisitStateShape,
    width: usize,
) {
    components.push(AstroDecoderStateCacheLayerLayout::recurrent_tensor(
        AstroDecoderStateCacheTensorLayout::fixed(
            tensor_role,
            // The forward keeps these rows in the activation type, as the
            // reference does, so storing them converts nothing.
            AstroDecoderStateCacheTensorDtype::BFloat16,
            vec![1, shape.convolution_history_tokens, width],
        ),
    ));
}
