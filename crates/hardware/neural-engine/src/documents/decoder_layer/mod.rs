//! One whole decoder layer of a Prism ternary checkpoint (Bonsai) as one ML
//! Program for the Neural Engine (issue #2900): the normalizations, the Prism
//! rotations, the lookup-table projections, the mixer (Gated DeltaNet or full attention) and the MLP, with the
//! residual stream in and out.

pub mod accurate_activations;
pub mod attention_context_slots;
pub mod attention_layer;
pub mod attention_mixer;
pub mod banked_attention;
pub mod causal_attention;
pub mod decoder_mlp;
pub mod deltanet_commit;
pub mod deltanet_layer;
pub mod deltanet_mixer;
pub mod feature_names;
pub mod hadamard_rotation;
pub mod layer_error;
pub mod layer_interface;
pub mod layer_shape;
pub mod residual_scale;
pub mod root_mean_square_norm;
pub mod rotary_position;
pub mod stacked_decoder;
pub mod stateful_decoder;
pub mod stateful_decoder_interface;
pub mod ternary_projection;
#[cfg(test)]
pub(crate) mod test_layer_weights;
