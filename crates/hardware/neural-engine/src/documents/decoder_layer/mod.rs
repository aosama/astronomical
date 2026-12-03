//! One whole decoder layer of a Prism ternary checkpoint (Bonsai) as one ML
//! Program for the Neural Engine (issue #2900): the normalizations, the Prism
//! rotations, the lookup-table projections, the mixer and the MLP, with the
//! residual stream in and out.

pub mod accurate_activations;
pub mod decoder_mlp;
pub mod deltanet_layer;
pub mod deltanet_mixer;
pub mod hadamard_rotation;
pub mod layer_error;
pub mod layer_shape;
pub mod root_mean_square_norm;
pub mod ternary_projection;
#[cfg(test)]
mod test_layer_weights;
