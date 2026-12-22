//! MLX layers both speech families build on. Padding and trimming policies stay
//! with each family (Kokoro pads symmetrically and Phonon pads causally), while
//! weight-layout conversion and unbatched 1D convolution execution live here.

pub mod activations;
pub mod conv1d_ops;
pub mod convolution_weight_layout;
pub mod layer_norm;
pub mod linear;
pub mod scalar_arithmetic;
