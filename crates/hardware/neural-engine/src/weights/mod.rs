//! Weight values and how they are stored: half-precision conversion, row-major
//! blocks, and the compressed forms a model document can keep.

pub mod affine_quantized;
pub mod factored_lookup_tables;
pub mod half_precision;
pub mod row_major_block;
pub mod shared_lookup_tables;
pub mod walsh_hadamard;
