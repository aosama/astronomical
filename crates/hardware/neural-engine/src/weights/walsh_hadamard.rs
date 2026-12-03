//! The fast Walsh-Hadamard transform a Prism ternary checkpoint's rotations
//! are made of, for the places that apply one on the CPU: the embedding
//! lookup and the fp32 references the layers are checked against.

/// The unnormalized Sylvester-ordered transform of a power-of-two block, in
/// place: entry `(r, c)` of its matrix is `(−1)^popcount(r & c)`. Dividing by
/// the square root of the block's length makes it orthonormal. A caller
/// checks the length first: one that is not a power of two panics.
pub fn walsh_hadamard_in_place(block_values: &mut [f32]) {
    let mut half_width = 1;
    while half_width < block_values.len() {
        for pair_start in (0..block_values.len()).step_by(2 * half_width) {
            for offset in pair_start..pair_start + half_width {
                let (left, right) = (block_values[offset], block_values[offset + half_width]);
                block_values[offset] = left + right;
                block_values[offset + half_width] = left - right;
            }
        }
        half_width *= 2;
    }
}

#[cfg(test)]
#[path = "walsh_hadamard_tests.rs"]
mod tests;
