//! Fused bilinear candidate-selector lattice primitive for DFlash2 drafters
//! (issue #3172).

pub mod dflash_bilinear_lattice_kernel;
#[cfg(test)]
mod dflash_bilinear_lattice_tests;

pub use dflash_bilinear_lattice_kernel::{
    BILINEAR_LATTICE_Q8_BITS, BILINEAR_LATTICE_Q8_GROUP_SIZE, BilinearLatticeDenseInputs,
    BilinearLatticeOutputs, BilinearLatticeQ8Codebook, BilinearLatticeQ8Inputs,
    DFlashBilinearLatticeKernels, dflash_bilinear_lattice_dense, dflash_bilinear_lattice_q8,
};
