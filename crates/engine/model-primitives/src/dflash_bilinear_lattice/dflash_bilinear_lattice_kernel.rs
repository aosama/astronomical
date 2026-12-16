//! Launches the fused DFlash2 bilinear candidate-selector lattice kernels
//! (dense bf16/fp16/f32 and 8-bit group-64 affine quantized codebooks).

use mlx_bridge::{
    MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput, MlxMetalKernelTemplateArgument,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernel_declaration::declare_metal_kernel;
use crate::metal_kernels::{
    ASTRO_PRIMITIVE_DFLASH_BILINEAR_LATTICE_DENSE, ASTRO_PRIMITIVE_DFLASH_BILINEAR_LATTICE_Q8,
};

const SIMDGROUP_WIDTH: i32 = 32;
pub const BILINEAR_LATTICE_Q8_BITS: i32 = 8;
pub const BILINEAR_LATTICE_Q8_GROUP_SIZE: i32 = 64;
const MAXIMUM_SUPPORTED_RANK: i32 = 1024;
const MAXIMUM_SUPPORTED_CANDIDATES: i32 = 32;

/// Compiled handles for the dense and 8-bit quantized bilinear lattice kernels.
pub struct DFlashBilinearLatticeKernels {
    dense: MlxMetalKernel,
    q8: MlxMetalKernel,
}

impl DFlashBilinearLatticeKernels {
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            dense: declare_metal_kernel(&ASTRO_PRIMITIVE_DFLASH_BILINEAR_LATTICE_DENSE, &[])?,
            q8: declare_metal_kernel(&ASTRO_PRIMITIVE_DFLASH_BILINEAR_LATTICE_Q8, &[])?,
        })
    }
}

/// Inputs for dense `[vocabulary, rank]` predecessor and successor codebooks.
pub struct BilinearLatticeDenseInputs<'inputs> {
    pub projected: &'inputs MlxArray,
    pub predecessor_codebook: &'inputs MlxArray,
    pub successor_codebook: &'inputs MlxArray,
    pub candidate_ids: &'inputs MlxArray,
    pub anchor_token_id: &'inputs MlxArray,
}

/// One 8-bit group-64 affine quantized codebook `[vocabulary, rank]`.
pub struct BilinearLatticeQ8Codebook<'inputs> {
    pub packed_weight: &'inputs MlxArray,
    pub scales: &'inputs MlxArray,
    pub biases: &'inputs MlxArray,
}

/// Inputs for 8-bit group-64 affine quantized codebooks.
pub struct BilinearLatticeQ8Inputs<'inputs> {
    pub projected: &'inputs MlxArray,
    pub predecessor: BilinearLatticeQ8Codebook<'inputs>,
    pub successor: BilinearLatticeQ8Codebook<'inputs>,
    pub candidate_ids: &'inputs MlxArray,
    pub anchor_token_id: &'inputs MlxArray,
    pub rank: i32,
}

/// The bilinear lattice edge scores produced in one Metal launch.
pub struct BilinearLatticeOutputs {
    /// `[candidates]` float32: first-slot edges after the anchor.
    pub anchor_edges: MlxArray,
    /// `[slots - 1, candidates, candidates]` float32: inter-slot edges.
    pub slot_edges: MlxArray,
}

/// Computes `anchor_edges` and `slot_edges` from dense codebooks in one launch.
pub fn dflash_bilinear_lattice_dense(
    runtime: &MlxRuntime,
    kernels: &DFlashBilinearLatticeKernels,
    inputs: BilinearLatticeDenseInputs<'_>,
) -> Result<BilinearLatticeOutputs, MlxRuntimeError> {
    let mut shape = validated_lattice_shape(
        inputs.projected,
        inputs.candidate_ids,
        inputs.anchor_token_id,
    )?;
    let predecessor_shape = inputs.predecessor_codebook.shape();
    let successor_shape = inputs.successor_codebook.shape();
    if predecessor_shape.len() != 2
        || successor_shape != predecessor_shape
        || predecessor_shape[0] < 1
        || predecessor_shape[1] != shape.rank
        || !is_supported_float_dtype(inputs.predecessor_codebook.dtype())
        || !is_supported_float_dtype(inputs.successor_codebook.dtype())
    {
        return Err(invalid_lattice_shape(
            "dense codebooks must match [vocabulary >= 1, rank] with float dtypes",
        ));
    }
    shape.vocabulary_size = predecessor_shape[0];
    launch_lattice_kernel(
        runtime,
        &kernels.dense,
        &[
            inputs.projected,
            inputs.predecessor_codebook,
            inputs.successor_codebook,
            inputs.candidate_ids,
            inputs.anchor_token_id,
        ],
        shape,
    )
}

/// Computes `anchor_edges` and `slot_edges` from 8-bit group-64 affine codebooks
/// in one launch, dequantizing only the gathered rows in registers.
pub fn dflash_bilinear_lattice_q8(
    runtime: &MlxRuntime,
    kernels: &DFlashBilinearLatticeKernels,
    inputs: BilinearLatticeQ8Inputs<'_>,
) -> Result<BilinearLatticeOutputs, MlxRuntimeError> {
    let mut shape = validated_lattice_shape(
        inputs.projected,
        inputs.candidate_ids,
        inputs.anchor_token_id,
    )?;
    if shape.rank != inputs.rank || shape.rank % BILINEAR_LATTICE_Q8_GROUP_SIZE != 0 {
        return Err(invalid_lattice_shape(
            "q8 bilinear lattice rank must match projected width and be a multiple of 64",
        ));
    }
    let predecessor_vocabulary = validate_q8_codebook(&inputs.predecessor, shape.rank)?;
    let successor_vocabulary = validate_q8_codebook(&inputs.successor, shape.rank)?;
    if predecessor_vocabulary != successor_vocabulary {
        return Err(invalid_lattice_shape(
            "q8 predecessor and successor codebooks must share the same vocabulary size",
        ));
    }
    shape.vocabulary_size = predecessor_vocabulary;
    launch_lattice_kernel(
        runtime,
        &kernels.q8,
        &[
            inputs.projected,
            inputs.predecessor.packed_weight,
            inputs.predecessor.scales,
            inputs.predecessor.biases,
            inputs.successor.packed_weight,
            inputs.successor.scales,
            inputs.successor.biases,
            inputs.candidate_ids,
            inputs.anchor_token_id,
        ],
        shape,
    )
}

#[derive(Clone, Copy)]
struct LatticeShape {
    slot_count: i32,
    candidate_count: i32,
    rank: i32,
    vocabulary_size: i32,
}

fn is_supported_float_dtype(dtype: MlxDtype) -> bool {
    matches!(
        dtype,
        MlxDtype::BFloat16 | MlxDtype::Float16 | MlxDtype::Float32
    )
}

fn validated_lattice_shape(
    projected: &MlxArray,
    candidate_ids: &MlxArray,
    anchor_token_id: &MlxArray,
) -> Result<LatticeShape, MlxRuntimeError> {
    let projected_shape = projected.shape();
    let candidate_shape = candidate_ids.shape();
    if projected_shape.len() != 2 || candidate_shape.len() != 2 || anchor_token_id.shape() != [1] {
        return Err(invalid_lattice_shape(
            "bilinear lattice expects projected [slots, R], candidate_ids [slots, K], anchor [1]",
        ));
    }
    let (slot_count, rank) = (projected_shape[0], projected_shape[1]);
    let candidate_count = candidate_shape[1];
    if candidate_shape[0] != slot_count
        || slot_count < 1
        || !(1..=MAXIMUM_SUPPORTED_CANDIDATES).contains(&candidate_count)
        || !(1..=MAXIMUM_SUPPORTED_RANK).contains(&rank)
        || !is_supported_float_dtype(projected.dtype())
        || candidate_ids.dtype() != MlxDtype::UInt32
        || anchor_token_id.dtype() != MlxDtype::UInt32
    {
        return Err(invalid_lattice_shape(
            "bilinear lattice dimensions or dtypes are outside supported bounds",
        ));
    }
    Ok(LatticeShape {
        slot_count,
        candidate_count,
        rank,
        vocabulary_size: 0,
    })
}

fn validate_q8_codebook(
    codebook: &BilinearLatticeQ8Codebook<'_>,
    rank: i32,
) -> Result<i32, MlxRuntimeError> {
    let packed_shape = codebook.packed_weight.shape();
    let scale_shape = codebook.scales.shape();
    let bias_shape = codebook.biases.shape();
    if packed_shape.len() != 2
        || packed_shape[0] < 1
        || packed_shape[1] != rank / 4
        || scale_shape != [packed_shape[0], rank / BILINEAR_LATTICE_Q8_GROUP_SIZE]
        || bias_shape != scale_shape
        || codebook.packed_weight.dtype() != MlxDtype::UInt32
        || !is_supported_float_dtype(codebook.scales.dtype())
        || !is_supported_float_dtype(codebook.biases.dtype())
    {
        return Err(invalid_lattice_shape(
            "q8 codebook arrays must be uint32 [V >= 1, R/4] with float [V, R/64] scales and biases",
        ));
    }
    Ok(packed_shape[0])
}

fn launch_lattice_kernel(
    runtime: &MlxRuntime,
    kernel: &MlxMetalKernel,
    arrays: &[&MlxArray],
    shape: LatticeShape,
) -> Result<BilinearLatticeOutputs, MlxRuntimeError> {
    let slot_edge_rows = (shape.slot_count - 1).max(1);
    let mut outputs = runtime
        .apply_metal_kernel(
            kernel,
            arrays,
            &[
                MlxMetalKernelOutput::new(vec![shape.candidate_count], MlxDtype::Float32),
                MlxMetalKernelOutput::new(
                    vec![slot_edge_rows, shape.candidate_count, shape.candidate_count],
                    MlxDtype::Float32,
                ),
            ],
            [SIMDGROUP_WIDTH * shape.candidate_count, shape.slot_count, 1],
            [SIMDGROUP_WIDTH, 1, 1],
            &[
                integer_template("K", shape.candidate_count),
                integer_template("R", shape.rank),
                integer_template("V", shape.vocabulary_size),
            ],
        )?
        .into_iter();
    let (Some(anchor_edges), Some(raw_slot_edges)) = (outputs.next(), outputs.next()) else {
        return Err(invalid_lattice_shape(
            "bilinear lattice kernel returned the wrong output count",
        ));
    };
    let slot_edges = if shape.slot_count == 1 {
        runtime.zeros(
            &[0, shape.candidate_count, shape.candidate_count],
            MlxDtype::Float32,
        )?
    } else {
        raw_slot_edges
    };
    Ok(BilinearLatticeOutputs {
        anchor_edges,
        slot_edges,
    })
}

fn integer_template(name: &'static str, value: i32) -> MlxMetalKernelTemplateArgument {
    MlxMetalKernelTemplateArgument::Integer {
        name,
        integer_template_argument: value,
    }
}

fn invalid_lattice_shape(description: &str) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "dflash_bilinear_lattice",
        description: description.to_owned(),
    }
}
