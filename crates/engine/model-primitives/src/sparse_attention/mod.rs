//! First-class Metal primitives for lookahead-trained and shared-KV sparse
//! attention architectures (`Design 3`, issue #3076).

mod shared_kv_sparse_sdpa;
mod softmax_pool_index_keys;
pub(crate) mod validation;

#[cfg(test)]
mod shared_kv_sdpa_tests;
#[cfg(test)]
mod softmax_pool_tests;
#[cfg(test)]
mod test_helpers;

pub use shared_kv_sparse_sdpa::{
    SHARED_KV_SKIP_PHYSICAL_SLOT, SharedKvSparseSdpaInputs, SharedKvSparseSdpaKernels,
    shared_kv_sparse_sdpa_paged,
};
pub use softmax_pool_index_keys::{
    MAX_SOFTMAX_POOL_COMPRESS_RATIO, softmax_pool_index_keys, softmax_pool_index_keys_kernel,
};
