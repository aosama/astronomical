//! Training add-on weights inside every layer of a decision model, with
//! gradients from MLX itself, and the parts every family's whole-model
//! training shares: the loss transform, the micro-batch objective, and the
//! parameter layout. Qwen 3.5 layer recomputation lives in
//! `qwen-decision-backbone`.

pub mod loss_gradient;
pub mod micro_batch_objective;
pub mod mlx_buffer_cache_reclaim;
pub mod whole_model_layout;
