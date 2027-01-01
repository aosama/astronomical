//! Safe borrowed views (`Qwen4ModelRef`, `Qwen4ModelMut`) and the public
//! [`Qwen4ExpModelBaseExt`] extension trait that attaches Flash-Next / Qwen 4
//! execution methods onto [`Qwen3_5ModelBase`] across crate boundaries without
//! violating Rust's orphan rules or duplicating method signatures (issue #3430).

use std::ops::{Deref, DerefMut};

use crate::qwen3_5_core::model::Qwen3_5ModelBase;

/// Zero-cost borrowed view over [`Qwen3_5ModelBase`] exposing Flash-Next /
/// Qwen 4 execution methods (hyper-connections, PLE n-gram, sparse attention,
/// and sparse KV offload).
#[derive(Clone, Copy)]
pub struct Qwen4ModelRef<'model>(pub(crate) &'model Qwen3_5ModelBase);

impl Deref for Qwen4ModelRef<'_> {
    type Target = Qwen3_5ModelBase;

    fn deref(&self) -> &Self::Target {
        self.0
    }
}

/// Zero-cost mutable view over [`Qwen3_5ModelBase`] for Flash-Next kernel
/// enablement and proof methods.
pub struct Qwen4ModelMut<'model>(pub(crate) &'model mut Qwen3_5ModelBase);

impl Deref for Qwen4ModelMut<'_> {
    type Target = Qwen3_5ModelBase;

    fn deref(&self) -> &Self::Target {
        self.0
    }
}

impl DerefMut for Qwen4ModelMut<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0
    }
}

/// Attaches the Flash-Next / Qwen 4 view methods to [`Qwen3_5ModelBase`].
pub trait Qwen4ExpModelBaseExt {
    fn flash_next(&self) -> Qwen4ModelRef<'_>;
    fn flash_next_mut(&mut self) -> Qwen4ModelMut<'_>;
}

impl Qwen4ExpModelBaseExt for Qwen3_5ModelBase {
    fn flash_next(&self) -> Qwen4ModelRef<'_> {
        Qwen4ModelRef(self)
    }

    fn flash_next_mut(&mut self) -> Qwen4ModelMut<'_> {
        Qwen4ModelMut(self)
    }
}
