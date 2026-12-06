//! The template arguments the custom Metal kernels take, shared by every
//! kernel family in this crate.

use mlx_bridge::{MlxDtype, MlxMetalKernelTemplateArgument};

/// The template integer `name` = `value` of a custom kernel launch.
pub fn integer(name: &'static str, value: i32) -> MlxMetalKernelTemplateArgument {
    MlxMetalKernelTemplateArgument::Integer {
        name,
        integer_template_argument: value,
    }
}

/// The template dtype `name` = `value` of a custom kernel launch.
pub fn dtype(name: &'static str, value: MlxDtype) -> MlxMetalKernelTemplateArgument {
    MlxMetalKernelTemplateArgument::Dtype { name, dtype: value }
}
