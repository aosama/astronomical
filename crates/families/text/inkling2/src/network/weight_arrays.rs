//! How a component reports the weights it holds.

use mlx_bridge::MlxArray;

/// A component that holds weights. The model walks its components with this
/// to read weights into memory and to count their bytes, so no list of
/// weights is kept anywhere but in the component that uses them.
pub(crate) trait WeightArrays {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>);
}

pub(crate) fn byte_count_of(arrays: &[&MlxArray]) -> u64 {
    let mut byte_count = 0_u64;
    for array in arrays {
        byte_count = byte_count.saturating_add(array.byte_count() as u64);
    }
    byte_count
}
