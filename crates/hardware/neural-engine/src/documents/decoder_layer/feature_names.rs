//! Feature names shared by a one-layer program and a program that holds
//! several layers. A one-layer program uses the stem alone, which the
//! existing runners already bind. A stacked program suffixes the layer index
//! so each layer's state is its own input and output.

/// `stem` for one layer, `stem_index` when several layers share a program.
#[must_use]
pub fn layer_feature_name(stem: &str, layer_index: usize) -> String {
    format!("{stem}_{layer_index}")
}

#[cfg(test)]
mod tests {
    use super::layer_feature_name;

    #[test]
    fn should_suffix_the_layer_index_onto_the_stem() {
        assert_eq!(
            layer_feature_name("convolution_window", 0),
            "convolution_window_0"
        );
        assert_eq!(layer_feature_name("final_state", 11), "final_state_11");
    }
}
