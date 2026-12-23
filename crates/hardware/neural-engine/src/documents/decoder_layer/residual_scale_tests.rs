use super::ResidualStreamScale;
use crate::documents::decoder_layer::attention_layer::attention_layer_graph;
use crate::documents::decoder_layer::deltanet_layer::{LayerStageOutputs, deltanet_layer_graph};
use crate::documents::decoder_layer::layer_error::DecoderLayerError;
use crate::documents::decoder_layer::stacked_decoder::{
    StackedAttentionLayer, StackedDecoderLayer, StackedDeltaNetLayer, stacked_decoder_graph,
    stacked_decoder_graph_with_residual_scale,
};
use crate::documents::decoder_layer::test_layer_weights::{
    TINY_MIXER_SHAPE, TinyAttentionLayer, TinyLayer, tiny_attention_shape, tiny_layer_shape,
};
use crate::documents::mil_graph::MilGraph;
use crate::graph_interface::GraphFeature;

#[test]
fn should_accept_valid_residual_scales_and_preserve_identity_defaults() {
    assert!(ResidualStreamScale::IDENTITY.is_identity());
    assert_eq!(
        ResidualStreamScale::default(),
        ResidualStreamScale::IDENTITY
    );
    assert_eq!(
        ResidualStreamScale::new(1.0).expect("1.0 is valid"),
        ResidualStreamScale::IDENTITY
    );
    let quarter = ResidualStreamScale::new(0.25).expect("0.25 is valid");
    assert!(!quarter.is_identity());
    assert_eq!(quarter.factor(), 0.25);
    assert!((quarter.effective_rms_norm_epsilon(1.0e-4) - 6.25e-6).abs() < 1.0e-10);
    // Very tiny epsilons floor at fp16 positive subnormal safety instead of zero.
    assert!(quarter.effective_rms_norm_epsilon(1.0e-6) >= 6.0e-8);
    assert_eq!(quarter.effective_rms_norm_epsilon(0.0), 0.0);
}

#[test]
fn should_refuse_non_positive_above_one_or_non_finite_residual_scales() {
    for invalid in [
        0.0_f32,
        -0.25,
        1.0001,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        assert!(
            matches!(
                ResidualStreamScale::new(invalid),
                Err(DecoderLayerError::InvalidResidualScale { .. })
            ),
            "scale {invalid} must be rejected"
        );
    }
}

#[test]
fn should_emit_zero_extra_operations_when_residual_scale_is_identity() {
    let mut graph = MilGraph::new();
    let residual = graph.input(GraphFeature::new("r", 8, 2).expect("valid"));
    let delta = graph.input(GraphFeature::new("d", 8, 2).expect("valid"));
    let _sum = ResidualStreamScale::IDENTITY
        .add_scaled_contribution(&mut graph, &residual, &delta)
        .expect("identity add");
    assert_eq!(graph.operation_count(), 1);

    let mut scaled_graph = MilGraph::new();
    let scaled_residual = scaled_graph.input(GraphFeature::new("r", 8, 2).expect("valid"));
    let scaled_delta = scaled_graph.input(GraphFeature::new("d", 8, 2).expect("valid"));
    let quarter = ResidualStreamScale::new(0.25).expect("valid");
    let _scaled_sum = quarter
        .add_scaled_contribution(&mut scaled_graph, &scaled_residual, &scaled_delta)
        .expect("scaled add");
    // const(0.25) + mul + add = 3 ops.
    assert_eq!(scaled_graph.operation_count(), 3);
}

#[test]
fn should_build_identical_op_count_for_identity_stacked_graph_and_scale_both_sublayers() {
    let layer_shape = tiny_layer_shape(1);
    let deltanet_weights = TinyLayer::new();
    let attention_weights = TinyAttentionLayer::new();
    let layers = [
        StackedDecoderLayer::DeltaNet(StackedDeltaNetLayer {
            mixer_shape: TINY_MIXER_SHAPE,
            weights: deltanet_weights.weights(),
            stage_outputs: LayerStageOutputs::LayerOnly,
            publish_recurrence_output: false,
        }),
        StackedDecoderLayer::Attention(StackedAttentionLayer {
            mixer_shape: tiny_attention_shape(0),
            weights: attention_weights.weights(),
        }),
    ];

    let baseline = stacked_decoder_graph(layer_shape, &layers).expect("baseline builds");
    let identity = stacked_decoder_graph_with_residual_scale(
        layer_shape,
        &layers,
        ResidualStreamScale::IDENTITY,
    )
    .expect("identity builds");
    let scaled = stacked_decoder_graph_with_residual_scale(
        layer_shape,
        &layers,
        ResidualStreamScale::new(0.25).expect("valid"),
    )
    .expect("scaled builds");

    assert_eq!(baseline.operation_count(), identity.operation_count());
    // 2 layers * 2 residual additions * 2 extra ops (scalar const + mul) = +8 ops.
    assert_eq!(scaled.operation_count(), baseline.operation_count() + 8);
    // Keep single-layer constructors unchanged too.
    assert!(
        deltanet_layer_graph(
            layer_shape,
            TINY_MIXER_SHAPE,
            &deltanet_weights.weights(),
            LayerStageOutputs::LayerOnly,
        )
        .is_ok()
    );
    assert!(
        attention_layer_graph(
            layer_shape,
            tiny_attention_shape(0),
            &attention_weights.weights(),
        )
        .is_ok()
    );
}

#[cfg(target_os = "macos")]
mod macos_hardware_contracts {
    use super::*;
    use crate::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram};
    use crate::documents::decoder_layer::layer_interface::{
        HIDDEN_STATES_NAME, LAYER_OUTPUTS_NAME,
    };
    use crate::documents::package_layout::write_named_ml_package;
    use crate::weights::half_precision::{f16_bits_slice_to_f32, f32_slice_to_f16_bits};

    fn run_stacked_attention_layer(
        residual_scale: ResidualStreamScale,
        input_hidden: &[f32],
    ) -> Vec<f32> {
        let layer_shape = tiny_layer_shape(1);
        let attention_weights = TinyAttentionLayer::new();
        let layers = [StackedDecoderLayer::Attention(StackedAttentionLayer {
            mixer_shape: tiny_attention_shape(0),
            weights: attention_weights.weights(),
        })];
        let graph = stacked_decoder_graph_with_residual_scale(layer_shape, &layers, residual_scale)
            .expect("graph builds");
        let (interface, contents) = graph.finish().expect("program finishes");
        let directory = tempfile::tempdir().expect("tempdir");
        let package = write_named_ml_package(directory.path(), "residual_scale", &contents)
            .expect("package written");
        let mut program =
            CoreMlGraphProgram::load(&package, interface, CoreMlComputeUnits::CpuAndNeuralEngine)
                .expect("loads on Core ML");
        let scaled_input: Vec<f32> = input_hidden
            .iter()
            .map(|value| value * residual_scale.factor())
            .collect();
        program
            .write_input(HIDDEN_STATES_NAME, &f32_slice_to_f16_bits(&scaled_input))
            .expect("write hidden_states");
        let rotary_pairs = tiny_attention_shape(0).rotary_pair_count();
        program
            .write_input(
                "rotary_cosines_0",
                &f32_slice_to_f16_bits(&vec![1.0_f32; rotary_pairs]),
            )
            .expect("write cosines");
        program
            .write_input(
                "rotary_sines_0",
                &f32_slice_to_f16_bits(&vec![0.0_f32; rotary_pairs]),
            )
            .expect("write sines");
        program.predict().expect("predict succeeds");
        let mut output_bits = vec![0_u16; layer_shape.hidden_channels];
        program
            .read_output(LAYER_OUTPUTS_NAME, &mut output_bits)
            .expect("read outputs");
        f16_bits_slice_to_f32(&output_bits)
    }

    fn cosine_similarity(left: &[f32], right: &[f32]) -> f64 {
        let dot: f64 = left
            .iter()
            .zip(right.iter())
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum();
        let left_norm = left
            .iter()
            .map(|a| f64::from(*a) * f64::from(*a))
            .sum::<f64>()
            .sqrt();
        let right_norm = right
            .iter()
            .map(|b| f64::from(*b) * f64::from(*b))
            .sum::<f64>()
            .sqrt();
        dot / (left_norm * right_norm)
    }

    #[test]
    fn should_preserve_direction_through_pre_norm_layers_and_prevent_fp16_residual_overflow() {
        let hidden_channels = tiny_layer_shape(1).hidden_channels;
        let normal_input: Vec<f32> = (0..hidden_channels)
            .map(|channel_index| ((channel_index % 7) as f32 - 3.0) * 0.5)
            .collect();
        let unscaled = run_stacked_attention_layer(ResidualStreamScale::IDENTITY, &normal_input);
        let quarter = ResidualStreamScale::new(0.25).expect("valid");
        let scaled = run_stacked_attention_layer(quarter, &normal_input);
        let rescaled: Vec<f32> = scaled.iter().map(|v| v / quarter.factor()).collect();
        let cosine = cosine_similarity(&unscaled, &rescaled);
        assert!(
            cosine > 0.999,
            "expected scaled residual stream to match unscaled direction, got cosine={cosine:.6}"
        );

        // Input magnitude above fp16 max (80,000) overflows unscaled fp16 immediately,
        // whereas scaling by 0.125 keeps the residual stream finite and direction-preserving.
        let extreme_input: Vec<f32> = normal_input.iter().map(|v| v * 40_000.0).collect();
        let eighth = ResidualStreamScale::new(0.125).expect("valid");
        let scaled_extreme = run_stacked_attention_layer(eighth, &extreme_input);
        assert!(
            scaled_extreme.iter().all(|value| value.is_finite()),
            "scaled residual stream must stay finite under extreme magnitudes"
        );
    }
}
