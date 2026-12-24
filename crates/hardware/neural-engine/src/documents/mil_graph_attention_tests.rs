use super::split_head_channel_major_self_attention;
use crate::documents::mil_graph::{MilGraph, MilGraphError};
use crate::documents::mil_graph_shapes::GraphShapeError;
use crate::graph_interface::GraphFeature;

#[test]
fn should_reject_invalid_sdpa_and_split_head_shapes() {
    let mut graph = MilGraph::new();
    let q_2d = graph.input(GraphFeature::new("q2", 8, 4).expect("f"));
    let q_2d_flat = graph.reshape(&q_2d, &[8, 4]).expect("r");
    assert!(matches!(
        graph.scaled_dot_product_attention(&q_2d_flat, &q_2d_flat, &q_2d_flat, None),
        Err(MilGraphError::Shape(GraphShapeError::Mismatch { .. }))
    ));

    let q = graph.reshape(&q_2d, &[1, 2, 4, 4]).expect("q");
    let k = graph.reshape(&q_2d, &[1, 2, 2, 8]).expect("k");
    assert!(matches!(
        graph.scaled_dot_product_attention(&q, &k, &k, None),
        Err(MilGraphError::Shape(GraphShapeError::Mismatch { .. }))
    ));

    let mask_bad = graph.input(GraphFeature::new("m", 5, 1).expect("m"));
    let mask_bad_4d = graph.reshape(&mask_bad, &[1, 1, 1, 5]).expect("m4");
    assert!(matches!(
        graph.scaled_dot_product_attention(&q, &q, &q, Some(&mask_bad_4d)),
        Err(MilGraphError::Shape(
            GraphShapeError::NotBroadcastable { .. }
        ))
    ));

    let ok_mask = graph.input(GraphFeature::new("ok_m", 4, 1).expect("m"));
    let ok_mask_4d = graph.reshape(&ok_mask, &[1, 1, 1, 4]).expect("m4");
    let out = graph
        .scaled_dot_product_attention(&q, &q, &q, Some(&ok_mask_4d))
        .expect("valid sdpa");
    assert_eq!(out.dimensions(), &[1, 2, 4, 4]);

    assert!(matches!(
        split_head_channel_major_self_attention(&mut graph, &q, &k, &q, &ok_mask_4d),
        Err(MilGraphError::Shape(GraphShapeError::Mismatch { .. }))
    ));
}

#[cfg(target_os = "macos")]
mod macos_sdpa_contracts {
    use super::*;
    use crate::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram};
    use crate::documents::mil_graph_operations::BinaryOperation;
    use crate::documents::package_layout::write_named_ml_package;
    use crate::weights::half_precision::{f16_bits_slice_to_f32, f32_slice_to_f16_bits};

    #[derive(Clone, Copy)]
    enum SelfAttnKind {
        ManualBatched,
        CoreMl8Sdpa,
        SplitHead4D,
    }

    fn build_self_attention_graph(
        head_count: usize,
        head_dim: usize,
        patch_count: usize,
        kind: SelfAttnKind,
    ) -> MilGraph {
        let channels = head_count * head_dim;
        let mut graph = MilGraph::new();
        let q_in = graph.input(GraphFeature::new("q", channels, patch_count).expect("q"));
        let k_in = graph.input(GraphFeature::new("k", channels, patch_count).expect("k"));
        let v_in = graph.input(GraphFeature::new("v", channels, patch_count).expect("v"));
        let mask_in = graph.input(GraphFeature::new("mask", patch_count, 1).expect("m"));

        let q4 = graph
            .reshape(&q_in, &[1, head_count, head_dim, patch_count])
            .expect("q4");
        let k4 = graph
            .reshape(&k_in, &[1, head_count, head_dim, patch_count])
            .expect("k4");
        let v4 = graph
            .reshape(&v_in, &[1, head_count, head_dim, patch_count])
            .expect("v4");
        let mask4 = graph
            .reshape(&mask_in, &[1, 1, 1, patch_count])
            .expect("m4");
        let scale = 1.0 / (head_dim as f32).sqrt();

        let attended_4d = match kind {
            SelfAttnKind::ManualBatched => {
                let q_scaled = graph.scale(&q4, scale).expect("scale");
                let scores = graph.matmul(&q_scaled, &k4, true, false).expect("mm1");
                let masked = graph
                    .binary(BinaryOperation::Add, &scores, &mask4)
                    .expect("add");
                let weights = graph.softmax(&masked, 3).expect("sm");
                graph.matmul(&v4, &weights, false, true).expect("mm2")
            }
            SelfAttnKind::CoreMl8Sdpa => {
                let q_bhsd = graph.transpose(&q4, &[0, 1, 3, 2]).expect("tr q");
                let k_bhsd = graph.transpose(&k4, &[0, 1, 3, 2]).expect("tr k");
                let v_bhsd = graph.transpose(&v4, &[0, 1, 3, 2]).expect("tr v");
                let out_bhsd = graph
                    .scaled_dot_product_attention(&q_bhsd, &k_bhsd, &v_bhsd, Some(&mask4))
                    .expect("sdpa");
                graph.transpose(&out_bhsd, &[0, 1, 3, 2]).expect("tr out")
            }
            SelfAttnKind::SplitHead4D => {
                let q_scaled = graph.scale(&q4, scale).expect("scale");
                split_head_channel_major_self_attention(&mut graph, &q_scaled, &k4, &v4, &mask4)
                    .expect("split4d")
            }
        };
        let out = graph
            .reshape(&attended_4d, &[1, channels, 1, patch_count])
            .expect("out");
        graph.output("y", &out).expect("out");
        graph
    }

    #[test]
    fn should_match_manual_sdpa_for_coreml8_sdpa_and_split_head_4d_on_core_ml() {
        let (head_count, head_dim, patch_count) = (4_usize, 16_usize, 12_usize);
        let channels = head_count * head_dim;
        let q_f32: Vec<f32> = (0..channels * patch_count)
            .map(|element_index| ((element_index as f32) * 0.17).sin() * 0.5)
            .collect();
        let k_f32: Vec<f32> = (0..channels * patch_count)
            .map(|element_index| ((element_index as f32) * 0.23).cos() * 0.5)
            .collect();
        let v_f32: Vec<f32> = (0..channels * patch_count)
            .map(|element_index| ((element_index as f32) * 0.11).sin() * 0.5)
            .collect();
        let mut mask_f32 = vec![0.0_f32; patch_count];
        mask_f32[patch_count - 1] = -1.0e4;

        let run_kind = |kind: SelfAttnKind, label: &str| -> Vec<f32> {
            let graph = build_self_attention_graph(head_count, head_dim, patch_count, kind);
            let (iface, pkg) = graph.finish().expect("finish");
            let dir = tempfile::tempdir().expect("tmp");
            let path = write_named_ml_package(dir.path(), label, &pkg).expect("write");
            let mut prog = CoreMlGraphProgram::load(&path, iface, CoreMlComputeUnits::CpuOnly)
                .unwrap_or_else(|err| panic!("{label} failed: {err}"));
            prog.write_input("q", &f32_slice_to_f16_bits(&q_f32))
                .expect("write q");
            prog.write_input("k", &f32_slice_to_f16_bits(&k_f32))
                .expect("write k");
            prog.write_input("v", &f32_slice_to_f16_bits(&v_f32))
                .expect("write v");
            prog.write_input("mask", &f32_slice_to_f16_bits(&mask_f32))
                .expect("write mask");
            prog.predict().expect("predict");
            let mut out = vec![0_u16; channels * patch_count];
            prog.read_output("y", &mut out).expect("read");
            f16_bits_slice_to_f32(&out)
        };

        let ref_out = run_kind(SelfAttnKind::ManualBatched, "manual");
        for (kind, label) in [
            (SelfAttnKind::CoreMl8Sdpa, "coreml8_sdpa"),
            (SelfAttnKind::SplitHead4D, "split_head_4d"),
        ] {
            let got = run_kind(kind, label);
            for (slot_index, (&ref_val, &got_val)) in ref_out.iter().zip(got.iter()).enumerate() {
                assert!(
                    (ref_val - got_val).abs() < 3.0e-3,
                    "{label} mismatch at {slot_index}: ref={ref_val}, got={got_val}"
                );
            }
        }
    }
}
