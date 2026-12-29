//! Unit tests for the pure steps of the IPC image handler: model matching,
//! command building, and outcome mapping. The journeys that cross the real
//! socket live in `tests/integration/daemon_ipc_images.rs`.

use std::path::PathBuf;

use config::{DiscoveredModel, ImageGenerationCapabilities, ModelCapabilities};
use ipc_protocol::{
    DaemonResponse, GeneratedImage, ImageGenerateRequest, ImageGenerationFailureReason,
    ImageGenerationResultMetadata,
};

use super::{
    ImageTargetModel, build_image_command, find_discovered_model, image_outcome_to_response,
};
use crate::{ImageGenerationExecutionError, ImageGenerationOutput};

fn image_capabilities() -> ImageGenerationCapabilities {
    ImageGenerationCapabilities {
        supports_text_to_image: true,
        supports_image_editing: false,
        supports_multiple_reference_images: false,
        default_steps: 4,
        minimum_dimension_pixels: 64,
        maximum_dimension_pixels: 1_024,
        dimension_multiple_pixels: 16,
    }
}

fn discovered_image_model(model_id: &str) -> DiscoveredModel {
    DiscoveredModel {
        model_id: model_id.to_owned(),
        provider_model_id: None,
        model_family: config::FLUX2_KLEIN_MODEL_FAMILY,
        revision: "revision".to_owned(),
        model_directory: PathBuf::from("/tmp/models"),
        capabilities: ModelCapabilities::ImageGeneration(image_capabilities()),
        license: None,
        model_size_bytes: 1,
    }
}

fn target_model() -> ImageTargetModel {
    ImageTargetModel {
        resolved_model_id: "FLUX.2-klein-4B".to_owned(),
        image_capabilities: image_capabilities(),
    }
}

fn image_request(seed: Option<u64>) -> ImageGenerateRequest {
    ImageGenerateRequest {
        model: "FLUX.2-klein-4B".to_owned(),
        prompt: "a lighthouse at dusk".to_owned(),
        width_pixels: 1_024,
        height_pixels: 576,
        seed,
    }
}

fn completed_output() -> ImageGenerationOutput {
    ImageGenerationOutput {
        generated_image: GeneratedImage {
            mime_type: "image/png".to_owned(),
            encoded_bytes: vec![1, 2, 3],
        },
        result_metadata: ImageGenerationResultMetadata {
            width_pixels: 1_024,
            height_pixels: 576,
            steps: 4,
            guidance_thousandths: 1_000,
            seed: 7,
            elapsed_millis: 900,
        },
    }
}

#[test]
fn should_resolve_discovered_image_models_by_exact_or_leaf_id_and_suggest_or_guide_on_miss() {
    let discovered_models = [discovered_image_model("FLUX.2-klein-4B")];
    for requested_name in ["FLUX.2-klein-4B", "black-forest-labs/FLUX.2-klein-4B"] {
        let found_model = find_discovered_model(&discovered_models, requested_name)
            .expect("exact or org-qualified leaf id should resolve");
        assert_eq!(found_model.model_id, "FLUX.2-klein-4B");
    }

    let near_miss_reason = find_discovered_model(&discovered_models, "FLUX.2-klein-4")
        .expect_err("uninstalled model must not resolve");
    assert!(near_miss_reason.contains("is unknown"));
    assert!(
        near_miss_reason
            .to_ascii_lowercase()
            .contains("did you mean: flux.2-klein-4b")
    );

    let empty_catalog_reason =
        find_discovered_model(&[], "FLUX.2-klein-4B").expect_err("empty catalog rejects");
    assert!(empty_catalog_reason.contains("astronomical models list"));
}

#[test]
fn should_build_image_commands_preserving_explicit_or_zero_seeds_and_drawing_random_seeds() {
    let explicit_command = build_image_command(9, &target_model(), image_request(Some(42)));
    assert_eq!(explicit_command.settings.steps, 4);
    assert_eq!(explicit_command.settings.guidance_thousandths, 1_000);
    assert_eq!(explicit_command.settings.seed, 42);
    assert_eq!(explicit_command.settings.width_pixels, 1_024);
    assert_eq!(explicit_command.settings.height_pixels, 576);
    assert_eq!(explicit_command.model, "FLUX.2-klein-4B");

    let zero_seed_command = build_image_command(5, &target_model(), image_request(Some(0)));
    assert_eq!(zero_seed_command.settings.seed, 0);

    let first_drawn = build_image_command(1, &target_model(), image_request(None));
    let second_drawn = build_image_command(2, &target_model(), image_request(None));
    assert_ne!(first_drawn.settings.seed, second_drawn.settings.seed);
}

#[test]
fn should_map_completed_failed_timed_out_and_unavailable_image_outcomes_to_daemon_responses() {
    let completed_frame = image_outcome_to_response(Ok(completed_output()), target_model());
    let DaemonResponse::ImageGenerationCompleted {
        model,
        image,
        metadata,
    } = completed_frame
    else {
        panic!("completed worker image must become a completion frame");
    };
    assert_eq!(model, "FLUX.2-klein-4B");
    assert_eq!(image.encoded_bytes, vec![1, 2, 3]);
    assert_eq!(metadata.seed, 7);

    let busy_frame = image_outcome_to_response(
        Err(ImageGenerationExecutionError::WorkerFailure(
            ImageGenerationFailureReason::EngineBusy,
        )),
        target_model(),
    );
    assert_eq!(
        busy_frame,
        DaemonResponse::ImageGenerationFailed {
            reason: ImageGenerationFailureReason::EngineBusy
        }
    );

    let deadline_frame = image_outcome_to_response(
        Err(ImageGenerationExecutionError::DeadlineExceeded),
        target_model(),
    );
    assert!(matches!(
        deadline_frame,
        DaemonResponse::ImageGenerationFailed {
            reason: ImageGenerationFailureReason::FatalExecution { .. }
        }
    ));

    let unavailable_frame = image_outcome_to_response(
        Err(ImageGenerationExecutionError::WorkerUnavailable),
        target_model(),
    );
    assert_eq!(
        unavailable_frame,
        DaemonResponse::GenerationRejected {
            reason: "the worker is unavailable".to_owned()
        }
    );
}
