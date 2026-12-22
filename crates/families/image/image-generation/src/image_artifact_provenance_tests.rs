use model_discovery::{ImageDirectoryEvidence, ImageGenerationCapabilities, ModelLicense};

use super::{ImageArtifactProvenance, identifies_published_build, is_immutable_hex_revision};

#[test]
fn should_match_published_builds_by_canonical_provider_or_fork_path_with_hex_sha() {
    let valid_sha = "4db4e8c0c0e7a1debf0320415bec8388e888494c";
    for candidate_id in [
        "Qwen-Image-2.1-MLX-4bit",
        "mlx-community/Qwen-Image-2.1-MLX-4bit",
        "mirror-org/Qwen-Image-2.1-MLX-4bit",
    ] {
        let provenance = ImageArtifactProvenance::new(candidate_id, valid_sha, "qwen-research");
        assert!(provenance.matches_published_build(
            "Qwen-Image-2.1-MLX-4bit",
            "mlx-community/Qwen-Image-2.1-MLX-4bit",
            "qwen-research",
        ));
    }
}

#[test]
fn should_reject_mutable_revisions_wrong_licenses_and_other_repositories() {
    let valid_sha = "e7b7dc27f91deacad38e78976d1f2b499d76a294";
    assert!(!is_immutable_hex_revision("main"));
    assert!(!is_immutable_hex_revision(&"a".repeat(39)));
    assert!(!is_immutable_hex_revision(&format!("{}g", "a".repeat(39))));
    assert!(!identifies_published_build(
        "mlx-community/flux2-klein-9b-4bit",
        "flux2-klein-4b-4bit",
        "mlx-community/flux2-klein-4b-4bit",
    ));

    let wrong_license = ImageArtifactProvenance::new("FLUX.2-klein-4B", valid_sha, "MIT");
    assert!(!wrong_license.matches_published_build(
        "FLUX.2-klein-4B",
        "black-forest-labs/FLUX.2-klein-4B",
        "Apache-2.0",
    ));
}

#[test]
fn should_preserve_evidence_fields_and_consume_revision() {
    let evidence = ImageDirectoryEvidence {
        canonical_model_id: "FLUX.2-klein-4B".to_owned(),
        provider_model_id: "black-forest-labs/FLUX.2-klein-4B".to_owned(),
        revision: "e7b7dc27f91deacad38e78976d1f2b499d76a294".to_owned(),
        license: ModelLicense::Apache20,
        capabilities: ImageGenerationCapabilities {
            supports_text_to_image: true,
            supports_image_editing: false,
            supports_multiple_reference_images: false,
            default_steps: 4,
            minimum_dimension_pixels: 64,
            maximum_dimension_pixels: 1_024,
            dimension_multiple_pixels: 16,
        },
        model_size_bytes: 1_024,
    };
    let provenance = ImageArtifactProvenance::from_directory_evidence(evidence);
    assert_eq!(provenance.model_id(), "black-forest-labs/FLUX.2-klein-4B");
    assert_eq!(provenance.license_identifier(), "Apache-2.0");
    assert_eq!(
        provenance.into_revision(),
        "e7b7dc27f91deacad38e78976d1f2b499d76a294"
    );
}

#[test]
fn should_validate_published_build_provenance_and_surface_rejected_fields() {
    let valid_sha = "4db4e8c0c0e7a1debf0320415bec8388e888494c";
    let valid_provenance = ImageArtifactProvenance::new(
        "mlx-community/Qwen-Image-2.1-MLX-4bit",
        valid_sha,
        "qwen-research",
    );
    assert_eq!(
        super::validate_published_build_provenance(
            &valid_provenance,
            "Qwen-Image-2.1-MLX-4bit",
            "mlx-community/Qwen-Image-2.1-MLX-4bit",
            "qwen-research",
            |model_id, revision, license_identifier| (model_id, revision, license_identifier),
        ),
        Ok(())
    );

    let bad_provenance = ImageArtifactProvenance::new("other/model", "main", "MIT");
    assert_eq!(
        super::validate_published_build_provenance(
            &bad_provenance,
            "Qwen-Image-2.1-MLX-4bit",
            "mlx-community/Qwen-Image-2.1-MLX-4bit",
            "qwen-research",
            |model_id, revision, license_identifier| (model_id, revision, license_identifier),
        ),
        Err((
            "other/model".to_owned(),
            "main".to_owned(),
            "MIT".to_owned()
        ))
    );
}
