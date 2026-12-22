//! Internal localhost `GET /v1/skill` endpoint.
//!
//! Serves the Astronomical skill, every file of it, to the chat app's Ground
//! Control helper, which reads it to answer questions about the app and to
//! guide a person through setting it up. The copy on disk is served, because
//! that is the one a download from the site may have brought up to date; the
//! copy compiled into the engine stands in when the folder cannot be read,
//! so the helper is never left without its guide.

use std::path::Path;

use axum::{Json, extract::State};
use serde::Serialize;

use crate::application::ApplicationState;
use crate::astronomical_skill::EMBEDDED_SKILL_FILES;

#[derive(Debug, Eq, PartialEq, Serialize)]
pub(crate) struct SkillGuideFile {
    /// The file's path inside the skill folder, as the skill's own index
    /// names it (`references/coding-tools.md`).
    pub(crate) path: String,
    pub(crate) text: String,
}

#[derive(Serialize)]
pub(crate) struct SkillGuideView {
    files: Vec<SkillGuideFile>,
}

pub(crate) async fn show_skill_guide(
    State(application_state): State<ApplicationState>,
) -> Json<SkillGuideView> {
    let installed_skill_folder = application_state
        .reloadable_config
        .as_ref()
        .and_then(|reloadable_config| reloadable_config.read().ok())
        .and_then(|resolved_runtime_config| {
            resolved_runtime_config
                .skill_settings
                .index_path
                .parent()
                .map(Path::to_path_buf)
        });
    let files = match installed_skill_folder {
        Some(skill_folder) => skill_guide_files(&skill_folder),
        None => embedded_skill_guide_files(),
    };
    Json(SkillGuideView { files })
}

/// The skill's files read from `skill_folder`, in the order the engine
/// installs them. One unreadable file means the folder is not a whole skill,
/// so the compiled-in copy is served instead of a guide with a hole in it.
pub(crate) fn skill_guide_files(skill_folder: &Path) -> Vec<SkillGuideFile> {
    let mut guide_files = Vec::new();
    for (relative_path, _) in EMBEDDED_SKILL_FILES {
        let Ok(text) = std::fs::read_to_string(skill_folder.join(relative_path)) else {
            return embedded_skill_guide_files();
        };
        guide_files.push(SkillGuideFile {
            path: relative_path.to_owned(),
            text,
        });
    }
    guide_files
}

pub(crate) fn embedded_skill_guide_files() -> Vec<SkillGuideFile> {
    let mut guide_files = Vec::new();
    for (relative_path, text) in EMBEDDED_SKILL_FILES {
        guide_files.push(SkillGuideFile {
            path: relative_path.to_owned(),
            text: text.to_owned(),
        });
    }
    guide_files
}

#[cfg(test)]
#[path = "skill_guide_tests.rs"]
mod skill_guide_tests;
