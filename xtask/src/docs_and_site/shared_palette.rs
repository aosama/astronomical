//! `cargo xtask shared-palette [--check]`: writes the tokens of
//! `apps/shared-palette.yaml` into the marked regions of the stylesheets that
//! share them, or with `--check` refuses a stylesheet whose region differs.
//!
//! The chat window and Observatory are served from different places, and
//! neither should depend on the other being reachable, so each keeps its own
//! stylesheet. Writing one source into both at commit time keeps them in step
//! without a shared runtime file (issue #2075). A region opens with a line
//! naming its appearance and closes with an end line; everything between is
//! rewritten, and the rest of each stylesheet stays hand-written.

use std::fs;
use std::path::Path;

use crate::check_flag::is_check_only;
use crate::step_log::log_line;

const USAGE: &str = "usage: cargo xtask shared-palette [--check]";
const PALETTE_SOURCE_PATH: &str = "apps/shared-palette.yaml";
/// The stylesheets that carry the shared palette. Each must hold at least one
/// light and one dark region, so a deleted marker fails instead of silently
/// leaving a stylesheet out of step.
const PALETTE_STYLESHEET_PATHS: [&str; 2] = [
    "apps/thin-talk/web/src/tokens.css",
    "apps/daemon-observatory/console/console.css",
];
const APPEARANCES: [&str; 2] = ["light", "dark"];

/// One appearance's tokens, in the order the source lists them.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct AppearancePalette {
    pub(crate) appearance: String,
    pub(crate) tokens: Vec<(String, String)>,
}

pub fn run(repository_root: &Path, arguments: &[String]) -> Result<(), String> {
    let is_check_only = is_check_only(arguments, USAGE)?;
    let source_text =
        fs::read_to_string(repository_root.join(PALETTE_SOURCE_PATH)).map_err(|read_error| {
            format!("[shared-palette] cannot read {PALETTE_SOURCE_PATH}: {read_error}")
        })?;
    let palettes = parse_palette_source(&source_text)?;
    let mut drifted_stylesheet_paths = Vec::new();
    for stylesheet_path in PALETTE_STYLESHEET_PATHS {
        let stylesheet_file = repository_root.join(stylesheet_path);
        let stylesheet_text = fs::read_to_string(&stylesheet_file).map_err(|read_error| {
            format!("[shared-palette] cannot read {stylesheet_path}: {read_error}")
        })?;
        let written_text =
            write_palette_regions(&stylesheet_text, &palettes).map_err(|region_error| {
                format!("[shared-palette] {stylesheet_path}: {region_error}")
            })?;
        if written_text == stylesheet_text {
            continue;
        }
        if is_check_only {
            drifted_stylesheet_paths.push(stylesheet_path);
        } else {
            fs::write(&stylesheet_file, written_text).map_err(|write_error| {
                format!("[shared-palette] cannot write {stylesheet_path}: {write_error}")
            })?;
            log_line(&format!(
                "[shared-palette] status=written file={stylesheet_path}"
            ));
        }
    }
    if !drifted_stylesheet_paths.is_empty() {
        return Err(format!(
            "[shared-palette] status=failed reason=stylesheet-differs-from-source files={} hint=\"run cargo xtask shared-palette and commit the result\"",
            drifted_stylesheet_paths.join(",")
        ));
    }
    log_line("[shared-palette] status=success");
    Ok(())
}

/// Pure: the source's appearances, each with its tokens in source order.
/// Both appearances must name the same tokens in the same order, because a
/// token the dark palette forgets would otherwise keep its light value there.
pub(crate) fn parse_palette_source(source_text: &str) -> Result<Vec<AppearancePalette>, String> {
    let source_document: serde_yaml::Mapping =
        serde_yaml::from_str(source_text).map_err(|parse_error| {
            format!("[shared-palette] {PALETTE_SOURCE_PATH} is not valid: {parse_error}")
        })?;
    let mut palettes = Vec::with_capacity(APPEARANCES.len());
    for appearance in APPEARANCES {
        let appearance_tokens = source_document
            .get(appearance)
            .and_then(serde_yaml::Value::as_mapping)
            .ok_or_else(|| {
                format!("[shared-palette] {PALETTE_SOURCE_PATH} has no `{appearance}` tokens")
            })?;
        palettes.push(AppearancePalette {
            appearance: appearance.to_owned(),
            tokens: token_pairs(appearance, appearance_tokens)?,
        });
    }
    let light_names = token_names(&palettes[0]);
    if light_names != token_names(&palettes[1]) {
        return Err(format!(
            "[shared-palette] {PALETTE_SOURCE_PATH}: light and dark must name the same tokens in the same order"
        ));
    }
    Ok(palettes)
}

fn token_pairs(
    appearance: &str,
    appearance_tokens: &serde_yaml::Mapping,
) -> Result<Vec<(String, String)>, String> {
    let mut tokens = Vec::with_capacity(appearance_tokens.len());
    for (token_name, token_value) in appearance_tokens {
        let (Some(token_name), Some(token_value)) = (token_name.as_str(), token_value.as_str())
        else {
            return Err(format!(
                "[shared-palette] {PALETTE_SOURCE_PATH}: every `{appearance}` token needs a name and a quoted value"
            ));
        };
        if !token_name.starts_with("--")
            || token_value.trim().is_empty()
            || token_value.contains(';')
        {
            return Err(format!(
                "[shared-palette] {PALETTE_SOURCE_PATH}: `{appearance}` token `{token_name}` must start with `--` and hold one value"
            ));
        }
        tokens.push((token_name.to_owned(), token_value.to_owned()));
    }
    Ok(tokens)
}

fn token_names(palette: &AppearancePalette) -> Vec<&str> {
    let mut names = Vec::with_capacity(palette.tokens.len());
    for (token_name, _) in &palette.tokens {
        names.push(token_name.as_str());
    }
    names
}

/// The line that opens a region of `appearance`'s tokens.
pub(crate) fn region_start_line(appearance: &str) -> String {
    format!(
        "/* Shared palette ({appearance}), written by `cargo xtask shared-palette` from {PALETTE_SOURCE_PATH}: change it there. */"
    )
}

/// The line that closes a region of `appearance`'s tokens.
pub(crate) fn region_end_line(appearance: &str) -> String {
    format!("/* End of the shared palette ({appearance}). */")
}

/// Pure: `stylesheet_text` with every region's lines rewritten from
/// `palettes`, each token at its start line's indentation.
pub(crate) fn write_palette_regions(
    stylesheet_text: &str,
    palettes: &[AppearancePalette],
) -> Result<String, String> {
    let mut written_text = stylesheet_text.to_owned();
    for palette in palettes {
        let (rewritten_text, region_count) = write_appearance_regions(&written_text, palette)?;
        if region_count == 0 {
            return Err(format!(
                "no {} region; add its start and end lines",
                palette.appearance
            ));
        }
        written_text = rewritten_text;
    }
    Ok(written_text)
}

fn write_appearance_regions(
    stylesheet_text: &str,
    palette: &AppearancePalette,
) -> Result<(String, usize), String> {
    let start_line = region_start_line(&palette.appearance);
    let end_line = region_end_line(&palette.appearance);
    let mut written_lines: Vec<String> = Vec::new();
    let mut region_count = 0;
    let mut open_region_indentation: Option<String> = None;
    for stylesheet_line in stylesheet_text.lines() {
        let trimmed_line = stylesheet_line.trim();
        if let Some(indentation) = &open_region_indentation {
            if trimmed_line == end_line {
                for (token_name, token_value) in &palette.tokens {
                    written_lines.push(format!("{indentation}{token_name}: {token_value};"));
                }
                written_lines.push(stylesheet_line.to_owned());
                open_region_indentation = None;
            } else if trimmed_line == start_line {
                return Err(format!(
                    "a {} region opens inside another",
                    palette.appearance
                ));
            }
            continue;
        }
        if trimmed_line == start_line {
            region_count += 1;
            let indentation_width = stylesheet_line.len() - stylesheet_line.trim_start().len();
            open_region_indentation = Some(stylesheet_line[..indentation_width].to_owned());
        } else if trimmed_line == end_line {
            return Err(format!(
                "a {} region closes without opening",
                palette.appearance
            ));
        }
        written_lines.push(stylesheet_line.to_owned());
    }
    if open_region_indentation.is_some() {
        return Err(format!("a {} region never closes", palette.appearance));
    }
    let mut written_text = written_lines.join("\n");
    if stylesheet_text.ends_with('\n') {
        written_text.push('\n');
    }
    Ok((written_text, region_count))
}
