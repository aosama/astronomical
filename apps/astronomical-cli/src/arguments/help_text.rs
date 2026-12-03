//! The `astronomical --help` text: every verb's usage, what it does, and its
//! options, kept apart from the parser so neither crowds the other.
//!
//! The text lives in `help_text.txt` rather than in Rust string literals so
//! the repository's skill check (`cargo xtask skill-site --check`) reads the
//! very text the CLI prints, on Linux and without building the CLI: a change
//! to the skill alone is then proven without the macOS lanes.

pub(super) const HELP_TEXT: &str = include_str!("help_text.txt");
