//! The two measured tasks and their prompts: writing code after a short
//! prompt and after a long one of about 5,000 tokens (1,000 for the dense
//! 27B, which reads about 330 tokens a second). Code is the only work
//! measured, because writing code is what most people use Astronomical for.
//! The long prompt and the warm-up are cut from the repository's coding
//! fixture (AGENTS.md), and each round asks for something different so no reply repeats
//! another.

use std::path::Path;

/// Characters of the coding fixture for about 10,000 tokens: it packs about
/// 4 characters a token (22,500 characters measured 5,651 tokens on the
/// Ornith tokenizer). The fixture holds about 7,000 tokens, so a prompt
/// asked to be longer than that is the whole fixture.
const LONG_CODE_CHARACTERS: usize = 40_000;
/// The prompt size the character counts above give.
const CALIBRATED_LONG_PROMPT_TOKENS: u32 = 10_000;
/// The long prompts' usual size. It was 10,000 tokens; every token of it is
/// read on every measured long-prompt reply, and halving it halves that wait
/// while 5,000 tokens still show prompt reading at a real length.
pub const USUAL_LONG_PROMPT_TOKENS: u32 = 5_000;
const FIXTURES_DIRECTORY: &str = "verification/acceptance/tests/fixtures";

/// Characters of the coding fixture the warm-up reads: about 500 tokens.
const WARMUP_CODE_CHARACTERS: usize = 2_000;
const CODE_TASKS: [&str; 3] = [
    "parses a CSV file of expenses and prints a monthly summary",
    "implements a small least-recently-used lookup table with tests",
    "retries an HTTP request with exponential backoff and jitter",
];
const LONG_CODE_TASKS: [&str; 3] = [
    "computes the mean and variance of an array along an axis",
    "pads an array to a target shape with a constant value",
    "splits an array into equal chunks along an axis",
];

/// One measured task, in the order a round runs them.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpeedTask {
    ShortPromptCode,
    LongPromptCode,
}

impl SpeedTask {
    pub const ALL: [Self; 2] = [Self::ShortPromptCode, Self::LongPromptCode];

    /// The catalog's field name for this task's rate.
    #[must_use]
    pub const fn catalog_field(self) -> &'static str {
        match self {
            Self::ShortPromptCode => "code_short_prompt",
            Self::LongPromptCode => "code_long_prompt",
        }
    }

    /// The temperature people write code at. Greedy is never a speed a
    /// person sees, and a drafter keeps more tokens at lower temperatures,
    /// so a lower one would overstate drafting.
    #[must_use]
    pub const fn default_temperature(self) -> f64 {
        match self {
            Self::ShortPromptCode | Self::LongPromptCode => 0.7,
        }
    }
}

/// The fixture texts the prompts are cut from, read once.
pub struct SpeedPrompts {
    source_code_text: String,
}

impl SpeedPrompts {
    pub fn load(repository_root: &Path) -> Result<Self, String> {
        Ok(Self {
            source_code_text: read_fixture(repository_root, "synthetic_coding_fixture.txt")?,
        })
    }

    /// About 500 prompt tokens, answered with 50: loads the model and warms
    /// its kernels before anything is measured.
    #[must_use]
    pub fn warmup_prompt(&self) -> String {
        format!(
            "{}\n\nContinue the code above.",
            trailing_characters(&self.source_code_text, WARMUP_CODE_CHARACTERS)
        )
    }

    /// A long prompt opens with its round's own instruction, so no round
    /// shares a long prefix with another round or with the warm-up: an engine
    /// that keeps a prompt it has already read would otherwise read rounds
    /// two and three at a speed no person's first prompt sees.
    #[must_use]
    pub fn task_prompt(
        &self,
        speed_task: SpeedTask,
        round_index: usize,
        long_prompt_tokens: u32,
    ) -> String {
        let round_slot = round_index % 3;
        match speed_task {
            SpeedTask::ShortPromptCode => {
                format!("Write a Python module that {}.", CODE_TASKS[round_slot])
            }
            SpeedTask::LongPromptCode => format!(
                "Read the code below, then in the same style write a new function that {}.\n\n{}",
                LONG_CODE_TASKS[round_slot],
                leading_characters(
                    &self.source_code_text,
                    characters_for(LONG_CODE_CHARACTERS, long_prompt_tokens)
                )
            ),
        }
    }
}

fn read_fixture(repository_root: &Path, file_name: &str) -> Result<String, String> {
    let fixture_path = repository_root.join(FIXTURES_DIRECTORY).join(file_name);
    std::fs::read_to_string(&fixture_path)
        .map_err(|read_error| format!("could not read {}: {read_error}", fixture_path.display()))
}

/// The characters of a fixture for `long_prompt_tokens`, scaled from the
/// count that gives the usual 10,000.
fn characters_for(usual_character_count: usize, long_prompt_tokens: u32) -> usize {
    usual_character_count * long_prompt_tokens as usize / CALIBRATED_LONG_PROMPT_TOKENS as usize
}

/// The first characters of a text, cut on a character boundary.
fn leading_characters(text: &str, character_count: usize) -> &str {
    text.char_indices()
        .nth(character_count)
        .map_or(text, |(byte_index, _)| &text[..byte_index])
}

/// The last characters of a text, cut on a character boundary: the warm-up
/// reads the fixture's end, so it shares no prefix with a long prompt, which
/// reads its start.
fn trailing_characters(text: &str, character_count: usize) -> &str {
    let total_character_count = text.chars().count();
    text.char_indices()
        .nth(total_character_count.saturating_sub(character_count))
        .map_or("", |(byte_index, _)| &text[byte_index..])
}

#[cfg(test)]
#[path = "speed_prompts_tests.rs"]
mod speed_prompts_tests;
