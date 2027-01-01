//! Ternary-Bonsai-2-2B's tokenizer and chat template on the CPU, with the
//! coding fixture every measured prompt is cut from (issue #2900).
//!
//! It is separate from the GPU reference so a whole-model run on the Neural
//! Engine can tokenize its prompt and decode its reply before any GPU model
//! is loaded.

use ipc_protocol::RequestId;
use ipc_protocol::chat_command_test_support::single_user_turn_command;
use qwen4_hybrid::{Qwen3_5ArtifactValidator, Qwen3_5Tokenizer, ValidatedQwen3_5Artifact};
use test_harness::test_run::TestRunContext;

const CODING_FIXTURE: &str =
    include_str!("../../../acceptance/tests/fixtures/synthetic_coding_fixture.txt");
/// The validator's reply budget; it only has to be a valid one.
pub(crate) const MAXIMUM_OUTPUT_TOKENS: u32 = 64;
/// Measured replies are written at temperature 0.7.
const MEASURED_TEMPERATURE_THOUSANDTHS: u16 = 700;
/// A token is at least one character, so an excerpt of fewer characters
/// than the wanted tokens cannot be long enough and is not tokenized.
const LEAST_CHARACTERS_PER_TOKEN: usize = 1;

pub(crate) struct BonsaiTokenizer {
    tokenizer: Qwen3_5Tokenizer,
    /// The checkpoint's own identifier, which a chat request has to name.
    model_id: String,
}

impl BonsaiTokenizer {
    /// Loads the tokenizer of the model named by `model_directory` in the
    /// test-run configuration.
    pub(crate) fn load() -> Self {
        let model_directory = TestRunContext::current().required_model_directory();
        let validated_artifact = Qwen3_5ArtifactValidator::new()
            .validate(&model_directory, MAXIMUM_OUTPUT_TOKENS)
            .expect("the Bonsai 2B checkpoint passes production validation");
        Self::from_validated_artifact(&validated_artifact)
    }

    pub(crate) fn from_validated_artifact(validated_artifact: &ValidatedQwen3_5Artifact) -> Self {
        Self {
            tokenizer: Qwen3_5Tokenizer::from_validated_artifact(validated_artifact)
                .expect("the tokenizer loads"),
            model_id: validated_artifact.model_id().to_owned(),
        }
    }

    /// The coding fixture's first `token_count` tokens.
    pub(crate) fn fixture_tokens(&self, token_count: usize) -> Vec<u32> {
        let mut fixture_tokens = self
            .tokenizer
            .encode_prompt(CODING_FIXTURE)
            .expect("the coding fixture encodes");
        assert!(
            fixture_tokens.len() >= token_count,
            "the coding fixture holds {} tokens, fewer than {token_count}",
            fixture_tokens.len()
        );
        fixture_tokens.truncate(token_count);
        fixture_tokens
    }

    /// A chat prompt of at least `minimum_token_count` tokens: the coding
    /// fixture's first whole lines, as few as reach that length, then
    /// `question`.
    pub(crate) fn fixture_question_tokens(
        &self,
        question: &str,
        minimum_token_count: usize,
    ) -> Vec<u32> {
        let mut fixture_excerpt = String::new();
        for fixture_line in CODING_FIXTURE.lines() {
            fixture_excerpt.push_str(fixture_line);
            fixture_excerpt.push('\n');
            if fixture_excerpt.len() < minimum_token_count * LEAST_CHARACTERS_PER_TOKEN {
                continue;
            }
            let prompt_tokens = self.chat_prompt_tokens(&format!("{fixture_excerpt}\n{question}"));
            if prompt_tokens.len() >= minimum_token_count {
                return prompt_tokens;
            }
        }
        panic!("the coding fixture is shorter than {minimum_token_count} tokens");
    }

    /// Builds a long-context prompt of at least `target_token_count` tokens by
    /// placing `opening_fact` at the start (Bank 0), padding with numbered
    /// copies of `synthetic_coding_fixture.txt`, and asking `question` at the end.
    pub(crate) fn long_needle_prompt_tokens(
        &self,
        opening_fact: &str,
        question: &str,
        target_token_count: usize,
    ) -> Vec<u32> {
        let single_copy_tokens = self
            .tokenizer
            .encode_prompt(CODING_FIXTURE)
            .expect("the coding fixture encodes")
            .len()
            .max(1);
        let copies_needed = target_token_count.div_ceil(single_copy_tokens);
        let mut body = String::with_capacity(copies_needed * (CODING_FIXTURE.len() + 32) + 512);
        body.push_str(opening_fact);
        body.push_str("\n\n");
        for copy_index in 0..copies_needed {
            body.push_str(&format!(
                "# === Synthetic Module Copy {} ===\n",
                copy_index + 1
            ));
            body.push_str(CODING_FIXTURE);
            body.push('\n');
        }
        // Trim whole lines from the end if the final copy overshot significantly.
        let mut tokens = self.chat_prompt_tokens(&format!("{body}\n{question}"));
        if tokens.len() > target_token_count + 512 {
            let excess_ratio = (tokens.len() - target_token_count) as f64 / tokens.len() as f64;
            let keep_bytes = ((body.len() as f64) * (1.0 - excess_ratio)).max(256.0) as usize;
            let cut_at = body
                .char_indices()
                .take_while(|&(byte_idx, _)| byte_idx <= keep_bytes)
                .filter(|&(_, ch)| ch == '\n')
                .map(|(byte_idx, _)| byte_idx)
                .last()
                .unwrap_or(body.len());
            body.truncate(cut_at);
            tokens = self.chat_prompt_tokens(&format!("{body}\n{question}"));
        }
        tokens
    }

    /// `user_message` as the one user turn of a chat with thinking off,
    /// rendered and tokenized the way serving does.
    pub(crate) fn chat_prompt_tokens(&self, user_message: &str) -> Vec<u32> {
        let chat_generation_command = single_user_turn_command(
            RequestId::new(0),
            &self.model_id,
            user_message,
            MAXIMUM_OUTPUT_TOKENS as u16,
            Some(MEASURED_TEMPERATURE_THOUSANDTHS),
        );
        self.tokenizer
            .prepare_chat(&chat_generation_command, false)
            .expect("the chat prompt renders and tokenizes")
            .input_token_ids()
            .to_vec()
    }

    /// Whether `token` ends a reply.
    pub(crate) fn is_stop_token(&self, token: u32) -> bool {
        token == self.tokenizer.im_end_token_id() || token == self.tokenizer.end_of_text_token_id()
    }

    /// The text of `tokens`.
    pub(crate) fn decoded_text(&self, tokens: &[u32]) -> String {
        let mut decoder = self.tokenizer.incremental_decoder();
        let mut text = String::new();
        for token in tokens {
            if let Some(piece) = decoder.push_token(*token).expect("a reply token decodes") {
                text.push_str(&piece);
            }
        }
        if let Some(piece) = decoder.finish().expect("the reply's end decodes") {
            text.push_str(&piece);
        }
        text
    }
}
