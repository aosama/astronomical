"""Writes the Inkling 2 Mini reference fixtures (issue #2772).

Run it offline; the acceptance tests only read what it writes:

    uv run --no-project --python 3.12 \
        --with "mlx-lm @ git+https://github.com/ml-explore/mlx-lm@<REVISION>" \
        --with numpy \
        python generate_inkling2_loop_reference.py \
        --model-directory <the installed mlx-community/Inkling-2-Mini-4bit folder> \
        --revision <REVISION> \
        --play-text model_metrics_5000_tokens_romeo_and_juliet.txt \
        --output-directory .

The reference is mlx-lm pull request 2086 at the revision the fixture
records. Its fused Metal kernels are switched off for the run. With them on,
the reference rounds differently from its own unfused path (cosine 0.9989 to
0.9998 against itself over the 48 visits), which no other implementation can
reproduce; with them off, Astronomical's forward matches it step for step.
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.inkling2 import layers as reference_layers
from safetensors.numpy import save_file

SHORT_PROMPT = "Shall I compare thee to a summer's day?"
LONG_PROMPT_TOKEN_COUNT = 1300
PROMPT_CHUNK_TOKEN_COUNT = 1024
REPLY_TOKEN_COUNT = 24
CHAT_QUESTION = (
    "Who wrote the line \"Shall I compare thee to a summer's day?\" "
    "Answer in one sentence."
)
CHAT_REPLY_TOKEN_LIMIT = 96
TOP_LOGIT_COUNT = 5


def record_visit_inputs(model, token_ids):
    """Runs one whole-sequence forward and returns the block sum entering
    every visit, the final normed rows and the logits."""
    visit_inputs = []
    original_call = reference_layers.DecoderLayer.__call__

    def recording_call(layer, hidden_states, block_states, **keywords):
        visit_inputs.append(np.array(hidden_states.astype(mx.float32)))
        return original_call(layer, hidden_states, block_states, **keywords)

    inputs = mx.array([token_ids])
    reference_layers.DecoderLayer.__call__ = recording_call
    try:
        final_rows = model.model.language_model(inputs)
        mx.eval(final_rows)
    finally:
        reference_layers.DecoderLayer.__call__ = original_call
    logits = model(inputs)
    mx.eval(logits)
    return visit_inputs, np.array(final_rows.astype(mx.float32)), np.array(logits)


def greedy_reply(model, prompt_token_ids):
    """Reads the prompt in chunks into a cache, then decodes greedily."""
    cache = model.make_cache()
    logits = None
    for chunk_start in range(0, len(prompt_token_ids), PROMPT_CHUNK_TOKEN_COUNT):
        chunk = prompt_token_ids[chunk_start : chunk_start + PROMPT_CHUNK_TOKEN_COUNT]
        logits = model(mx.array([chunk]), cache=cache)
        mx.eval(logits)
    after_prompt = np.array(logits[0, -1])
    reply_token_ids = []
    next_logits = logits[0, -1]
    for _ in range(REPLY_TOKEN_COUNT):
        token_id = int(mx.argmax(next_logits).item())
        reply_token_ids.append(token_id)
        next_logits = model(mx.array([[token_id]]), cache=cache)[0, -1]
        mx.eval(next_logits)
    top_token_ids = np.argsort(-after_prompt)[:TOP_LOGIT_COUNT]
    return reply_token_ids, [
        {"token_id": int(token_id), "logit": float(after_prompt[token_id])}
        for token_id in top_token_ids
    ]


def greedy_chat_reply(model, tokenizer, prompt_token_ids):
    """Reads a chat prompt whole, then decodes greedily until the model ends
    its reply or the limit is reached."""
    cache = model.make_cache()
    next_logits = model(mx.array([prompt_token_ids]), cache=cache)[0, -1]
    mx.eval(next_logits)
    reply_token_ids = []
    for _ in range(CHAT_REPLY_TOKEN_LIMIT):
        token_id = int(mx.argmax(next_logits).item())
        reply_token_ids.append(token_id)
        if token_id == tokenizer.eos_token_id:
            break
        next_logits = model(mx.array([[token_id]]), cache=cache)[0, -1]
        mx.eval(next_logits)
    return reply_token_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-directory", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--play-text", required=True)
    parser.add_argument("--output-directory", required=True)
    arguments = parser.parse_args()

    reference_layers._use_kernels = lambda: False
    model, tokenizer = load(arguments.model_directory)

    short_token_ids = tokenizer.encode(SHORT_PROMPT, add_special_tokens=False)
    visit_inputs, final_rows, logits = record_visit_inputs(model, short_token_ids)
    # The last token's row has attended to every earlier token, so it is the
    # one row per visit that exercises the whole prompt.
    last_token_rows = np.stack(
        [visit_input[0, -1] for visit_input in visit_inputs] + [final_rows[0, -1]]
    )

    play_text = Path(arguments.play_text).read_text()
    long_token_ids = tokenizer.encode(play_text, add_special_tokens=False)[
        :LONG_PROMPT_TOKEN_COUNT
    ]
    reply_token_ids, top_logits_after_prompt = greedy_reply(model, long_token_ids)

    chat_messages = [{"role": "user", "content": CHAT_QUESTION}]
    chats = {}
    # The template's default effort, and the effort a thinking budget of
    # zero asks for.
    for chat_name, reasoning_effort in (("chat", None), ("chat_without_thinking", "none")):
        chat_prompt_token_ids = tokenizer.apply_chat_template(
            chat_messages, tokenize=True, reasoning_effort=reasoning_effort
        )
        chat_reply_token_ids = greedy_chat_reply(model, tokenizer, chat_prompt_token_ids)
        chats[chat_name] = {
            "question": CHAT_QUESTION,
            "prompt_token_ids": list(chat_prompt_token_ids),
            "reply_token_ids": chat_reply_token_ids,
            "reply_text": tokenizer.decode(chat_reply_token_ids),
        }

    output_directory = Path(arguments.output_directory)
    save_file(
        {"last_token_rows": last_token_rows.astype(np.float32)},
        str(output_directory / "inkling2_loop_reference_rows.safetensors"),
    )
    fixture = {
        "reference": "mlx-lm pull request 2086",
        "revision": arguments.revision,
        "mlx_version": mx.__version__,
        "device": str(mx.default_device()),
        "fused_kernels": False,
        "short_prompt": {
            "text": SHORT_PROMPT,
            "token_ids": short_token_ids,
            "greedy_token_ids": logits[0].argmax(-1).tolist(),
            "rows": "last_token_rows: the last token's block sum entering each "
            "visit in order, then its final normed row",
        },
        "long_prompt": {
            "source": Path(arguments.play_text).name,
            "prompt_chunk_token_count": PROMPT_CHUNK_TOKEN_COUNT,
            "token_ids": long_token_ids,
            "reply_token_ids": reply_token_ids,
            "top_logits_after_prompt": top_logits_after_prompt,
        },
        **chats,
    }
    (output_directory / "inkling2_loop_reference.json").write_text(
        json.dumps(fixture, separators=(",", ":")) + "\n"
    )
    print(
        f"wrote {last_token_rows.shape[0]} rows, "
        f"{len(long_token_ids)} prompt tokens and {len(reply_token_ids)} reply tokens"
    )


if __name__ == "__main__":
    main()
