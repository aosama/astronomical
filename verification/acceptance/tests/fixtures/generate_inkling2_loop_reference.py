"""Writes the Inkling 2 Mini reference fixture (issue #2775).

Run it offline; the acceptance journey only reads what it writes:

    uv run --no-project --python 3.12 \\
        --with "mlx-lm @ git+https://github.com/ml-explore/mlx-lm@<REVISION>" \\
        python generate_inkling2_loop_reference.py \\
        --model-directory <the installed mlx-community/Inkling-2-Mini-4bit folder> \\
        --revision <REVISION> \\
        --play-text model_metrics_5000_tokens_romeo_and_juliet.txt \\
        --output-directory .

The reference is mlx-lm pull request 2086 at the revision the fixture
records. Its fused Metal kernels are switched off for the run: with them on
the reference rounds differently from its own unfused path, which is the
path Astronomical's forward follows.

TF32 is switched off for float32 products, as Astronomical's runtime does
since issue #2776: with it on, a multi-row float32 product misses float32 by
about one part in a thousand, and the replies part ways within a few tokens.
"""

import argparse
import json
import os
from pathlib import Path

# MLX reads the switch on every product; it must be set before the first one.
os.environ["MLX_ENABLE_TF32"] = "0"

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.inkling2 import layers as reference_layers

LONG_PROMPT_TOKEN_COUNT = 1300
PROMPT_CHUNK_TOKEN_COUNT = 1024
LONG_PROMPT_REPLY_TOKEN_COUNT = 24
CHAT_QUESTION = (
    "Who wrote the line \"Shall I compare thee to a summer's day?\" "
    "Answer in one sentence."
)
CHAT_REPLY_TOKEN_LIMIT = 96


def greedy_reply(model, prompt_token_ids, reply_token_limit, end_token_id=None):
    """Reads the prompt in chunks into a cache, then decodes greedily until
    the limit or the end token. Returns the reply and, for every reply
    token, how far its logit stood above the runner-up: a small gap is a
    near-tie that another correct implementation may round the other way."""
    cache = model.make_cache()
    next_logits = None
    for chunk_start in range(0, len(prompt_token_ids), PROMPT_CHUNK_TOKEN_COUNT):
        chunk = prompt_token_ids[chunk_start : chunk_start + PROMPT_CHUNK_TOKEN_COUNT]
        next_logits = model(mx.array([chunk]), cache=cache)[0, -1]
        mx.eval(next_logits)
    reply_token_ids = []
    top_two_logit_gaps = []
    for _ in range(reply_token_limit):
        top_two = mx.sort(next_logits.astype(mx.float32))[-2:]
        top_two_logit_gaps.append(round(float((top_two[1] - top_two[0]).item()), 6))
        token_id = int(mx.argmax(next_logits).item())
        reply_token_ids.append(token_id)
        if token_id == end_token_id:
            break
        next_logits = model(mx.array([[token_id]]), cache=cache)[0, -1]
        mx.eval(next_logits)
    return reply_token_ids, top_two_logit_gaps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-directory", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--play-text", required=True)
    parser.add_argument("--output-directory", required=True)
    arguments = parser.parse_args()

    reference_layers._use_kernels = lambda: False
    model, tokenizer = load(arguments.model_directory)

    play_text = Path(arguments.play_text).read_text()
    long_token_ids = tokenizer.encode(play_text, add_special_tokens=False)[
        :LONG_PROMPT_TOKEN_COUNT
    ]
    # A thinking budget of zero asks the template for effort "none".
    chat_prompt_token_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": CHAT_QUESTION}],
        tokenize=True,
        reasoning_effort="none",
    )
    chat_reply_token_ids, chat_reply_logit_gaps = greedy_reply(
        model, chat_prompt_token_ids, CHAT_REPLY_TOKEN_LIMIT, tokenizer.eos_token_id
    )
    long_reply_token_ids, long_reply_logit_gaps = greedy_reply(
        model, long_token_ids, LONG_PROMPT_REPLY_TOKEN_COUNT
    )
    fixture = {
        "reference": "mlx-lm pull request 2086",
        "revision": arguments.revision,
        "mlx_version": mx.__version__,
        "device": str(mx.default_device()),
        "fused_kernels": False,
        "tf32": False,
        "long_prompt": {
            "source": Path(arguments.play_text).name,
            "prompt_chunk_token_count": PROMPT_CHUNK_TOKEN_COUNT,
            "token_ids": long_token_ids,
            "reply_token_ids": long_reply_token_ids,
            "reply_top_two_logit_gaps": long_reply_logit_gaps,
        },
        "chat_without_thinking": {
            "question": CHAT_QUESTION,
            "reply_token_ids": chat_reply_token_ids,
            "reply_top_two_logit_gaps": chat_reply_logit_gaps,
            "reply_text": tokenizer.decode(chat_reply_token_ids),
        },
    }
    output_path = Path(arguments.output_directory) / "inkling2_loop_reference.json"
    output_path.write_text(json.dumps(fixture, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
