"""Writes the Inkling 2 Mini reference fixture (issue #2775).

Run it offline; the acceptance journey only reads what it writes:

    uv run --no-project --python 3.12 \\
        --with "mlx-lm @ git+https://github.com/ml-explore/mlx-lm@<REVISION>" \\
        python generate_inkling2_loop_reference.py \\
        --model-directory <the installed mlx-community/Inkling-2-Mini-4bit folder> \\
        --revision <REVISION> \\
        --play-text model_metrics_5000_tokens_romeo_and_juliet.txt \\
        --picture inkling2_picture.png \\
        --output-directory .

The reference is mlx-lm pull request 2086 at the revision the fixture
records. Its fused Metal kernels are switched off for the run: with them on
the reference rounds differently from its own unfused path, which is the
path Astronomical's forward follows.

The picture question is read by the reference's own processor and vision
tower, with the tower's rotation frequencies replaced by the correctly
rounded table (see the vision tower's reference generator in the inkling2
crate for why), and the picture's rows spliced in as the reference does.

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
import numpy as np
from mlx_lm import load
from mlx_lm.models.inkling2 import layers as reference_layers
from mlx_lm.models.inkling2.processor import Processor

LONG_PROMPT_TOKEN_COUNT = 1300
PROMPT_CHUNK_TOKEN_COUNT = 1024
LONG_PROMPT_REPLY_TOKEN_COUNT = 24
CHAT_QUESTION = (
    "Who wrote the line \"Shall I compare thee to a summer's day?\" "
    "Answer in one sentence."
)
CHAT_REPLY_TOKEN_LIMIT = 96
PICTURE_QUESTION = "Which colours fill this picture? Answer in one sentence."


def greedy_reply(
    model, prompt_token_ids, reply_token_limit, end_token_id=None, pixel_values=None
):
    """Reads the prompt in chunks into a cache, then decodes greedily until
    the limit or the end token. Returns the reply and, for every reply
    token, how far its logit stood above the runner-up: a small gap is a
    near-tie that another correct implementation may round the other way."""
    cache = model.make_cache()
    next_logits = None
    for chunk_start in range(0, len(prompt_token_ids), PROMPT_CHUNK_TOKEN_COUNT):
        chunk = prompt_token_ids[chunk_start : chunk_start + PROMPT_CHUNK_TOKEN_COUNT]
        chunk_inputs = mx.array([chunk])
        if pixel_values is not None:
            # A picture prompt is shorter than one chunk, so its rows all
            # splice into the first.
            assert len(prompt_token_ids) <= PROMPT_CHUNK_TOKEN_COUNT
            embeddings = model.embed_inputs(chunk_inputs, pixel_values=pixel_values)
            next_logits = model(chunk_inputs, cache=cache, input_embeddings=embeddings)[0, -1]
        else:
            next_logits = model(chunk_inputs, cache=cache)[0, -1]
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


def picture_question_entry(model, tokenizer, arguments):
    """The greedy reply to a question about the picture, its pictures read
    by the reference's processor and tower."""
    vision_args = model.model.vision_tower.args
    axis_dimension = vision_args.head_dim // 2
    model.model.vision_tower.rotary_emb._inv_freq = mx.array(
        (
            1.0 / vision_args.rope_theta ** (np.arange(0, axis_dimension, 2) / axis_dimension)
        ).astype(np.float32)
    )
    config = json.loads((Path(arguments.model_directory) / "config.json").read_text())
    processor = Processor.from_config(config)
    rendered_prompt = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": PICTURE_QUESTION}],
            }
        ],
        tokenize=False,
        reasoning_effort="none",
    )
    expanded_prompt, media = processor(
        rendered_prompt, images=[processor.load_image(arguments.picture)]
    )
    prompt_token_ids = tokenizer.encode(expanded_prompt, add_special_tokens=False)
    reply_token_ids, reply_logit_gaps = greedy_reply(
        model,
        prompt_token_ids,
        CHAT_REPLY_TOKEN_LIMIT,
        tokenizer.eos_token_id,
        pixel_values=media["pixel_values"],
    )
    return {
        "question": PICTURE_QUESTION,
        "picture": Path(arguments.picture).name,
        "prompt_token_ids": prompt_token_ids,
        "reply_token_ids": reply_token_ids,
        "reply_top_two_logit_gaps": reply_logit_gaps,
        "reply_text": tokenizer.decode(reply_token_ids),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-directory", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--play-text", required=True)
    parser.add_argument("--picture", required=True)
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
    picture_entry = picture_question_entry(model, tokenizer, arguments)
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
        "picture_question": picture_entry,
    }
    output_path = Path(arguments.output_directory) / "inkling2_loop_reference.json"
    output_path.write_text(json.dumps(fixture, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
