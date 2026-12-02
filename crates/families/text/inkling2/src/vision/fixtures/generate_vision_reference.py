"""Writes the Inkling 2 vision tower reference (issue #2775).

Run it offline; the GPU contract `vision_tower_reference_tests` only reads
what it writes:

    MLX_ENABLE_TF32=0 PYTHONPATH=<mlx-lm checkout at REVISION> \\
        python generate_vision_reference.py \\
        --model-directory <the installed mlx-community/Inkling-2-Mini-4bit folder> \\
        --revision <REVISION> \\
        --output-directory .

The reference is mlx-lm pull request 2086 at the revision the fixture
records: its own image processor reads the picture and its vision tower
turns it into rows. Its rotation frequencies are replaced by the correctly
rounded table, `1 / theta^(k/d)` in double precision rounded once to
float32: the reference computes them with MLX's GPU `pow`, which rounds
two of the sixteen a bit off in the Python wheel's precompiled kernels and
correctly in Astronomical's JIT-compiled ones, and that one bit spreads
through 23 layers. Every other step is the reference's own. The picture is
drawn here, not downloaded: 97 by 61
pixels, so its regions overhang both edges and padding is read, with a
band of partial transparency so the checkerboard blend is read too.
"""

import argparse
import json
import os
from pathlib import Path

# MLX reads the switch on every product; it must be set before the first one.
os.environ["MLX_ENABLE_TF32"] = "0"

import mlx.core as mx
import numpy as np
from PIL import Image
from mlx_lm import load
from mlx_lm.models.inkling2.processor import Processor

PICTURE_WIDTH = 97
PICTURE_HEIGHT = 61


def drawn_picture() -> Image.Image:
    """Diagonal colour ramps, a bright square, and a translucent band."""
    y, x = np.mgrid[:PICTURE_HEIGHT, :PICTURE_WIDTH]
    red = (x * 255 // (PICTURE_WIDTH - 1)).astype(np.uint8)
    green = (y * 255 // (PICTURE_HEIGHT - 1)).astype(np.uint8)
    blue = ((x + y) * 7 % 256).astype(np.uint8)
    alpha = np.full_like(red, 255)
    red[10:30, 50:80] = 250
    green[10:30, 50:80] = 240
    alpha[:, 20:36] = (x[:, 20:36] * 9 % 256).astype(np.uint8)
    return Image.fromarray(np.stack([red, green, blue, alpha], axis=-1), "RGBA")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-directory", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output-directory", required=True)
    arguments = parser.parse_args()

    output_directory = Path(arguments.output_directory)
    picture_path = output_directory / "vision_reference_picture.png"
    drawn_picture().save(picture_path)

    model, _ = load(arguments.model_directory)
    vision_args = model.model.vision_tower.args
    axis_dimension = vision_args.head_dim // 2
    model.model.vision_tower.rotary_emb._inv_freq = mx.array(
        (
            1.0 / vision_args.rope_theta ** (np.arange(0, axis_dimension, 2) / axis_dimension)
        ).astype(np.float32)
    )
    config = json.loads((Path(arguments.model_directory) / "config.json").read_text())
    processor = Processor.from_config(config)
    pixel_values, region_count = processor.preprocess_image(
        processor.load_image(str(picture_path))
    )
    rows = model.model.vision_tower(pixel_values)
    mx.eval(rows)
    fixture = {
        "reference": "mlx-lm pull request 2086",
        "revision": arguments.revision,
        "mlx_version": mx.__version__,
        "tf32": False,
        "rotation_frequencies": "rounded once from double precision",
        "picture": picture_path.name,
        "region_count": region_count,
        "row_width": rows.shape[1],
        "row_dtype": str(rows.dtype),
        "row_bits": rows.view(mx.uint16).flatten().tolist(),
    }
    (output_directory / "vision_reference.json").write_text(
        json.dumps(fixture, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
