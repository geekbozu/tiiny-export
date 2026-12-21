"""Run a NemoChonk text or image prompt on Tiiny Pocket."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from tiiny_example.common.logging import setup_logging
from tiiny_example.llm.nemochonk.model import NemoChonkModel


def main() -> None:
    parser = argparse.ArgumentParser(description="NemoChonk Nano text/vision/MTP demo")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--prompt", default="Introduce yourself in a few sentences.")
    parser.add_argument("--image-path")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--use-mtp", action="store_true")
    parser.add_argument("--output")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    setup_logging(args.log_level)
    image = Image.open(args.image_path) if args.image_path else None
    with NemoChonkModel(args.model_dir) as model:
        text, stats = model.generate(
            args.prompt,
            image=image,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            use_mtp=args.use_mtp,
        )
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)
    print(json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    main()
