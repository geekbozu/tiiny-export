"""OpenAI-compatible server adapter for the NemoChonk package."""

from __future__ import annotations

import argparse
from pathlib import Path

from tiiny_example.common.openai_server import make_handler as _make_handler
from tiiny_example.common.openai_server import serve_model
from tiiny_example.llm.nemochonk.model import NemoChonkModel


_HANDLER_KWARGS = {
    "default_temperature": 1.0,
    "default_min_p": 0.005,
    "reasoning_token_ids": (34, 35),
    "default_reasoning_effort": "high",
    "http_server_version": "tiiny-nemochonk/1",
    "default_max_tokens": 16384,
}


def make_handler(model: NemoChonkModel, model_name: str):
    return _make_handler(model, model_name, **_HANDLER_KWARGS)


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI-compatible server for NemoChonk")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-name", default="nemochonk-nano-95b-a7b")
    args = parser.parse_args()
    with NemoChonkModel(Path(args.model_dir)) as model:
        serve_model(
            model,
            args.model_name,
            host=args.host,
            port=args.port,
            prepare=lambda m: m._ensure_llm_weights(),
            **_HANDLER_KWARGS,
        )


if __name__ == "__main__":
    main()
