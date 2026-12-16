"""Run Nanbeige + DFlash2 packages: python -m tiiny_example.llm.nanbeige_dflash.demo."""

from __future__ import annotations

import argparse
from pathlib import Path

from tiiny_example.common.logging import get_logger, setup_logging
from tiiny_example.common.sampling import SamplingParams
from tiiny_example.llm.nanbeige_dflash.model import DFlashModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Greedy speculative generation with DFlash2 draft graphs")
    parser.add_argument("--model-dir", required=True, help="Path to the exported runtime package directory")
    parser.add_argument("--prompt", default="Briefly introduce yourself.", help="Input text prompt")
    parser.add_argument("--output", default=None, help="Optional output file path to write the generated text")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Maximum number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy; >0 enables sampling")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling probability")
    parser.add_argument("--top-k", type=int, default=0, help="Top-k sampling (0 disables)")
    parser.add_argument("--repetition-penalty", type=float, default=1.0, help="HF-style repetition penalty")
    parser.add_argument("--seed", type=int, default=None, help="Sampling RNG seed")
    parser.add_argument(
        "--log-level",
        default="INFO",
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity",
    )
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    setup_logging(args.log_level)
    logger = get_logger(__name__)
    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
    )
    with DFlashModel(args.model_dir) as model:
        response, stats = model.generate(args.prompt, max_new_tokens=args.max_new_tokens, sampling=sampling)
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(response, encoding="utf-8")
        logger.info("Saved output to %s", output_path)
    else:
        print(response)
    logger.info(
        "Stats: prompt_tokens=%d generated_tokens=%d prefill=%.2fs (%.2f tok/s) decode=%.2fs (%.2f tok/s) "
        "verify_steps=%d mean_accept=%.2f total=%.2fs",
        stats["prompt_tokens"],
        stats["generated_tokens"],
        stats["prefill_seconds"],
        stats["prefill_tps"],
        stats["decode_seconds"],
        stats["decode_tps"],
        stats["verify_steps"],
        stats["mean_accept"],
        stats["total_seconds"],
    )


if __name__ == "__main__":
    main()
