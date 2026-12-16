"""Minimal OpenAI-compatible HTTP example for the Nanbeige + DFlash2 package."""

from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from tiiny_example.common.sampling import SamplingParams
from tiiny_example.llm.nanbeige_dflash.model import DFlashModel


def make_handler(model: DFlashModel, model_name: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = "tiiny-nanbeige-dflash/1"

        def log_message(self, format: str, *args) -> None:
            return

        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": model_name, "object": "model"}]})
                return
            if self.path == "/health":
                self._send(200, {"status": "ok"})
                return
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                request = json.loads(self.rfile.read(length) or b"{}")
                messages = request.get("messages")
                if not isinstance(messages, list) or not messages:
                    raise ValueError("messages must be a non-empty list")
                if request.get("stream"):
                    raise ValueError("streaming is not supported by this example server")
                sampling = SamplingParams(
                    temperature=float(request.get("temperature", 0.0)),
                    top_p=float(request.get("top_p", 1.0)),
                    top_k=int(request.get("top_k", 0)),
                    repetition_penalty=float(request.get("repetition_penalty", 1.0)),
                    seed=request.get("seed"),
                )
                max_tokens = int(request.get("max_tokens", request.get("max_completion_tokens", 128)))
                prompt_ids = model.preprocess_messages(messages)
                if max_tokens < 1:
                    raise ValueError("max_tokens must be positive")
                start = time.perf_counter()
                # generate() wraps a single prompt string; call the full chat token path directly.
                ids = prompt_ids[0].tolist()
                text, stats = model.generate_messages(messages, max_tokens, sampling=sampling)
                elapsed = time.perf_counter() - start
                self._send(
                    200,
                    {
                        "id": f"chatcmpl-{int(time.time())}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": request.get("model", model_name),
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": int(len(ids)),
                            "completion_tokens": stats["generated_tokens"],
                            "total_tokens": int(len(ids)) + stats["generated_tokens"],
                        },
                        "tiiny_stats": {**stats, "wall_seconds": elapsed},
                    },
                )
            except Exception as error:  # noqa: BLE001 - example server reports request errors as JSON
                self._send(400, {"error": {"message": str(error), "type": "invalid_request_error"}})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI-compatible example server for Nanbeige DFlash2")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-name", default="nanbeige4.3-3b-dflash")
    args = parser.parse_args()
    server = None
    with DFlashModel(Path(args.model_dir)) as model:
        server = HTTPServer((args.host, args.port), make_handler(model, args.model_name))
        print(f"listening on http://{args.host}:{args.port} (model={args.model_name})", flush=True)
        try:
            server.serve_forever()
        finally:
            server.server_close()


if __name__ == "__main__":
    main()
