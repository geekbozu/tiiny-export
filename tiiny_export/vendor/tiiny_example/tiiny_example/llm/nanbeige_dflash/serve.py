"""Minimal OpenAI-compatible HTTP example for the Nanbeige + DFlash2 package."""

from __future__ import annotations

import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from tiiny_example.common.sampling import SamplingParams
from tiiny_example.llm.nanbeige_dflash.model import DFlashModel


_BYTE_TOKEN_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


class _IncrementalDecoder:
    """Decode token IDs incrementally while holding incomplete UTF-8 byte tokens."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self._committed: list[int] = []
        self._pending: list[int] = []
        self._pending_bytes = bytearray()
        self._emitted = ""

    def _byte_token(self, token: int) -> int | None:
        convert = getattr(self.tokenizer, "convert_ids_to_tokens", None)
        if convert is None:
            return None
        try:
            piece = convert([int(token)])[0]
        except Exception:  # noqa: BLE001 - tokenizer-specific API
            return None
        match = _BYTE_TOKEN_RE.match(piece) if isinstance(piece, str) else None
        return int(match.group(1), 16) if match else None

    def _emit(self) -> str:
        text = self.tokenizer.decode(self._committed, skip_special_tokens=True)
        if text.startswith(self._emitted):
            delta = text[len(self._emitted):]
        else:
            delta = text[len(self._emitted):] if len(text) > len(self._emitted) else ""
        self._emitted = text
        return delta

    def _commit_pending(self) -> None:
        self._committed.extend(self._pending)
        self._pending.clear()
        self._pending_bytes.clear()

    def feed(self, token: int) -> str:
        byte = self._byte_token(token)
        if byte is not None:
            self._pending.append(int(token))
            self._pending_bytes.append(byte)
            try:
                self._pending_bytes.decode("utf-8")
            except UnicodeDecodeError as error:
                if error.reason == "unexpected end of data":
                    return ""
            self._commit_pending()
            return self._emit()
        if self._pending:
            self._commit_pending()
        self._committed.append(int(token))
        return self._emit()

    def finish(self) -> str:
        if self._pending:
            self._commit_pending()
            return self._emit()
        return ""

def _sse_bytes(payload: dict[str, Any]) -> bytes:
    return b"data: " + json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n\n"


def make_handler(model: DFlashModel, model_name: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "tiiny-nanbeige-dflash/1"

        def log_message(self, format: str, *args) -> None:
            return

        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def _start_sse(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def _write_chunk(self, data: bytes) -> None:
            self.wfile.write(f"{len(data):X}\r\n".encode("ascii") + data + b"\r\n")
            self.wfile.flush()

        def _write_sse(self, payload: dict[str, Any]) -> None:
            self._write_chunk(_sse_bytes(payload))

        def _finish_sse(self) -> None:
            self._write_chunk(b"data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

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
            streaming = False
            try:
                length = int(self.headers.get("Content-Length", "0"))
                request = json.loads(self.rfile.read(length) or b"{}")
                messages = request.get("messages")
                if not isinstance(messages, list) or not messages:
                    raise ValueError("messages must be a non-empty list")
                sampling = SamplingParams(
                    temperature=float(request.get("temperature", 0.0)),
                    top_p=float(request.get("top_p", 1.0)),
                    top_k=int(request.get("top_k", 0)),
                    repetition_penalty=float(request.get("repetition_penalty", 1.0)),
                    seed=request.get("seed"),
                )
                max_tokens = int(request.get("max_tokens", request.get("max_completion_tokens", 128)))
                if max_tokens < 1:
                    raise ValueError("max_tokens must be positive")
                request_model = request.get("model", model_name)
                if request.get("stream"):
                    streaming = True
                    self._start_sse()
                    completion_id = f"chatcmpl-{int(time.time())}"
                    created = int(time.time())
                    self._write_sse({
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": request_model,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    })
                    decoder = _IncrementalDecoder(model.tokenizer)

                    def content_chunk(delta: str) -> dict[str, Any]:
                        return {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": request_model,
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                        }

                    def on_token(token: int) -> None:
                        delta = decoder.feed(token)
                        if delta:
                            self._write_sse(content_chunk(delta))

                    start = time.perf_counter()
                    try:
                        text, stats = model.generate_messages(
                            messages, max_tokens, sampling=sampling, on_token=on_token
                        )
                    except (BrokenPipeError, ConnectionResetError):
                        self.close_connection = True
                        return
                    tail = decoder.finish()
                    if tail:
                        self._write_sse(content_chunk(tail))
                    elapsed = time.perf_counter() - start
                    self._write_sse({
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": request_model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "tiiny_stats": {**stats, "wall_seconds": elapsed},
                    })
                    stream_options = request.get("stream_options")
                    if isinstance(stream_options, dict) and stream_options.get("include_usage"):
                        prompt_tokens = int(stats["prompt_tokens"])
                        completion_tokens = int(stats["generated_tokens"])
                        self._write_sse({
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": request_model,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens,
                            },
                        })
                    self._finish_sse()
                    return

                prompt_ids = model.preprocess_messages(messages)
                ids = prompt_ids[0].tolist()
                start = time.perf_counter()
                text, stats = model.generate_messages(messages, max_tokens, sampling=sampling)
                elapsed = time.perf_counter() - start
                self._send(
                    200,
                    {
                        "id": f"chatcmpl-{int(time.time())}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": request_model,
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
                if streaming:
                    try:
                        self._write_sse({"error": {"message": str(error), "type": "invalid_request_error"}})
                        self._finish_sse()
                    except OSError:
                        pass
                    return
                self._send(400, {"error": {"message": str(error), "type": "invalid_request_error"}})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI-compatible example server for Nanbeige DFlash2")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-name", default="nanbeige4.3-3b-dflash")
    args = parser.parse_args()
    with DFlashModel(Path(args.model_dir)) as model:
        server = HTTPServer((args.host, args.port), make_handler(model, args.model_name))
        print(f"listening on http://{args.host}:{args.port} (model={args.model_name})", flush=True)
        try:
            server.serve_forever()
        finally:
            server.server_close()


if __name__ == "__main__":
    main()
