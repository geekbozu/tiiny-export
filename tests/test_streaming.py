"""SSE streaming path for the Nanbeige DFlash example server."""

from __future__ import annotations

import http.client
import json
import sys
import threading
from http.server import HTTPServer
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tiiny_export" / "vendor" / "tiiny_example"))

from tiiny_example.llm.nanbeige_dflash.serve import make_handler  # noqa: E402


class _FakeTokenizer:
    _parts = {1: "Hel", 2: "lo", 3: "!", 4: "🇫"}
    _bytes = {4: "<0xF0>", 5: "<0x9F>", 6: "<0x87>", 7: "<0xAB>"}

    def convert_ids_to_tokens(self, tokens: list[int]) -> list[str]:
        return [self._bytes.get(int(token), str(token)) for token in tokens]

    def decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        values = [int(token) for token in tokens]
        if values[-4:] == [4, 5, 6, 7]:
            return "🇫"
        return "".join(self._parts.get(value, "") for value in values if value in (1, 2, 3))


class _FakeModel:
    tokenizer = _FakeTokenizer()
    _tokens = [1, 2, 3]

    def preprocess_messages(self, messages: list[dict[str, str]]) -> torch.Tensor:
        del messages
        return torch.tensor([[1, 2, 3, 4]])

    def generate_messages(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 128,
        *,
        sampling: object | None = None,
        on_token: object | None = None,
    ) -> tuple[str, dict[str, float | int]]:
        del messages, sampling
        tokens = self._tokens[:max_new_tokens]
        if callable(on_token):
            for token in tokens:
                on_token(token)
        return "Hello!", {
            "prompt_tokens": 4,
            "generated_tokens": len(tokens),
            "prefill_seconds": 0.01,
            "decode_seconds": 0.02,
            "prefill_tps": 400.0,
            "decode_tps": 150.0,
            "verify_steps": 1,
            "accepted_drafts": len(tokens) - 1,
            "mean_accept": float(len(tokens) - 1),
            "total_seconds": 0.03,
        }


def _post(port: int, payload: dict) -> tuple[int, str, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps(payload),
            headers={"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        return response.status, str(response.getheader("Content-Type")), response.read()
    finally:
        conn.close()


def _serve() -> tuple[HTTPServer, str, int]:
    server = HTTPServer(("127.0.0.1", 0), make_handler(_FakeModel(), "test-model"))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, str(host), int(port)


def test_chat_completion_streams_sse_deltas_and_usage() -> None:
    server, _, port = _serve()
    try:
        status, content_type, body = _post(
            port,
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 3,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
    finally:
        server.shutdown()
        server.server_close()
    assert status == 200
    assert content_type.startswith("text/event-stream")
    text = body.decode("utf-8")
    assert text.rstrip().endswith("data: [DONE]")
    events = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]
    assert events[0]["choices"][0]["delta"] == {"role": "assistant"}
    deltas = [event["choices"][0]["delta"]["content"] for event in events[1:-2]]
    assert deltas == ["Hel", "lo", "!"]
    assert events[-1]["choices"] == []
    assert events[-1]["usage"] == {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}
    assert events[-2]["choices"][0]["finish_reason"] == "stop"
    assert events[-2]["tiiny_stats"]["generated_tokens"] == 3


def test_chat_completion_non_stream_still_returns_json() -> None:
    server, _, port = _serve()
    try:
        status, content_type, body = _post(
            port,
            {"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 3},
        )
    finally:
        server.shutdown()
        server.server_close()
    assert status == 200
    assert content_type.startswith("application/json")
    payload = json.loads(body)
    assert payload["choices"][0]["message"]["content"] == "Hello!"
    assert payload["usage"]["total_tokens"] == 7

def test_stream_holds_back_incomplete_utf8_replacement_char() -> None:
    model = _FakeModel()
    model._tokens = [4, 5, 6, 7]
    server = HTTPServer(("127.0.0.1", 0), make_handler(model, "test-model"))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        status, _, body = _post(
            port,
            {"model": "test-model", "messages": [{"role": "user", "content": "hi"}],
             "max_tokens": 4, "stream": True},
        )
    finally:
        server.shutdown()
        server.server_close()
    assert status == 200
    events = [json.loads(line[6:]) for line in body.decode().splitlines() if line.startswith("data: {")]
    deltas = [event["choices"][0]["delta"]["content"] for event in events[1:-1]]
    assert "".join(deltas) == "🇫"
    assert "\ufffd" not in "".join(deltas)
