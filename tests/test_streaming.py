"""SSE streaming path for the shared OpenAI-compatible example server."""

from __future__ import annotations

import http.client
import json
import sys
import threading
from http.server import HTTPServer
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tiiny_export" / "vendor" / "tiiny_example"))

from tiiny_example.common.openai_server import (  # noqa: E402
    _parse_tool_call_block,
    _ToolCallStreamParser,
    make_handler,
)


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
        return "".join(self._parts.get(value, "") for value in values)


class _FakeModel:
    tokenizer = _FakeTokenizer()
    _tokens = [1, 2, 3]

    def preprocess_messages(
        self,
        messages: list[dict[str, str]],
        *,
        tools: list[dict] | None = None,
        tool_call_format: str = "xml",
    ) -> torch.Tensor:
        del messages, tools, tool_call_format
        return torch.tensor([[1, 2, 3, 4]])

    def generate_messages(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 128,
        *,
        sampling: object | None = None,
        on_token: object | None = None,
        tools: list[dict] | None = None,
        tool_call_format: str = "xml",
    ) -> tuple[str, dict[str, float | int]]:
        del messages, sampling, tools, tool_call_format
        tokens = self._tokens[:max_new_tokens]
        if callable(on_token):
            for token in tokens:
                on_token(token)
        return self.tokenizer.decode(tokens, skip_special_tokens=True), {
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

_TOOL_SCHEMAS = {
    "get_weather": {
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
    }
}


def test_parse_xml_and_json_tool_call_blocks() -> None:
    xml = (
        "\n<function=get_weather>\n"
        "<parameter=city>\nParis\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n"
        "</function>\n"
    )
    name, arguments = _parse_tool_call_block(xml, _TOOL_SCHEMAS)
    assert name == "get_weather"
    assert json.loads(arguments) == {"city": "Paris", "days": 3}
    json_block = '{"name": "get_weather", "arguments": {"city": "Rome", "days": 1}}'
    name, arguments = _parse_tool_call_block(json_block, _TOOL_SCHEMAS)
    assert name == "get_weather"
    assert json.loads(arguments) == {"city": "Rome", "days": 1}


def test_stream_tool_parser_handles_split_tags_and_content() -> None:
    parser = _ToolCallStreamParser(_TOOL_SCHEMAS)
    pieces = [
        "Before <tool",
        "_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n",
        "</function>\n</tool_call> after",
    ]
    events = []
    for piece in pieces:
        events.extend(parser.feed(piece))
    events.extend(parser.finish())
    content = "".join(value for kind, value in events if kind == "content")
    calls = [value for kind, value in events if kind == "tool_call"]
    assert content == "Before  after"
    assert calls == [("get_weather", '{"city": "Paris"}')]


class _ToolFakeTokenizer(_FakeTokenizer):
    _tool_parts = {
        10: "<tool_call>\n",
        11: "<function=get_weather>\n",
        12: "<parameter=city>\nParis\n</parameter>\n",
        13: "</function>\n",
        14: "</tool_call>",
    }

    def convert_ids_to_tokens(self, tokens: list[int]) -> list[str]:
        return [str(int(token)) for token in tokens]

    def decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return "".join(self._tool_parts.get(int(token), "") for token in tokens)


class _ToolFakeModel(_FakeModel):
    tokenizer = _ToolFakeTokenizer()
    _tokens = [10, 11, 12, 13, 14]


def test_chat_completion_returns_tool_calls_and_streams_them() -> None:
    server, _, port = _serve_with(_ToolFakeModel())
    payload = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "weather?"}],
        "max_tokens": 5,
        "tools": [{"type": "function", "function": {"name": "get_weather"}}],
    }
    try:
        status, _, body = _post(port, payload)
        status2, _, body2 = _post(port, {**payload, "stream": True})
    finally:
        server.shutdown()
        server.server_close()
    assert status == 200
    result = json.loads(body)
    assert result["choices"][0]["finish_reason"] == "tool_calls"
    assert result["choices"][0]["message"]["content"] is None
    call = result["choices"][0]["message"]["tool_calls"][0]
    assert call["type"] == "function"
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}
    assert status2 == 200
    events = [json.loads(line[6:]) for line in body2.decode().splitlines() if line.startswith("data: {")]
    tool_chunks = [
        tool for event in events if event.get("choices")
        for tool in event["choices"][0].get("delta", {}).get("tool_calls", [])
    ]
    assert tool_chunks[0]["function"]["name"] == "get_weather"
    assert json.loads(tool_chunks[-1]["function"]["arguments"]) == {"city": "Paris"}
    assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"


def _serve_with(model: object, **handler_kwargs: object) -> tuple[HTTPServer, str, int]:
    server = HTTPServer(
        ("127.0.0.1", 0), make_handler(model, "test-model", **handler_kwargs)  # type: ignore[arg-type]
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, str(host), int(port)


class _ReasoningTokenizer(_FakeTokenizer):
    _parts = {** _FakeTokenizer._parts, 20: "Think", 21: "ing"}


class _ReasoningFakeModel(_FakeModel):
    tokenizer = _ReasoningTokenizer()
    context_length = 262144
    _all_tokens = [34, 20, 21, 35, 1, 2, 3]

    def preprocess_messages(self, messages, *, tools=None, tool_call_format="xml", reasoning_effort="high"):
        del messages, tools, tool_call_format, reasoning_effort
        return torch.tensor([[1, 2, 3, 4]])

    def generate_messages(
        self,
        messages,
        max_new_tokens=128,
        *,
        sampling=None,
        on_token=None,
        tools=None,
        tool_call_format="xml",
        reasoning_effort="high",
    ):
        del messages, sampling, tools, tool_call_format, reasoning_effort
        tokens = self._all_tokens[:max_new_tokens]
        if callable(on_token):
            for token in tokens:
                on_token(token)
        text = self.tokenizer.decode([1, 2, 3], skip_special_tokens=True)
        return text, {
            "prompt_tokens": 4,
            "generated_tokens": len(tokens),
            "reasoning_tokens": 2,
            "prefill_seconds": 0.01,
            "decode_seconds": 0.02,
            "prefill_tps": 400.0,
            "decode_tps": 150.0,
        }


def test_common_server_openai_reasoning_content() -> None:
    server, _, port = _serve_with(_ReasoningFakeModel(), reasoning_token_ids=(34, 35))
    payload = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 7,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    try:
        status, _, body = _post(port, payload)
        status2, _, body2 = _post(port, {**payload, "stream": False})
    finally:
        server.shutdown()
        server.server_close()
    assert status == 200
    events = [json.loads(line[6:]) for line in body.decode().splitlines() if line.startswith("data: {")]
    reasoning = "".join(
        event["choices"][0]["delta"].get("reasoning_content", "")
        for event in events
        if event.get("choices")
    )
    content = "".join(
        event["choices"][0]["delta"].get("content", "")
        for event in events
        if event.get("choices")
    )
    assert reasoning == "Thinking"
    assert content == "Hello!"
    assert events[-1]["usage"]["completion_tokens_details"]["reasoning_tokens"] == 2
    assert status2 == 200
    result = json.loads(body2)
    message = result["choices"][0]["message"]
    assert message["content"] == "Hello!"
    assert message["reasoning_content"] == "Thinking"
    assert result["usage"]["completion_tokens_details"]["reasoning_tokens"] == 2
