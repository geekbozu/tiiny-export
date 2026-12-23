"""Shared OpenAI-compatible HTTP server for tiiny_example model packages."""

from __future__ import annotations

import json
import re
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from tiiny_example.common.sampling import SamplingParams


_BYTE_TOKEN_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")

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


def _tool_call_schemas(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    schemas: dict[str, dict[str, Any]] = {}
    for tool in tools or ():
        if not isinstance(tool, dict):
            continue
        function = tool.get("function") if tool.get("type") == "function" else tool
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if isinstance(name, str):
            parameters = function.get("parameters")
            schemas[name] = parameters if isinstance(parameters, dict) else {}
    return schemas


def _coerce_parameter(raw: str, schema: Any) -> Any:
    if isinstance(schema, dict):
        type_name = schema.get("type")
        if isinstance(type_name, list):
            type_name = next((value for value in type_name if value != "null"), None)
        if type_name == "string":
            return raw
        if type_name in ("integer", "number", "boolean", "object", "array", "null"):
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return raw
    try:
        value = json.loads(raw)
        if not isinstance(value, str):
            return value
    except json.JSONDecodeError:
        pass
    return raw


def _parse_tool_call_block(
    block: str, schemas: dict[str, dict[str, Any]]
) -> tuple[str, str] | None:
    stripped = block.strip()
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            function = data.get("function") if isinstance(data.get("function"), dict) else data
            name = function.get("name") if isinstance(function, dict) else None
            if isinstance(name, str):
                arguments = function.get("arguments", data.get("arguments", {}))
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        pass
                arguments_str = arguments if isinstance(arguments, str) else json.dumps(
                    arguments, ensure_ascii=False
                )
                return name, arguments_str

    function_match = re.search(r"<function\s*=\s*([^\s>]+)\s*>", block)
    if function_match is None:
        return None
    name = function_match.group(1).strip().strip("\"'")
    body = block[function_match.end():]
    end = body.find("</function>")
    if end != -1:
        body = body[:end]
    parameters_schema = schemas.get(name, {})
    properties = parameters_schema.get("properties") if isinstance(parameters_schema, dict) else {}
    properties = properties if isinstance(properties, dict) else {}
    arguments_map: dict[str, Any] = {}
    for match in re.finditer(r"<parameter\s*=\s*([^\s>]+)\s*>(.*?)</parameter>", body, re.S):
        key = match.group(1).strip().strip("\"'")
        raw = match.group(2).strip()
        arguments_map[key] = _coerce_parameter(raw, properties.get(key))
    return name, json.dumps(arguments_map, ensure_ascii=False)


class _ToolCallStreamParser:
    """Split decoded text into content and parsed <tool_call> blocks."""

    def __init__(self, schemas: dict[str, dict[str, Any]]) -> None:
        self.schemas = schemas
        self.buffer = ""
        self.in_tool_call = False

    def _emit_tool_call(self, block: str) -> list[tuple[str, Any]]:
        parsed = _parse_tool_call_block(block, self.schemas)
        if parsed is None:
            return [("content", f"<tool_call>{block}</tool_call>")]
        return [("tool_call", parsed)]

    def feed(self, text: str) -> list[tuple[str, Any]]:
        events: list[tuple[str, Any]] = []
        self.buffer += text
        while self.buffer:
            if not self.in_tool_call:
                index = self.buffer.find("<tool_call>")
                if index == -1:
                    keep = 0
                    for length in range(min(len(self.buffer), len("<tool_call>") - 1), 0, -1):
                        if "<tool_call>".startswith(self.buffer[-length:]):
                            keep = length
                            break
                    if len(self.buffer) > keep:
                        end = len(self.buffer) - keep if keep else len(self.buffer)
                        events.append(("content", self.buffer[:end]))
                    self.buffer = self.buffer[-keep:] if keep else ""
                    break
                if index > 0:
                    events.append(("content", self.buffer[:index]))
                self.buffer = self.buffer[index + len("<tool_call>"):]
                self.in_tool_call = True
            else:
                end = self.buffer.find("</tool_call>")
                if end == -1:
                    break
                block = self.buffer[:end]
                self.buffer = self.buffer[end + len("</tool_call>"):]
                self.in_tool_call = False
                events.extend(self._emit_tool_call(block))
        return events

    def finish(self) -> list[tuple[str, Any]]:
        events: list[tuple[str, Any]] = []
        if self.in_tool_call:
            events.append(("content", f"<tool_call>{self.buffer}"))
            self.in_tool_call = False
            self.buffer = ""
        elif self.buffer:
            events.append(("content", self.buffer))
            self.buffer = ""
        return events


def _split_tool_calls(
    text: str, schemas: dict[str, dict[str, Any]]
) -> tuple[str, list[tuple[str, str]]]:
    parser = _ToolCallStreamParser(schemas)
    events = parser.feed(text) + parser.finish()
    content_parts: list[str] = []
    tool_calls: list[tuple[str, str]] = []
    for kind, value in events:
        if kind == "content":
            content_parts.append(value)
        else:
            tool_calls.append(value)
    return "".join(content_parts), tool_calls


def _sse_bytes(payload: dict[str, Any]) -> bytes:
    return b"data: " + json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n\n"


def _request_tools(request: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, str]:
    tools = request.get("tools")
    if tools is not None and not isinstance(tools, list):
        raise ValueError("tools must be a list")
    tool_choice = request.get("tool_choice")
    if tool_choice == "none":
        tools = None
    elif isinstance(tool_choice, dict):
        function = tool_choice.get("function") if isinstance(tool_choice.get("function"), dict) else {}
        name = function.get("name")
        if isinstance(name, str) and isinstance(tools, list):
            tools = [
                tool
                for tool in tools
                if isinstance(tool, dict)
                and isinstance(tool.get("function"), dict)
                and tool["function"].get("name") == name
            ]
    tool_call_format = str(request.get("tool_call_format", "xml"))
    if tool_call_format not in ("xml", "json"):
        raise ValueError("tool_call_format must be 'xml' or 'json'")
    return tools, tool_call_format


def make_handler(
    model: Any,
    model_name: str,
    *,
    default_temperature: float = 0.0,
    default_min_p: float = 0.0,
    reasoning_token_ids: tuple[int, int] | None = None,
    default_reasoning_effort: str = "high",
    http_server_version: str = "tiiny-example/1",
    context_length: int | None = None,
    default_max_tokens: int = 128,
):
    n_ctx = context_length if context_length is not None else getattr(model, "context_length", None)
    reasoning_enabled = reasoning_token_ids is not None
    think_open, think_close = reasoning_token_ids if reasoning_token_ids is not None else (None, None)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = http_server_version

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
            if self.path == "/props" and n_ctx is not None:
                self._send(200, {"default_generation_settings": {"n_ctx": int(n_ctx)}})
                return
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
                reasoning_effort: str | None = None
                if reasoning_enabled:
                    reasoning = request.get("reasoning") if isinstance(request.get("reasoning"), dict) else {}
                    reasoning_effort = str(
                        request.get("reasoning_effort", reasoning.get("effort", default_reasoning_effort))
                    )
                sampling = SamplingParams(
                    temperature=float(request.get("temperature", default_temperature)),
                    top_p=float(request.get("top_p", 1.0)),
                    top_k=int(request.get("top_k", 0)),
                    repetition_penalty=float(request.get("repetition_penalty", 1.0)),
                    seed=request.get("seed"),
                    min_p=float(request.get("min_p", default_min_p)),
                )
                max_tokens = int(
                    request.get("max_tokens", request.get("max_completion_tokens", default_max_tokens))
                )
                if max_tokens < 1:
                    raise ValueError("max_tokens must be positive")
                request_model = request.get("model", model_name)
                tools, tool_call_format = _request_tools(request)
                schemas = _tool_call_schemas(tools)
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
                    parser = _ToolCallStreamParser(schemas)
                    tool_call_count = 0

                    def content_chunk(delta: str) -> dict[str, Any]:
                        return {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": request_model,
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                        }

                    def reasoning_chunk(delta: str) -> dict[str, Any]:
                        return {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": request_model,
                            "choices": [
                                {"index": 0, "delta": {"reasoning_content": delta}, "finish_reason": None}
                            ],
                        }

                    reasoning_decoder = _IncrementalDecoder(model.tokenizer)
                    in_think = [False]

                    def emit_reasoning(delta: str) -> None:
                        if reasoning_enabled and delta:
                            self._write_sse(reasoning_chunk(delta))

                    def emit_events(events: list[tuple[str, Any]]) -> None:
                        nonlocal tool_call_count
                        for kind, value in events:
                            if kind == "content":
                                if value:
                                    self._write_sse(content_chunk(value))
                                continue
                            name, arguments = value
                            index = tool_call_count
                            tool_call_count += 1
                            call_id = f"call_{uuid.uuid4().hex[:24]}"
                            self._write_sse({
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": request_model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [{
                                            "index": index,
                                            "id": call_id,
                                            "type": "function",
                                            "function": {"name": name, "arguments": ""},
                                        }]
                                    },
                                    "finish_reason": None,
                                }],
                            })
                            if arguments:
                                self._write_sse({
                                    "id": completion_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": request_model,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [{
                                                "index": index,
                                                "function": {"arguments": arguments},
                                            }]
                                        },
                                        "finish_reason": None,
                                    }],
                                })

                    def on_token(token: int) -> None:
                        if reasoning_enabled:
                            if token == think_open:
                                in_think[0] = True
                                return
                            if token == think_close:
                                in_think[0] = False
                                emit_reasoning(reasoning_decoder.finish())
                                return
                            if in_think[0]:
                                emit_reasoning(reasoning_decoder.feed(token))
                                return
                        delta = decoder.feed(token)
                        if delta:
                            emit_events(parser.feed(delta))

                    start = time.perf_counter()
                    try:
                        text, stats = model.generate_messages(
                            messages,
                            max_tokens,
                            sampling=sampling,
                            on_token=on_token,
                            tools=tools,
                            tool_call_format=tool_call_format,
                            **({"reasoning_effort": reasoning_effort} if reasoning_enabled else {}),
                        )
                    except (BrokenPipeError, ConnectionResetError):
                        self.close_connection = True
                        return
                    if reasoning_enabled:
                        emit_reasoning(reasoning_decoder.finish())
                    tail = decoder.finish()
                    if tail:
                        emit_events(parser.feed(tail))
                    emit_events(parser.finish())
                    elapsed = time.perf_counter() - start
                    self._write_sse({
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": request_model,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": "tool_calls" if tool_call_count else "stop",
                        }],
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
                                **(
                                    {
                                        "completion_tokens_details": {
                                            "reasoning_tokens": int(stats.get("reasoning_tokens", 0))
                                        }
                                    }
                                    if reasoning_enabled
                                    else {}
                                ),
                            },
                        })
                    self._finish_sse()
                    return

                model_kwargs: dict[str, Any] = {}
                if reasoning_enabled:
                    model_kwargs["reasoning_effort"] = reasoning_effort
                prompt_ids = model.preprocess_messages(
                    messages,
                    tools=tools,
                    tool_call_format=tool_call_format,
                    **model_kwargs,
                )
                ids = prompt_ids[0].tolist()
                reasoning_ids: list[int] = []
                in_think = [False]

                def collect_token(token: int) -> None:
                    if token == think_open:
                        in_think[0] = True
                    elif token == think_close:
                        in_think[0] = False
                    elif in_think[0]:
                        reasoning_ids.append(token)

                generate_kwargs: dict[str, Any] = {
                    "tools": tools,
                    "tool_call_format": tool_call_format,
                    **model_kwargs,
                }
                if reasoning_enabled:
                    generate_kwargs["on_token"] = collect_token
                start = time.perf_counter()
                text, stats = model.generate_messages(
                    messages,
                    max_tokens,
                    sampling=sampling,
                    **generate_kwargs,
                )
                elapsed = time.perf_counter() - start
                content, parsed_calls = _split_tool_calls(text, schemas)
                tool_calls = [
                    {
                        "id": f"call_{uuid.uuid4().hex[:24]}",
                        "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    }
                    for name, arguments in parsed_calls
                ]
                message: dict[str, Any] = {
                    "role": "assistant",
                    "content": content if content.strip() or not tool_calls else None,
                }
                if reasoning_enabled and reasoning_ids and model.tokenizer is not None:
                    message["reasoning_content"] = model.tokenizer.decode(
                        reasoning_ids, skip_special_tokens=True
                    )
                if tool_calls:
                    message["tool_calls"] = tool_calls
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
                                "message": message,
                                "finish_reason": "tool_calls" if tool_calls else "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": int(len(ids)),
                            "completion_tokens": stats["generated_tokens"],
                            "total_tokens": int(len(ids)) + stats["generated_tokens"],
                            **(
                                {
                                    "completion_tokens_details": {
                                        "reasoning_tokens": int(stats.get("reasoning_tokens", 0))
                                    }
                                }
                                if reasoning_enabled
                                else {}
                            ),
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



def serve_model(
    model: Any,
    model_name: str,
    *,
    host: str = "0.0.0.0",
    port: int = 8000,
    prepare: Any = None,
    **handler_kwargs: Any,
) -> None:
    if prepare is not None:
        prepare(model)
    server = ThreadingHTTPServer((host, port), make_handler(model, model_name, **handler_kwargs))
    print(f"listening on http://{host}:{port} (model={model_name})", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
