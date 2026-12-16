"""Nanbeige4.3-3B + DFlash2 speculative decoding demo model."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import PreTrainedTokenizerBase

from tiiny_example.common.logging import get_logger
from tiiny_example.common.runtime.craft import CraftSession
from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.weights import install_weight_packages
from tiiny_example.common.sampling import (
    SamplingParams,
    filtered_probs,
    make_rng,
    penalize_logits,
    residual_distribution,
    sample_probs,
    speculative_accept,
)
from tiiny_example.common.tokenizers.tokenizer_utils import build_tokenizer_from_dir


logger = get_logger(__name__)


def _prefix_reuse_tokens(prompt_ids: list[int], cached_ids: list[int], safe_prefix: int) -> int:
    """Number of leading tokens reusable from a previous request's KV cache."""
    if not cached_ids or safe_prefix <= 0:
        return 0
    limit = min(len(cached_ids), safe_prefix, len(prompt_ids))
    common = 0
    while common < limit and cached_ids[common] == prompt_ids[common]:
        common += 1
    # Reuse only whole 256-token prefill chunks: a fresh prefill produces those chunks from
    # offset 0 in the same shape, while partial/64-token tail chunks have different numerics.
    return min(common, len(prompt_ids) - 1) // 256 * 256


class DFlashModel(SessionOwner):
    """Speculative decoding with the exported DFlash2 draft graphs."""

    def __init__(self, model_dir: str | Path, weight_manager: Any | None = None) -> None:
        load_start = time.perf_counter()
        with self.loading_sessions(weight_manager):
            self._load_package(model_dir, load_start)

    def _load_package(self, model_dir: str | Path, load_start: float) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        dflash = config.get("dflash")
        if not isinstance(dflash, dict):
            raise ValueError("package config.json has no dflash section")
        self.dflash = dflash
        self.context_length = int(config["context_length"])
        torch.set_num_threads(min(4, torch.get_num_threads()))
        install_weight_packages(config, self.model_dir, self.weight_manager)

        def _session(path_key: str, ports_key: str, **kwargs) -> CraftSession:
            session = self.open_session(
                self.model_dir / config[path_key],
                ports_path=self.model_dir / config[ports_key],
                **kwargs,
            )
            if not isinstance(session, CraftSession):
                raise TypeError("Nanbeige DFlash requires Craft ports metadata")
            return session

        self.prefill = _session("prefill_path", "prefill_ports_path")
        self.prefill_length = int(self.prefill.input_shape(self.prefill.port_map.logical_inputs[0])[1])
        self.prefill_sessions: dict[int, CraftSession] = {self.prefill_length: self.prefill}
        for key, rel in config.get("prefill_paths", {}).items():
            length = int(key)
            if length == self.prefill_length:
                continue
            session = self.open_session(
                self.model_dir / rel,
                ports_path=self.model_dir / config["prefill_ports_paths"][key],
                dummy_all_caches=True,
            )
            if not isinstance(session, CraftSession):
                raise TypeError("Nanbeige DFlash requires Craft ports metadata")
            self.prefill_sessions[length] = session
        self.verify = _session("verify_path", "verify_ports_path", dummy_all_caches=True)
        self.verify_greedy = (
            _session("verify_greedy_path", "verify_greedy_ports_path", dummy_all_caches=True)
            if "verify_greedy_path" in config
            else None
        )
        self.decode = _session("decode_path", "decode_ports_path", dummy_all_caches=True)
        # All target graphs share one KV cache set owned by the largest prefill graph.
        self.prefill.bind_shared_caches(self.verify)
        if self.verify_greedy is not None:
            self.prefill.bind_shared_caches(self.verify_greedy)
        self.prefill.bind_shared_caches(self.decode)
        for session in self.prefill_sessions.values():
            if session is not self.prefill:
                self.prefill.bind_shared_caches(session)

        ctx_sessions: dict[int, CraftSession] = {}
        ctx_entries = sorted((int(key), rel) for key, rel in dflash["ctx_paths"].items())
        owner_key, owner_rel = ctx_entries[0]
        for key, rel in ctx_entries:
            session = self.open_session(
                self.model_dir / rel,
                ports_path=self.model_dir / dflash["ctx_ports_paths"][str(key)],
                dummy_all_caches=key != owner_key,
            )
            if not isinstance(session, CraftSession):
                raise TypeError("Nanbeige DFlash requires Craft ports metadata")
            ctx_sessions[key] = session
        self.ctx_sessions = ctx_sessions
        block_session = self.open_session(
            self.model_dir / dflash["block_path"],
            ports_path=self.model_dir / dflash["block_ports_path"],
            dummy_all_caches=True,
        )
        if not isinstance(block_session, CraftSession):
            raise TypeError("Nanbeige DFlash requires Craft ports metadata")
        self.block_session = block_session
        # Every ctx/block session writes and reads one shared KV cache set; the owner
        # owns the real buffers and aliases all other sessions onto them.
        owner = ctx_sessions[owner_key]
        owner.bind_shared_caches(self.block_session)
        for key, session in ctx_sessions.items():
            if key != owner_key:
                owner.bind_shared_caches(session)
        # Target graphs emit the five taps as one features tensor; bind it directly to the
        # matching draft ctx graph so taps never round-trip through host memory.
        self._prefill_feature_direct = {
            bucket: self._bind_feature_bridge(session, ctx_sessions.get(bucket))
            for bucket, session in self.prefill_sessions.items()
        }

        tokenizer_dir = self.model_dir / config["tokenizer_dir"]
        self.tokenizer = build_tokenizer_from_dir(tokenizer_dir)
        self._cached_ids: list[int] = []
        self._cache_safe_prefix = 0
        self.embedding_weight = load_file(str(self.model_dir / config["embedding_path"]))["weight"].to(torch.float16)
        codebooks = load_file(str(self.model_dir / dflash["codebooks_path"]))
        self.predecessor = codebooks["predecessor"].float().numpy()
        # Keep the big successor table FP16 for cache locality; only selected rows become FP32.
        self.successor = codebooks["successor"].numpy()

        generation_path = tokenizer_dir / "generation_config.json"
        eos_ids = (
            json.loads(generation_path.read_text(encoding="utf-8")).get("eos_token_id")
            if generation_path.exists()
            else None
        )
        if eos_ids is None:
            eos_ids = self.tokenizer.eos_token_id
        self.eos_ids = set(eos_ids if isinstance(eos_ids, (list, tuple, set)) else [eos_ids]) - {None}

        self.block_size = int(dflash["block_size"])
        self.mask_token_id = int(dflash["mask_token_id"])
        self.selector_top_k = int(dflash["selector_top_k"])
        self.num_taps = len(dflash["taps"])
        logger.info(
            "Loaded %s from %s in %.2fs", self.__class__.__name__, self.model_dir, time.perf_counter() - load_start
        )

    def preprocess_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_call_format: str = "xml",
    ) -> torch.Tensor:
        normalized: list[dict[str, Any]] = []
        for message in messages:
            if not isinstance(message, dict):
                normalized.append(message)
                continue
            item = dict(message)
            if item.get("role") == "assistant":
                if item.get("content") is None:
                    item["content"] = ""
                calls = item.get("tool_calls")
                if isinstance(calls, list):
                    normalized_calls = []
                    for call in calls:
                        if not isinstance(call, dict):
                            normalized_calls.append(call)
                            continue
                        call_copy = dict(call)
                        function = call_copy.get("function")
                        if isinstance(function, dict):
                            function_copy = dict(function)
                            arguments = function_copy.get("arguments")
                            if isinstance(arguments, str):
                                try:
                                    function_copy["arguments"] = json.loads(arguments)
                                except json.JSONDecodeError:
                                    pass
                            call_copy["function"] = function_copy
                        normalized_calls.append(call_copy)
                    item["tool_calls"] = normalized_calls
            elif item.get("role") == "tool" and item.get("content") is None:
                item["content"] = ""
            normalized.append(item)
        kwargs: dict[str, Any] = {}
        if isinstance(self.tokenizer, PreTrainedTokenizerBase):
            kwargs.update(enable_thinking=False, preserve_thinking=False)
            if tools:
                kwargs.update(tools=tools, tool_call_format=tool_call_format)
        encoded = self.tokenizer.apply_chat_template(
            normalized,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            **kwargs,
        )
        return encoded["input_ids"]

    def clear_cache(self) -> None:
        self._cached_ids = []
        self._cache_safe_prefix = 0

    def preprocess_prompt(self, prompt: str) -> torch.Tensor:
        return self.preprocess_messages([{"role": "user", "content": prompt}])

    @staticmethod
    def _argmax_rows(logits: np.ndarray) -> np.ndarray:
        return np.argmax(logits, axis=-1)

    @staticmethod
    def _as_numpy(outputs: dict[str, Any]) -> dict[str, np.ndarray]:
        return {
            name: (value.numpy() if hasattr(value, "numpy") else np.asarray(value))
            for name, value in outputs.items()
        }

    @staticmethod
    def _bind_feature_bridge(target: CraftSession, ctx: CraftSession | None) -> bool:
        if ctx is None:
            return False
        if "features" not in target.port_map.logical_outputs or "features" not in ctx.port_map.logical_inputs:
            return False
        target_phys = target.port_map.resolve_output("features")
        ctx_phys = ctx.port_map.resolve_input("features")
        ctx.model.set_dev_input(ctx_phys, target.model.get_dev_output(target_phys))
        return True

    @staticmethod
    def _run_named_numpy(
        session: CraftSession,
        inputs: dict[str, Any],
        fetch: tuple[str, ...] | None = None,
    ) -> dict[str, np.ndarray]:
        for name, value in inputs.items():
            if isinstance(value, torch.Tensor):
                tensor = value.detach().to(device="cpu").contiguous()
            else:
                tensor = torch.from_numpy(np.ascontiguousarray(value))
            session.set_input(name, tensor)
        session.run()
        session.sync()
        names = session.port_map.logical_outputs if fetch is None else fetch
        return {logical: session.output(logical).numpy() for logical in names}

    def _run_ctx(
        self,
        session: CraftSession,
        features: np.ndarray | None,
        valid: int,
        current: int,
    ) -> dict[str, np.ndarray]:
        inputs: dict[str, Any] = {
            "valid": np.array([valid], dtype=np.int32),
            "current": np.array([current], dtype=np.int32),
        }
        if features is not None:
            inputs["features"] = features
        return self._run_named_numpy(session, inputs, fetch=())

    def _run_target(
        self,
        session: CraftSession,
        hidden: np.ndarray,
        valid: int,
        current: int,
        fetch: tuple[str, ...] | None = None,
    ) -> dict[str, np.ndarray]:
        return self._run_named_numpy(
            session,
            {
                "hidden": hidden,
                "valid": np.array([valid], dtype=np.int32),
                "current": np.array([current], dtype=np.int32),
            },
            fetch=fetch,
        )

    def _block_candidates(self, block_out: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if "topk_values" in block_out:
            values = block_out["topk_values"][0][1:].astype(np.float32)
            ids = block_out["topk_ids"][0][1:].astype(np.int64)
            proj = block_out["proj"][0][1:].astype(np.float32)
            return values, ids, proj
        logits = block_out["logits"][0]
        proj_rows = block_out["proj"][0]
        if logits.shape[0] == self.block_size:
            logits = logits[1:]
            proj_rows = proj_rows[1:]
        # Order of the top-k candidates is irrelevant for the selector; unsorted is faster.
        # fp32 top-k is faster than fp16 on the device CPU.
        cand_t = torch.topk(
            torch.from_numpy(np.ascontiguousarray(logits)).float(),
            self.selector_top_k,
            dim=-1,
            sorted=False,
        )
        values = cand_t.values.numpy()
        ids = cand_t.indices.numpy().astype(np.int64)
        return values, ids, proj_rows.astype(np.float32)

    def _selector_propose(
        self, anchor: int, cand_vals: np.ndarray, cand_ids: np.ndarray, proj: np.ndarray
    ) -> list[int]:
        prev = anchor
        tokens: list[int] = []
        for row in range(cand_vals.shape[0]):
            pred_vec = self.predecessor[prev] * proj[row]
            succ = self.successor[cand_ids[row]].astype(np.float32)
            scores = succ @ pred_vec + cand_vals[row]
            choice = int(np.argmax(scores))
            prev = int(cand_ids[row][choice])
            tokens.append(prev)
        return tokens

    def _selector_sample_path(
        self,
        anchor: int,
        cand_vals: np.ndarray,
        cand_ids: np.ndarray,
        proj: np.ndarray,
        rng: np.random.Generator,
        temperature: float,
    ) -> tuple[list[int], list[np.ndarray], list[np.ndarray]]:
        prev = anchor
        tokens: list[int] = []
        supports: list[np.ndarray] = []
        probs_list: list[np.ndarray] = []
        for row in range(cand_vals.shape[0]):
            pred_vec = self.predecessor[prev] * proj[row]
            succ = self.successor[cand_ids[row]].astype(np.float32)
            scores = succ @ pred_vec + cand_vals[row]
            scaled = (scores - scores.max()) / temperature
            probs = np.exp(scaled)
            probs /= probs.sum()
            choice = sample_probs(rng, probs)
            prev = int(cand_ids[row][choice])
            tokens.append(prev)
            supports.append(cand_ids[row])
            probs_list.append(probs)
        return tokens, supports, probs_list

    @staticmethod
    def _verify_sampling(
        vlogits: np.ndarray,
        draft_tokens: list[int],
        supports: list[np.ndarray],
        probs_list: list[np.ndarray],
        base_history: list[int],
        params: SamplingParams,
        rng: np.random.Generator,
    ) -> tuple[int, int]:
        for index, token in enumerate(draft_tokens):
            logits = vlogits[index].astype(np.float32)
            logits = penalize_logits(logits, base_history + draft_tokens[:index], params.repetition_penalty)
            probs = filtered_probs(logits, params)
            support = supports[index]
            q = probs_list[index]
            if speculative_accept(rng, probs, support, q, token):
                continue
            next_token = sample_probs(rng, residual_distribution(probs, support, q))
            return index, next_token
        bonus_logits = vlogits[len(draft_tokens)].astype(np.float32)
        bonus_logits = penalize_logits(
            bonus_logits, base_history + draft_tokens, params.repetition_penalty
        )
        return len(draft_tokens), sample_probs(rng, filtered_probs(bonus_logits, params))

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        *,
        sampling: SamplingParams | None = None,
        on_token: Callable[[int], None] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        params = sampling if sampling is not None else SamplingParams()
        params.validate()
        prompt_ids = self.preprocess_prompt(prompt)
        return self._generate_from_ids(
            prompt_ids, max_new_tokens, params, make_rng(params.seed), on_token=on_token
        )

    def generate_messages(
        self,
        messages: list[dict[str, Any]],
        max_new_tokens: int = 128,
        *,
        sampling: SamplingParams | None = None,
        on_token: Callable[[int], None] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_call_format: str = "xml",
    ) -> tuple[str, dict[str, Any]]:
        params = sampling if sampling is not None else SamplingParams()
        params.validate()
        return self._generate_from_ids(
            self.preprocess_messages(messages, tools=tools, tool_call_format=tool_call_format),
            max_new_tokens,
            params,
            make_rng(params.seed),
            on_token=on_token,
        )

    @torch.inference_mode()
    def _generate_from_ids(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        params: SamplingParams,
        rng: np.random.Generator,
        *,
        on_token: Callable[[int], None] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        total_start = time.perf_counter()
        embeddings = F.embedding(prompt_ids, self.embedding_weight)
        input_length = int(embeddings.shape[1])
        if not 0 < input_length < self.context_length - self.block_size:
            raise ValueError(f"Prompt must contain 1 to {self.context_length - self.block_size - 1} tokens")
        max_new_tokens = min(max_new_tokens, self.context_length - self.block_size - input_length)

        start = time.perf_counter()
        logits = None
        prefill_lengths = sorted(self.prefill_sessions)
        prompt_list = prompt_ids[0].tolist()
        cached = self._cached_ids
        safe_prefix = self._cache_safe_prefix
        self._cached_ids = []
        self._cache_safe_prefix = 0
        reuse = _prefix_reuse_tokens(prompt_list, cached, safe_prefix)
        safe = reuse
        past_length = reuse
        while past_length < input_length:
            remaining = input_length - past_length
            larger = [length for length in prefill_lengths if length >= remaining]
            smaller = [length for length in prefill_lengths if length < remaining]
            candidates: list[int] = []
            if larger:
                candidates.append(min(larger))
            if smaller:
                low = max(smaller)
                candidates.append(low)
            bucket = min(candidates, key=lambda length: ((remaining + length - 1) // length) * length)
            current_length = min(bucket, remaining)
            chunk = embeddings[:, past_length : past_length + current_length]
            chunk = F.pad(chunk, (0, 0, 0, bucket - current_length)).to(torch.float16)
            last_chunk = past_length + current_length >= input_length
            if self._prefill_feature_direct.get(bucket, False):
                outputs = self._run_target(
                    self.prefill_sessions[bucket],
                    chunk.numpy(),
                    past_length,
                    current_length,
                    fetch=("logits",) if last_chunk else (),
                )
                if last_chunk:
                    logits = outputs["logits"]
                self._run_ctx(self.ctx_sessions[bucket], None, past_length, current_length)
            else:
                outputs = self._run_target(
                    self.prefill_sessions[bucket], chunk.numpy(), past_length, current_length
                )
                logits = outputs["logits"]
                features = np.zeros(
                    (1, bucket, self.num_taps * self.embedding_weight.shape[1]), dtype=np.float16
                )
                tap_width = self.embedding_weight.shape[1]
                for index in range(self.num_taps):
                    features[0, :current_length, index * tap_width : (index + 1) * tap_width] = outputs[
                        f"tap_{index}"
                    ][0, :current_length]
                self._run_ctx(self.ctx_sessions[bucket], features, past_length, current_length)
            if past_length == safe and bucket == 256 and current_length == 256:
                safe += 256
            past_length += current_length
        prefill_seconds = time.perf_counter() - start

        anchor = int(logits.reshape(-1, logits.shape[-1])[-1].argmax())
        anchor_pos = input_length
        draft_ctx_len = input_length
        emitted = [anchor]
        streamed = 0
        if on_token is not None:
            on_token(anchor)
            streamed = 1
        verify_steps = 0
        accepted_total = 0
        started = time.perf_counter()
        verify_probe = self.verify_greedy if (params.greedy and self.verify_greedy is not None) else self.verify
        direct_decode_features = self._bind_feature_bridge(verify_probe, self.ctx_sessions[self.block_size])
        while len(emitted) < max_new_tokens:
            block_tokens = [anchor] + [self.mask_token_id] * (self.block_size - 1)
            block_embeds = F.embedding(torch.tensor([block_tokens]), self.embedding_weight).numpy()
            block_out = self._run_named_numpy(
                self.block_session,
                {
                    "embeds": block_embeds,
                    "valid": np.array([draft_ctx_len], dtype=np.int32),
                    "current": np.array([self.block_size], dtype=np.int32),
                },
            )
            cand_vals, cand_ids, cand_proj = self._block_candidates(block_out)
            if params.greedy:
                draft_tokens = self._selector_propose(anchor, cand_vals, cand_ids, cand_proj)
                supports: list[np.ndarray] = []
                probs_list: list[np.ndarray] = []
            else:
                draft_tokens, supports, probs_list = self._selector_sample_path(
                    anchor, cand_vals, cand_ids, cand_proj, rng, params.temperature
                )

            verify_tokens = [anchor] + draft_tokens
            verify_embeds = F.embedding(torch.tensor([verify_tokens]), self.embedding_weight).to(torch.float16).numpy()
            verify_session = self.verify_greedy if (params.greedy and self.verify_greedy is not None) else self.verify
            primary = "argmax" if (params.greedy and verify_session is self.verify_greedy) else "logits"
            vout = self._run_target(
                verify_session,
                verify_embeds,
                anchor_pos,
                self.block_size,
                fetch=(primary,) if direct_decode_features else None,
            )
            verify_steps += 1
            if params.greedy:
                if verify_session is self.verify_greedy:
                    argmax_rows = vout["argmax"].reshape(-1).astype(np.int32)
                    accepted = 0
                    while accepted < len(draft_tokens) and int(argmax_rows[accepted]) == draft_tokens[accepted]:
                        accepted += 1
                    bonus = int(argmax_rows[accepted])
                else:
                    vlogits = vout["logits"][0]
                    accepted = 0
                    while accepted < len(draft_tokens):
                        if int(vlogits[accepted].argmax()) == draft_tokens[accepted]:
                            accepted += 1
                        else:
                            break
                    bonus = int(vlogits[accepted].argmax())
            else:
                vlogits = vout["logits"][0]
                base_history = prompt_ids[0].tolist() + emitted
                accepted, bonus = self._verify_sampling(
                    vlogits, draft_tokens, supports, probs_list, base_history, params, rng
                )
            accepted_total += accepted
            new_tokens = draft_tokens[:accepted] + [bonus]
            emitted.extend(new_tokens)
            if on_token is not None and streamed < max_new_tokens:
                for token in new_tokens[: max_new_tokens - streamed]:
                    on_token(token)
                    streamed += 1

            if direct_decode_features:
                self._run_ctx(self.ctx_sessions[self.block_size], None, draft_ctx_len, accepted + 1)
            else:
                tap_width = self.embedding_weight.shape[1]
                features = np.zeros((1, self.block_size, self.num_taps * tap_width), dtype=np.float16)
                for index in range(self.num_taps):
                    features[0, : accepted + 1, index * tap_width : (index + 1) * tap_width] = vout[
                        f"tap_{index}"
                    ][0, : accepted + 1]
                self._run_ctx(self.ctx_sessions[self.block_size], features, draft_ctx_len, accepted + 1)
            draft_ctx_len += accepted + 1
            anchor_pos += accepted + 1
            anchor = bonus
            if bonus in self.eos_ids:
                break
        decode_seconds = time.perf_counter() - started
        tokens = emitted[:max_new_tokens]
        generated_tokens = len(tokens)
        total_seconds = time.perf_counter() - total_start
        # Both KV caches contain prompt + accepted tokens up to, but not including, the last bonus token.
        self._cached_ids = prompt_list + emitted[:-1]
        self._cache_safe_prefix = safe
        return self.tokenizer.decode(tokens, skip_special_tokens=True), {
            "prompt_tokens": input_length,
            "prefill_reused_tokens": reuse,
            "generated_tokens": generated_tokens,
            "prefill_seconds": prefill_seconds,
            "decode_seconds": decode_seconds,
            "prefill_tps": input_length / prefill_seconds if prefill_seconds > 0 else 0.0,
            "decode_tps": generated_tokens / decode_seconds if decode_seconds > 0 else 0.0,
            "verify_steps": verify_steps,
            "accepted_drafts": accepted_total,
            "mean_accept": accepted_total / verify_steps if verify_steps else 0.0,
            "total_seconds": total_seconds,
        }
