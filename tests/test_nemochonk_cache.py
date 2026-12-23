from collections import OrderedDict
from concurrent.futures import Future

import numpy as np
import torch
from tiiny_example.llm.nemochonk.model import NemoChonkModel


def _dummy_model(limit: int = 100_000):
    model = object.__new__(NemoChonkModel)
    model._disable_prefix_cache = False
    model._prefix_cache = OrderedDict()
    model._prefix_cache_bytes = 0
    model._prefix_cache_limit = limit
    model._snapshot_executor = None
    model._pending_snapshots = []
    model._prefill_saved = {}
    return model


def _store(model, token_ids, kv_future, salt=b""):
    hidden = torch.zeros((1, 4, 2), dtype=torch.float16)
    logits = torch.zeros((1, 1, 8), dtype=torch.float16)
    model._prefix_cache_store(
        token_ids, len(token_ids), len(token_ids), [hidden], logits, salt=salt, kv_future=kv_future
    )


def _future(value=None, exc=None):
    future = Future()
    if exc is not None:
        future.set_exception(exc)
    else:
        future.set_result(value)
    return future


def test_prefix_cache_failed_snapshot_removed_on_lookup():
    model = _dummy_model()
    ids = [1, 2, 3, 4, 5]
    _store(model, ids, _future(exc=RuntimeError("boom")))
    assert model._prefix_cache_bytes > 0
    assert model._prefix_cache_lookup(ids) is None
    assert not model._prefix_cache
    assert model._prefix_cache_bytes == 0
    assert not model._pending_snapshots


def test_prefix_cache_failed_snapshot_removed_on_wait():
    model = _dummy_model()
    ids = [1, 2, 3, 4, 5]
    _store(model, ids, _future(exc=RuntimeError("boom")))
    model._wait_context_snapshots()
    assert not model._prefix_cache
    assert model._prefix_cache_bytes == 0
    assert not model._pending_snapshots


def test_prefix_cache_attach_counts_bytes_and_evicts_lru():
    model = _dummy_model(limit=3_000_000)
    first = [1, 2, 3, 4, 5]
    second = [1, 2, 3, 4, 6]
    kv1 = _future({"k": np.zeros((1, 1, 1024, 1024), dtype=np.float16)})
    kv2 = _future({"k": np.zeros((1, 1, 1024, 1024), dtype=np.float16)})
    _store(model, first, kv1)
    _store(model, second, kv2)
    assert model._prefix_cache_lookup(second) is not None
    assert model._prefix_cache_lookup(first) is not None
    assert len(model._prefix_cache) == 1
    assert model._prefix_cache_lookup(first) is not None
    assert model._prefix_cache_lookup(second) is None
    assert model._prefix_cache_bytes == sum(int(e["bytes"]) for e in model._prefix_cache.values())


def test_prefix_cache_too_large_snapshot_not_returned():
    model = _dummy_model(limit=51_220)
    ids = [1, 2, 3, 4, 5]
    kv = _future({"k": np.zeros((1, 1, 1024, 1024), dtype=np.float16)})
    _store(model, ids, kv)
    assert model._prefix_cache_lookup(ids) is None
    assert not model._prefix_cache
    assert model._prefix_cache_bytes == 0


def test_prefix_cache_lookup_matches_longer_prompt_and_salt():
    model = _dummy_model()
    ids = [1, 2, 3, 4, 5]
    kv = _future({"k": np.zeros((1, 1, 8, 8), dtype=np.float16)})
    _store(model, ids, kv, salt=b"a")
    assert model._prefix_cache_lookup(ids + [6, 7, 8, 9], salt=b"a") is not None
    assert model._prefix_cache_lookup(ids + [6, 7, 8, 9], salt=b"b") is None
    assert model._prefix_cache_lookup(ids + [6, 7], salt=b"a") is None
