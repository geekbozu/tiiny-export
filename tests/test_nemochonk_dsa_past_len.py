import numpy as np
import torch
from tiiny_example.llm.nemochonk.model import NemoChonkModel


class _FakePortMap:
    def resolve_input(self, name):
        return f"phys_{name}"


class _FakeOwnerModel:
    def __init__(self):
        self.calls = []

    def set_input(self, name, value):
        self.calls.append((name, np.array(value, copy=True)))


class _FakeOwner:
    def __init__(self):
        self.model = _FakeOwnerModel()
        self.port_map = _FakePortMap()


def _fake_model():
    model = object.__new__(NemoChonkModel)
    owner = _FakeOwner()
    model._chunk_info = {"cpre": {"dsa": (3,)}}
    model._llm = lambda key: owner if key == "cpre" else None
    model._activate_sparse_decode = lambda sparse_key, dense_key: None
    model._run_stateful = lambda key, inputs, outputs: {"streams": torch.zeros(1)}
    model.llm_graphs = {"cpre_sparse_4k": {}}
    model.dsa_scan_buckets = (4096, 16384, 65536)
    model.dsa_position = 2048
    model.dsa_dense_limit = 2048
    return model, owner


def test_sparse_decode_publishes_past_len_through_cpre_owner():
    model, owner = _fake_model()
    past_len = torch.tensor([2048], dtype=torch.int32)
    model._run_chunk("cpre", torch.zeros((1, 1, 9216)), torch.tensor([1], dtype=torch.int32), past_len)
    assert owner.model.calls == [("phys_past_len", np.array([2048], dtype=np.int32))]


def test_dense_decode_does_not_write_owner_past_len():
    model, owner = _fake_model()
    model.dsa_position = 10
    past_len = torch.tensor([10], dtype=torch.int32)
    model._run_chunk("cpre", torch.zeros((1, 1, 9216)), torch.tensor([1], dtype=torch.int32), past_len)
    assert owner.model.calls == []


class _FakeSliceSession:
    def __init__(self):
        self.calls = []

    def set_input_slice(self, name, axis, offset, value):
        self.calls.append((name, axis, offset))


def test_stateful_dsa_cache_write_uses_dsa_position():
    model = object.__new__(NemoChonkModel)
    session = _FakeSliceSession()
    model._chunk_info = {"cpre": {"dsa": (3,)}}
    model._run = lambda key, inputs, outputs: {"key_3": torch.zeros(1), "value_3": torch.zeros(1)}
    model._llm = lambda key: session
    model.position = 2000
    model.dsa_position = 2048
    model.context_length = 262144
    model._run_stateful("cpre", {}, ("streams",))
    assert session.calls == [("key_cache_3", 1, 2048), ("value_cache_3", 1, 2048)]
