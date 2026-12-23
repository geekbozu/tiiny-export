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
