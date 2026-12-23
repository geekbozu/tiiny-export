import inspect

from tiiny_example.common.openai_server import make_handler
from tiiny_example.llm.nemochonk.model import NemoChonkModel
from tiiny_example.llm.nemochonk.serve import _HANDLER_KWARGS


def test_nemochonk_defaults_allow_16k_thinking_output():
    assert _HANDLER_KWARGS["default_max_tokens"] == 16384
    assert inspect.signature(make_handler).parameters["default_max_tokens"].default == 128
    assert inspect.signature(NemoChonkModel.generate).parameters["max_new_tokens"].default >= 16384
    assert inspect.signature(NemoChonkModel.generate_messages).parameters["max_new_tokens"].default >= 16384
