import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("eval_longctx_passkey", ROOT / "runtime/boom_final/tools/eval_longctx_passkey.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["eval_longctx_passkey"] = mod
spec.loader.exec_module(mod)


def test_passkey_prompt_preserves_key_once_at_requested_depths():
    for depth in (0.1, 0.5, 0.9):
        prompt, measured = mod.make_prompt(2048, depth, "KEY-TEST", None)
        assert measured is None
        assert prompt.count("KEY-TEST") == 1
        pos = prompt.index("KEY-TEST") / len(prompt)
        assert abs(pos - depth) < 0.2
        assert prompt.endswith("Answer with only the key.")


def test_passkey_prompt_deterministic():
    a, _ = mod.make_prompt(2048, 0.5, "KEY-TEST", None)
    b, _ = mod.make_prompt(2048, 0.5, "KEY-TEST", None)
    assert a == b
