import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("eval_vision_controlled", ROOT / "runtime/boom_final/tools/eval_vision_controlled.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["eval_vision_controlled"] = mod
spec.loader.exec_module(mod)


def test_controlled_vision_cases_generate_deterministically(tmp_path):
    rows = [mod.gen_case(case, tmp_path) for case in mod.cases()]
    assert len(rows) == 6
    assert len({row["image_sha256"] for row in rows}) == 6
    rows2 = [mod.gen_case(case, tmp_path) for case in mod.cases()]
    assert [row["image_sha256"] for row in rows] == [row["image_sha256"] for row in rows2]
