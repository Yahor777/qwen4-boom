import importlib.util
from pathlib import Path


def load_module():
    path = Path(__file__).parents[1] / "tools" / "benchmark_server.py"
    spec = importlib.util.spec_from_file_location("benchmark_server", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_metrics():
    mod = load_module()
    text = "# HELP x\nllamacpp:spec_decode_num_drafts_total 7\nllamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"0\"} 3\n"
    metrics = mod.parse_metrics(text)
    assert metrics["spec_decode_num_drafts_total"] == 7.0
    assert metrics["spec_decode_num_accepted_tokens_per_pos_total"] == 3.0


def test_response_text_openai_chat_and_completion():
    mod = load_module()
    assert mod.response_text({"choices": [{"message": {"content": "abc"}}]}) == "abc"
    assert mod.response_text({"choices": [{"text": "def"}]}) == "def"
    assert mod.response_text({}) == ""


def test_median():
    mod = load_module()
    assert mod.median([3.0, 1.0, 2.0]) == 2.0
    assert mod.median([]) is None
