#!/usr/bin/env python3
"""Compatibility wrapper for converting a sparse Qwen4 MTP HF layout with llama.cpp.

It avoids editing the llama.cpp checkout: Qwen4's custom tokenizer is trusted
after the pinned sparse extraction, and older transformers releases need a
`.vocab` compatibility property even though the tokenizer implements get_vocab().
"""
import os
import runpy
import shutil
import sys
from pathlib import Path

LLAMA_CPP = os.environ.get("LLAMA_CPP_SRC", "/home/ubuntu/repos/llama.cpp")


def main():
    if len(sys.argv) < 3:
        raise SystemExit("usage: convert_qwen4_mtp_sidecar.py SPARSE_HF_DIR OUT_DIR [convert args...]")
    sparse = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    compat = sparse / "tokenizer-compat" / "tokenizer.json"
    root = sparse / "tokenizer.json"
    if compat.is_file() and not root.is_file():
        shutil.copyfile(compat, root)

    import transformers
    from transformers.models.auto import tokenization_auto
    from transformers.tokenization_utils import PreTrainedTokenizer

    tokenization_auto.resolve_trust_remote_code = lambda *args, **kwargs: True
    if not hasattr(PreTrainedTokenizer, "vocab"):
        PreTrainedTokenizer.vocab = property(lambda self: self.get_vocab())

    sys.path.insert(0, LLAMA_CPP)
    sys.argv = [
        str(Path(sys.argv[0]).with_name("convert_hf_to_gguf.py")),
        str(sparse),
        "--outfile", str(out_dir),
        "--outtype", "bf16",
        "--mtp",
        "--fuse-gate-up-exps",
    ] + sys.argv[3:]
    runpy.run_path(LLAMA_CPP + "/convert_hf_to_gguf.py", run_name="__main__")


if __name__ == "__main__":
    main()
