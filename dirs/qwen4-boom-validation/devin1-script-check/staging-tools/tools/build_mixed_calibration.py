#!/usr/bin/env python3
"""Build the mixed activation calibration corpus without using heldout text."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download


def clip(text: str, n: int) -> str:
    return text[:n].strip() + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--manifest', required=True)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[3]
    parts = {}

    mixed = root / 'runtime/boom_final/eval/mixed_activation_calib.txt'
    parts['mixed_activation_calib_full'] = mixed.read_text(encoding='utf-8')

    for name in ['math_independent_corpus.txt', 'math_answer_variants.txt', 'math_answer_variants2.txt', 'math_answer_aligned.txt']:
        p = root / 'data/phase2c' / name
        parts[f'phase2c_{name}'] = p.read_text(encoding='utf-8')

    wiki_path = hf_hub_download(
        'Salesforce/wikitext',
        'wikitext-2-raw-v1/train-00000-of-00001.parquet',
        repo_type='dataset',
    )
    wiki_rows = pd.read_parquet(wiki_path)['text'].tolist()
    wiki_text = '\n'.join(x for x in wiki_rows if x.strip())
    parts['wikitext2_train_prefix_60000'] = clip(wiki_text, 60000)

    code_files = [
        root / 'runtime/boom_final/tools/analyze_gguf_active_bytes.py',
        root / 'runtime/boom_final/tools/quality_dev_screen.py',
        root / 'runtime/boom_final/tools/cli_speed_matrix.py',
        Path('/home/ubuntu/repos/llama.cpp/src/models/qwen4exp.cpp'),
        Path('/home/ubuntu/repos/llama.cpp/common/speculative.cpp'),
    ]
    code_text = []
    for p in code_files:
        text = p.read_text(encoding='utf-8', errors='replace')
        code_text.append(f'// FILE: {p.name}\n' + text[:9000])
    parts['source_code_prefix_45000'] = clip('\n\n'.join(code_text), 45000)

    order = [
        'mixed_activation_calib_full',
        'phase2c_math_independent_corpus.txt',
        'wikitext2_train_prefix_60000',
        'phase2c_math_answer_variants.txt',
        'source_code_prefix_45000',
        'phase2c_math_answer_variants2.txt',
        'phase2c_math_answer_aligned.txt',
    ]
    out = '\n\n'.join(parts[k].strip() for k in order if parts[k].strip()) + '\n'
    Path(args.out).write_text(out, encoding='utf-8')

    manifest = {
        'schema': 'qwen4boom.mixed-calibration.v1',
        'output': str(args.out),
        'output_bytes': len(out.encode('utf-8')),
        'output_sha256': hashlib.sha256(out.encode('utf-8')).hexdigest(),
        'heldout_sha256': hashlib.sha256((root / 'runtime/boom_final/eval/mixed_activation_heldout.txt').read_bytes()).hexdigest(),
        'parts': {
            k: {
                'bytes': len(v.encode('utf-8')),
                'sha256': hashlib.sha256(v.encode('utf-8')).hexdigest(),
            } for k, v in parts.items()
        },
        'split_policy': 'calibration uses train/validation-independent project corpora only; mixed_activation_heldout.txt is not read as input text',
    }
    Path(args.manifest).write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: manifest[k] for k in ['output_bytes', 'output_sha256']}, indent=2))


if __name__ == '__main__':
    main()
