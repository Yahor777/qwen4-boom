#!/usr/bin/env python3
"""Prepare independent math probes for Phase 2C.

The tasks are generated deterministically and are not used to select codec parameters.
"""
from __future__ import annotations

import json
import random
import struct
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "phase2c"
SEED = 20261208
rng = random.Random(SEED)

CATEGORIES = ["arithmetic", "fractions", "equations", "percentages", "simple_algebra", "multi_step"]


def options(correct: str, near: list[str]) -> tuple[list[str], list[int]]:
    vals = [correct] + near[:3]
    order = list(range(4))
    rng.shuffle(order)
    answers = [vals[i] for i in order]
    labels = [1 if answers[i] == correct else 0 for i in range(4)]
    return answers, labels


def make_task(cat: str, i: int) -> tuple[str, list[str], list[int], str]:
    a = 3 + rng.randint(0, 37)
    b = 2 + rng.randint(0, 29)
    c = 2 + rng.randint(0, 17)
    if cat == "arithmetic":
        correct = str(a + b)
        q = f"Compute {a} + {b}."
        ans, lab = options(correct, [str(a + b + 1), str(max(0, a + b - 1)), str(a + b + 10)])
        statement = f"Arithmetic problem: {a} + {b} = {correct}."
    elif cat == "fractions":
        correct = f"{a}/{a + b}"
        q = f"Reduce the fraction {2*a}/{2*(a + b)} to lowest terms."
        ans, lab = options(correct, [f"{a}/{b}", f"{a+1}/{a+b}", f"{a}/{a+b+1}"])
        statement = f"Fraction problem: {2*a}/{2*(a+b)} reduces to {correct}."
    elif cat == "equations":
        x = c
        rhs = a + b * x
        correct = str(x)
        q = f"Solve for x: {a} + {b}x = {rhs}."
        ans, lab = options(correct, [str(x + 1), str(max(0, x - 1)), str(x + 2)])
        statement = f"Equation problem: if {a} + {b}x = {rhs}, then x = {correct}."
    elif cat == "percentages":
        base = 20 * (1 + rng.randint(1, 12))
        pct = 5 * rng.randint(1, 9)
        correct_num = base * pct // 100
        correct = str(correct_num)
        q = f"What is {pct}% of {base}?"
        ans, lab = options(correct, [str(correct_num + 5), str(max(0, correct_num - 5)), str(correct_num * 2)])
        statement = f"Percentage problem: {pct}% of {base} is {correct}."
    elif cat == "simple_algebra":
        x = c
        y = a * x + b
        correct = str(y)
        q = f"If y = {a}x + {b} and x = {x}, what is y?"
        ans, lab = options(correct, [str(y + a), str(max(0, y - a)), str(y + 1)])
        statement = f"Algebra problem: when y = {a}x + {b} and x = {x}, y = {correct}."
    else:
        x = a + b
        y = x * c
        correct = str(y - c)
        q = f"First add {a} and {b}, multiply the result by {c}, then subtract {c}. What is the final result?"
        ans, lab = options(correct, [str(y), str(y + c), str(max(0, y - 2*c))])
        statement = f"Reasoning problem: first {a} + {b} = {x}; then {x} times {c} = {y}; therefore the final result after subtracting {c} is {correct}."
    return q, ans, lab, statement


def write_string(f, s: str) -> None:
    b = s.encode("utf-8")
    f.write(struct.pack("<I", len(b)))
    f.write(b)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    all_tasks = []
    for cat in CATEGORIES:
        for i in range(20):
            q, answers, labels, statement = make_task(cat, i)
            all_tasks.append({"category": cat, "question": q, "answers": answers, "labels": labels, "statement": statement})

    mc_path = OUT / "math_mc120.bin"
    with mc_path.open("wb") as f:
        f.write(struct.pack("<I", len(all_tasks)))
        f.write(struct.pack("<" + "I" * len(all_tasks), *([0] * len(all_tasks))))
        for t in all_tasks:
            write_string(f, t["question"])
            f.write(struct.pack("<I", len(t["answers"])))
            for a in t["answers"]:
                write_string(f, a)
            f.write(struct.pack("<" + "i" * len(t["labels"]), *t["labels"]))
            f.write(struct.pack("<I", 0))  # mc2: unused empty answer set

    # Corpus contains independent solved statements, separated by newlines.
    lines = []
    spans = []
    pos = 0
    for idx, t in enumerate(all_tasks):
        line = t["statement"]
        answer = [a for a, lab in zip(t["answers"], t["labels"]) if lab == 1][0]
        ans_start = line.rfind(answer)
        lines.append(line)
        spans.append({
            "task_index": idx,
            "category": t["category"],
            "char_start": pos,
            "char_end": pos + len(line),
            "answer_char_start": pos + ans_start,
            "answer_char_end": pos + ans_start + len(answer),
            "correct_answer": answer,
        })
        pos += len(line) + 1
    text = "\n".join(lines) + "\n"
    text_path = OUT / "math_independent_corpus.txt"
    text_path.write_text(text, encoding="utf-8")

    tokenizer = Tokenizer.from_file("/home/ubuntu/data/qwen_tokenizer/tokenizer-compat/tokenizer.json")
    enc = tokenizer.encode(text, add_special_tokens=False)
    token_meta = []
    for j, (tok, (a, b)) in enumerate(zip(enc.ids, enc.offsets)):
        mid = (a + b) / 2
        task = next((s for s in spans if s["char_start"] <= mid < s["char_end"]), None)
        token_meta.append({
            "local_index": j,
            "token_id": tok,
            "char_start": a,
            "char_end": b,
            "category": task["category"] if task else "boundary",
            "task_index": task["task_index"] if task else -1,
            "is_answer": bool(task and task["answer_char_start"] <= mid < task["answer_char_end"]),
        })
    meta = {
        "seed": SEED,
        "tasks": all_tasks,
        "spans": spans,
        "token_count_no_special": len(enc.ids),
        "token_meta": token_meta,
    }
    (OUT / "math_probe_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"mc_path": str(mc_path), "corpus": str(text_path), "tokens_no_special": len(enc.ids), "tasks": len(all_tasks)}, indent=2))


if __name__ == "__main__":
    main()
