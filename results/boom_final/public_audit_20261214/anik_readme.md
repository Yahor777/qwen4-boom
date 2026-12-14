---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
tags:
  - gguf
  - llama.cpp
  - qwen4
  - mixture-of-experts
  - expert-pruning
  - reap
  - lora
  - 10gb
  - code
  - coding
  - reasoning
---

# Qwen4-35B-A3B for coding on a 10 GB GPU (expert-pruned GGUF + recovery adapter)

**Run Qwen4-35B-A3B on a 10 GB GPU with a 32K context: with its adapter it used 8.8 GB of GPU memory in
our test.** Qwen4-35B-A3B is a mixture-of-experts model: each layer holds 256 small sub-networks ("experts"), and
for each word the model picks 8 of them. This build keeps 66 experts per layer: the 64 that mattered
most on coding-heavy text, plus the next 2 in that ranking, put back and retrained. It also adds a small correction file (the adapter)
that llama.cpp loads with it. The model file shrinks from 23.0 GB to 7.6 GB.

**In our coding test it solved 87 of 130 contest problems, against 65 for the plain 25% cut (the same 64
experts per layer, without the adapter and the restored experts).**

A model pruned this far often gets stuck repeating itself while it reasons. This build follows the recipe of
[our paper](https://arxiv.org/abs/2611.20419) against that, in three parts:

1. **The adapter** (`--lora-scaled`): small corrections, trained to bring the pruned layers closer to the unpruned
   model. llama.cpp adds them while the model runs.
2. **Two sampling flags** (`--presence-penalty 1.5 --repeat-last-n 20480`).
3. **Stop and redraw** (`redraw.py`, included): a reply that starts repeating is stopped and drawn again with a new
   seed, up to three draws.

| | unsloth UD-Q4_K_XL (not pruned) | **This repo** |
|---|---|---|
| Model file (goes on the GPU) | 23.0 GB | **7.6 GB** |
| Adapter file (goes on the GPU) | none | 0.6 GB |
| Lookup table file (stays on disk, read as needed) | 10.7 GB | 10.7 GB, the same file |
| GPU memory, 32K context | 23.1 GB | **8.8 GB** |
| GPU memory, 128K context | 24.7 GB | 10.4 GB |

GPU memory is for the command below, adapter included. Sizes here use 1 GB = 1,073,741,824 bytes; the Hugging Face
file list uses 1 GB = 1,000,000,000 bytes, so it shows the model file as 8.19 GB. With more GPU memory, the
[16 GB version](https://huggingface.co/anik-jha/Qwen4-35B-A3B-16GB-GGUF) keeps half of the experts instead of about a quarter.

## Coding scores

| | Plain 25% cut | **This repo** |
|---|---|---|
| LiveCodeBench, 130 contest problems | 65 | **87** |
| HumanEval+, 164 problems | 126 | **135** |
| MBPP+, 378 problems | 233 | 233 |

Both columns use the same settings: the command below, with the two penalty flags and stop and redraw (up to three
draws). The only difference is this repo's adapter and its 2 restored experts per layer. On LiveCodeBench that
adds +17 points (95% range +8 to +25): this repo solved 29 problems
the plain cut missed and missed 7 that it solved. Details are under "Evaluation details" below.

## Files

| File | Use |
|---|---|
| `Qwen4-35B-A3B-10GB-REAP25-UD-Q4_K_XL.gguf` | The model. Put it on the GPU |
| `recovery-adapter/Qwen4-35B-A3B-10GB-REAP25-adapter.gguf` | Required. The adapter: load it with `--lora-scaled` |
| `Qwen4-35B-A3B-ngram-table-IQ4_NL.gguf_file` | Required. Qwen4's lookup table (an n-gram table), unsloth's file unchanged: the model reads 16 rows of it per word |
| `redraw.py` | Stops a reply that repeats itself and asks again. Python 3.9+, standard library only |
| `selections/` | The exact experts kept and restored in every layer |
| `eval/provenance.json` | Source file hashes, llama.cpp version, training records, memory measurements |

## Run it

Use any ggml-org/llama.cpp build that includes Qwen4 support (PR #33626, merged 2026-12-03). Checked with commit
`a274a3948`, unmodified.

Start the server:

```bash
llama-server -m Qwen4-35B-A3B-10GB-REAP25-UD-Q4_K_XL.gguf \
  --ple Qwen4-35B-A3B-ngram-table-IQ4_NL.gguf_file \
  --lora-scaled recovery-adapter/Qwen4-35B-A3B-10GB-REAP25-adapter.gguf:1 \
  -lm mmap -lzm on -ngl 99 -c 32768 --parallel 1 -ctk q8_0 -ctv q8_0 -fa on --jinja \
  --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 1.5 --repeat-last-n 20480
```

Then, in a second terminal, send prompts through `redraw.py`:

```bash
python3 redraw.py --url http://127.0.0.1:8080 "Write a Python function that ..."
```

- **Load the adapter.** `:1` applies it at full strength, as in every score here. The restored experts were trained
  together with it; the model file without the adapter was not scored.
- `--ple` loads the table file; without it the model does not start. `-lm mmap -lzm on` leaves the table on disk and
  reads only the rows each word needs, so it takes no GPU memory. The server process itself used
  0.8 GB of RAM, plus the operating system's file cache of table rows it has read, which the system
  frees when it needs the memory.
- **Keep the two penalty flags and use `redraw.py`**, or the same rule (stop, then at most three draws in all) in your own client. It streams the reply and
  stops it when the text ends with the same stretch repeated six times in a row (a stretch of up to 6,000
  characters; the repeats must total at least 200 characters). A reply that was stopped, or that hit the token limit, is
  asked again with a new seed, for at most three draws. A reply that finishes is never redrawn. Chat apps do not do
  this for you.
- The sampling settings (temperature 0.6, top-p 0.95, top-k 20, min-p 0) are the ones every score here used, from
  the earlier releases of this recipe, not Qwen's default temperature of 1.0. Qwen4 reasons before answering by
  default. `redraw.py` allows 32,768 tokens per draw, as in every score here.
- `-ctk q8_0 -ctv q8_0` stores the context cache (the conversation so far) in 8 bits; without them it is 16-bit and
  the model uses 9.1 GB at 32K.

## How it was made

Experts take up 89% of unsloth's model file, so deleting most of them is what makes it fit.

- **Which experts stay.** We ran 3.10 million tokens of text through unsloth's file:
  2,047 conversations (code instructions 35%, general chat 30%, coding-agent session logs 17%, function calling 17%), each in Qwen4's own chat format. Each expert got a REAP score: how
  much weight the model gave it on the words it was picked for, times how large its output was, averaged. The top
  64 of 256 were kept in every layer. The one shared expert per layer, which every word passes through, is kept
  too (it is not one of the 256).
- **Kept experts are untouched.** The kept experts, the router weights that choose them, and the rest of every layer
  are byte for byte unsloth's UD-Q4_K_XL; nothing kept is re-quantized. Every weight array was checked byte by byte:
  the kept parts against unsloth's file, the restored experts against the trained weights.
- **2 experts per layer are restored and retrained.** The next 2 in each layer's ranking were put back
  with their original router weights, trained in full precision, and quantized again in the format unsloth's file
  uses for them.
- **The adapter corrects the kept experts.** Each kept expert gets a small low-rank correction (rank
  8) to its weights, stored in the adapter file.
- **Training.** One layer at a time, the corrections and the restored experts were fitted so that the layer's expert
  output comes as close as possible to the unpruned model's on the same input. The data were the sample text above and
  the plain 25% cut's own long reasoning replies to 124 LiveCodeBench problems, none of them among the problems
  scored above. On
  held-out text, training cut each layer's output error (its distance from the unpruned layer) by a median of
  33%. Every setting comes from
  the earlier releases of this recipe; none was tuned on this model, and no coding score was used during training.

The extra prediction block used by llama.cpp's optional `--spec-type draft-mtp` speed-up is removed; everything
else outside the experts is unchanged.

## Evaluation details

- **LiveCodeBench:** LiveCodeBench's own prompt, answer extraction and grader on 130 easy and medium contest
  problems from its first three releases, served by llama-server with 16 parallel requests and the settings above.
  The comparison, its rule for calling a winner and the problem list were fixed in advance in a file whose hash was
  recorded, before either build answered any of these problems. McNemar's test, a standard check for paired results,
  gives p = 0.0003.
- **A first check on 64 other problems,** each run twice with different seeds: 84 against
  61 solved out of 128, +18 points (95% range +8 to +29). The
  test on the 130 problems ran only because this check came out positive.
- **HumanEval+ and MBPP+:** the same server settings and redraw rule, answers cleaned to the code and scored with
  EvalPlus (a problem counts when both its basic and its extra tests pass).
- **Completeness:** every run finished every problem; a request that failed was sent again until it succeeded.
- **One run per problem for each build on the 130 problems:** the 95% ranges show how much a result could move with a
  different set of problems; they do not include the randomness of generating again.

## Things to know

- Only coding was measured. Agentic coding, tool calls, long-context use, image input, general knowledge and other
  languages were not, and may change more than coding.
- No image-input (mmproj) file is included, so this build is text only.
- Memory was measured on an NVIDIA DGX Spark, where the CPU and GPU share one memory pool, not on a separate 10 GB
  card. By that measurement a 10 GB card has 1.2 GB to spare at 32K; a display on the same card
  uses part of that.
- LM Studio and Ollama have not been tested.

## Intended use and disclaimer

- **What it is for.** Local use, research on expert pruning, and software development.
- **Behavior can differ from the original.** Removing experts can change how the model answers, including when
  it declines a request. Safety behavior was measured only where this card reports it.
- **What it must not be used for.** Anything unlawful where you are, or anything meant to cause harm, including
  malware, unauthorized access to computer systems, fraud, harassment, or weapons.
- **Building on it.** Any app or service built on it needs its own safeguards and must follow the laws that apply
  to it.
- **No warranty and no liability.** Provided "as is" under the model's license, without warranty of any kind. The
  author is not liable for how it is used or for anything it produces.
- **Personal project.** Made and published in a personal capacity. Not affiliated with, endorsed by or made on
  behalf of any employer.

## License and attribution

Unofficial community derivative of [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), pruned from
[unsloth's GGUF quantizations](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (revision `85a51187`); not affiliated
with or endorsed by Qwen or Unsloth. Apache License 2.0, the license both source repositories declare; `LICENSE` is
the file from Qwen's repository.
