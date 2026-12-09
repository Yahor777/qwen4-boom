# Phase 8 reproduction — reference-correct replacement и mixed-rate PLE

Все команды выполнялись из `/home/ubuntu/repos/qwen4-boom` на исследовательской Tesla T4. Они не являются воспроизводимым RX570/Polaris benchmark.

## Предварительные условия

- ветка: `devin/phase8-reference-correct-validation`;
- controlled core: `/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`, sha256 `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`;
- BF16 PLE: `/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf`, sha256 `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`;
- локальный research-only llama.cpp: `/home/ubuntu/repos/llama.cpp`, base `8b8662c3707ca0b23bfb8ff69096d34e089e8b3d`;
- полный research diff сохранён как `experiments/phase8/reference_correct/llama_cpp_research.patch`, sha256 `382c7500d78d5f08cd3b56f22702331011abd3030610064ac041f471d0619807`;
- CUDA build: `/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-perplexity` и `llama-imatrix`.

Минимальное воспроизведение research-only llama.cpp instrumentation:

```bash
cd /home/ubuntu/repos/llama.cpp
git checkout 8b8662c3707ca0b23bfb8ff69096d34e089e8b3d
git apply /home/ubuntu/repos/qwen4-boom/experiments/phase8/reference_correct/llama_cpp_research.patch
cmake -B build-cuda -DGGML_CUDA=ON
cmake --build build-cuda --target llama-perplexity -j8
cmake --build build-cuda --target llama-imatrix -j8
cd /home/ubuntu/repos/qwen4-boom
```

Phase8 expert replacement также использует precomputed Phase6/7 controlled artifacts в `/home/ubuntu/data/phase6_downstream` и `/home/ubuntu/data/phase7_actual_residuals`: `ref_l10.kld`, probe references, layer10 activation/router dump, QMoE/direct residuals и BF16 weight/Hessian caches. При их отсутствии сначала воспроизведите соответствующие Phase6/Phase7 commands из `research/phase7/actual_residuals/REPRODUCE.md`; Phase8 scripts intentionally не пересоздают эти большие artifacts незаметно.

Полный BF16 checkpoint не скачивался. Большие residual/debug/reference tensors не коммитятся; пути ниже относятся к локальному `/home/ubuntu/data/phase8_reference`.

## 1. Native IQ3 capture и reference-correct expert replacement

```bash
python3 experiments/phase8/reference_correct/capture_native_iq3.py
python3 experiments/phase8/reference_correct/export_reference_correct_residuals.py
python3 experiments/phase8/reference_correct/run_expert_replacement.py --chunks 5 --budget-s 150
```

Ключевое исправление Phase 8: raw activation rows из llama parallel microbatch не находятся в corpus order. `export_reference_correct_residuals.py` переставляет их по проверенной формуле перед вычислением candidate outputs и residuals.

Replay formula:

```text
delta = y_candidate - y_native_IQ3_captured
```

Таким образом replay заменяет native routed mixture output candidate tensor в isolated teacher-forced intervention. Это не integrated codec и не autoregressive generation test.

## 2. Независимый balanced corpus

```bash
python3 experiments/phase8/reference_correct/build_independent_corpus.py
```

По умолчанию builder использует committed deterministic domain slices и не обращается к live Wikipedia. `--refresh` нужен только для намеренной регенерации upstream source text. Итоговый файл: `data/phase8/independent_domains/phase8_balanced_corpus.txt`, sha256 `d5f4acccc6cc9716c32de92d5e4263d50c2c84f610f44eca9849f007886d1d88`.

Каждый из 7 доменов занимает ровно 512 tokenizer tokens. В llama perplexity scored positions получилось ровно 255 на домен. Exact 32-token shingle overlap с прежними domain sources равен нулю для всех доменов.

## 3. Mixed-rate PLE validation

Сначала генерируется exact controlled reference и row dump:

```bash
python3 experiments/phase8/reference_correct/run_mixed_ple_validation.py --chunks 7 --budget-s 330
```

При первом запуске скрипт сам создаёт `/home/ubuntu/data/phase8_reference/mixed_ple/reference/phase8_ref.kld` и `ple_rows.csv`, затем выполняет все arms:

- exact BF16 PLE control;
- Scalar1;
- Scalar2;
- combined7/combined10/combined42;
- equal-byte random7/random10/random42.

При первом запуске validation script автоматически вызывает `build_mixed_ple_allocations.py` после reference row dump. Этот builder при необходимости извлекает frozen PR24 selector artifacts из pinned commit `3b33ae56a1b7bf3fc8c47458c8be08515c690797` и проверяет их sha256. Повторный ручной запуск необязателен:

```bash
python3 experiments/phase8/reference_correct/build_mixed_ple_allocations.py
```

Python/runtime quantization equivalence:

```bash
python3 experiments/phase8/reference_correct/check_mixed_ple_runtime_equivalence.py
```

Результат на 512 sampled unique rows: 100% exact rows, 0 mismatched scalar positions.

## 4. Router diagnostic

```bash
python3 experiments/phase8/reference_correct/capture_mixed_router_changes.py
```

Если capture уже существует и нужно только пересобрать npz/summary:

```bash
python3 experiments/phase8/reference_correct/capture_mixed_router_changes.py --load-only
```

Baseline сравнивается с frozen combined10. Routing не замораживался. `ROUTER_CHANGES.npz` содержит raw llama-imatrix parallel-microbatch row order; baseline и perturbed arrays точно row-aligned.

## 5. Consolidated audit

```bash
python3 experiments/phase8/reference_correct/make_phase8_audit.py
```

Создаёт:

- `results/phase8/reference_correct/REFERENCE_CORRECTNESS.json`;
- `results/phase8/reference_correct/GPU_ENVIRONMENT.json`;
- `results/phase8/reference_correct/DATA_AUDIT.json`.

## 6. Проверки

```bash
python3 -m pytest tests/test_phase8_reference_correct.py -q
```

## Ограничения воспроизводимости

- Teacher-forced replay является isolated intervention, не end-to-end integrated compressed runtime.
- PLE validation является controlled surrogate `IQ3_XXS core + patched PLE`, не full-BF16 proof.
- `llama-imatrix` дополнительно вычисляет statistics после activation capture; wall accounting консервативно включает весь процесс.
- ΔNLL/PPL чувствительны к хвостовым logits у boundary tokens: exact-control показывает mean ΔNLL 0.033 при почти нулевом KLD из-за очень маловероятных boundary target tokens. KLD/top1 являются основными метриками gate.
