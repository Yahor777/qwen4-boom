# Phase 2D — архитектурные и hardware alternatives

Дата: 2026-12-08. Ветка: `devin/phase2d-architecture-alternatives`.

## 0. Scope и evidence discipline

Работа выполнена CPU-only как аналитический расчёт по уже измеренным artifacts репозитория и маленьким metadata/source files. Полный checkpoint не скачивался, GPU не использовался, training не запускался. Детерминированные arithmetic inputs/outputs воспроизводятся через `research/phase2d/calculate_budgets.py` и записаны в `research/phase2d/budget_calculations.json`.

Различаются:

- **local measured**: числа, измеренные или посчитанные из artifacts этого репозитория;
- **source/config exact**: точные формы и поля checkpoint/config;
- **publication claim**: внешние заявления, не воспроизведённые здесь;
- **hypothesis/model**: математическая оценка или предположение, требующее эксперимента.

GB ниже — decimal gigabytes, GiB — binary. Контекст 1M означает config maximum \(1{,}048{,}576\) tokens, не \(10^6\).

## 1. Executive verdict

### A. Strict target

Исходная цель:

- model storage ≤10 GB;
- RAM ≤2 GiB;
- VRAM ≤3 GiB;
- CPU ≤2 cores;
- SSD ≤100 MB/s;
- 100+ accepted tokens/s;
- context 128K–1M.

**Verdict: NO-GO даже как architecture-level direction для strong local model на этом железе.**

Это уже не только compression problem. Одновременно ломаются четыре независимых constraint:

1. **compute**: примерно 3B active parameters/token текущей модели означает порядка 6 GFLOP/token. Для 100 tok/s нужно около 600 GFLOPS полезного arithmetic; даже idealized 128–256 GFLOPS для двух Zen3-like AVX2 cores ниже в 2.3–4.7 раза до dequantization, attention, routing и memory stalls.
2. **memory bandwidth**: current compressed active-weight traffic в unbatched decode около **2.292 GB/verified token** без учёта attention cache. На theoretical DDR4-3200 dual-channel 51.2 GB/s это всего **22.3 tok/s weight-only upper bound**; на RX570 224 GB/s — **97.7 tok/s weight-only upper bound**. Speculative/batched verification может переиспользовать веса, но не уменьшает arithmetic per verified position и не имеет measured acceptance benefit здесь.
3. **SSD/cache**: measured/optimistic expert traffic остаётся порядка 30–90 MB/token вместо необходимых <1 MB/accepted token.
4. **long context memory/traffic**: stock full KV/cache занимает 2.578 GiB при 128K и 20.625 GiB при 1M в BF16; даже q4/q2 не решает indexer scan и model residency одновременно.

Strict target можно приблизить только моделью класса порядка 0.5–1B active parameters или экстремально sparse/linear architecture с качеством, не comparable к strong 35B/3B-active model. Это уже другая цель, а не compressed Qwen4-35B-A3B.

### B. Actual PC profile

Ryzen 5 5600 + RX 570 8GB + 24GB RAM существенно реалистичнее strict target, но **не даёт подтверждённого пути к 100+ tok/s для текущей Qwen4 архитектуры**:

- 24GB RAM позволяет в принципе держать compressed text core + low-bit PLE и q4/q8 KV для 128K, но это marginal residency;
- 8GB VRAM не вмещает current compressed core; нужна hybrid CPU/GPU split с PCIe traffic;
- unbatched weight-only upper bound RX570 для current compressed active bytes около 97.7 tok/s до всех overheads, поэтому практический single-stream 100+ не следует ожидать;
- наиболее реалистичный путь — **не post-hoc compression**, а smaller distilled/trained hybrid model или substantially restructured MoE.

**Рекомендация:** прекратить попытку достичь strict target именно с текущей Qwen4. Исследовать три направления ниже, но с честным re-scoping: strong local model на actual PC — это скорее distilled/retrained smaller hybrid model с интерактивной скоростью, которую нужно измерить, и 32K–128K useful context, а не 100+ tok/s и 1M context. Любые числа tok/s здесь являются upper-bound/model estimates, не measurements.

## 2. Точная baseline decomposition

### 2.1 Architecture facts

Из `results/model_inventory.json` и `research/MODEL_ARCHITECTURE.md`:

- 40 language layers;
- layout: 30 Gated DeltaNet/linear-attention layers + 10 full-attention layers, full attention every 4th layer;
- hidden size 2048;
- full attention: 16 query heads, 2 KV heads, head dim 256;
- QSA indexer: 4 heads, indexer head dim128, 1 indexer KV head, compression ratio4, budget2048 tokens;
- linear attention: 32 value heads, 16 key heads, head dim128;
- MoE: 256 routed experts/layer, top8 active + one shared expert;
- expert intermediate size512;
- PLE: 160,003,584 rows ×128 BF16 components;
- max position embeddings: 1,048,576.

Cache semantics проверены по `huggingface/transformers` main commit `792ede79eb2321ebc15150ff5774f340d6525848`: full-attention layer сохраняет full K/V cache, а QSA indexer отдельно хранит compressed key groups и выбирает top-budget indices. Sparse budget уменьшает attention compute и число читаемых full K/V positions, но **не устраняет хранение full KV и compressed indexer stream**.

### 2.2 Compressed GGUF tensor accounting

Из byte-exact `results/phase2/core_gguf_tensor_sizes.json`:

| component | decimal GB | GiB | note |
|---|---:|---:|---|
| main routed experts L0–39 | 12.108956 | 11.277344 | 3.007 effective bits/param |
| MTP routed experts blk40 | 0.452985 | 0.421875 | unused в прежних llama.cpp runs |
| MTP non-expert blk40 | 0.033807 | 0.031486 | optional speculative subsystem |
| token embedding | 1.017119 | 0.947266 | lookup only, не full read/token |
| linear attention weights | 0.645094 | 0.600791 | dense per-token execution |
| lm head | 0.417178 | 0.388527 | full vocab projection |
| hyper-connections | 0.361923 | 0.337067 | dense per-token execution |
| full attention/indexer weights | 0.221411 | 0.206205 | dense per-token execution |
| shared experts | 0.134021 | 0.124817 | dense per-token execution |
| routers | 0.083886 | 0.078125 | dense per-token execution |
| PLE projections excluding table | 0.042107 | 0.039215 | table отдельно |
| output hyperconn | 0.008421 | 0.007843 | small |
| **total core incl. MTP** | **15.526907** | **14.460559** | current IQ3_XXS artifact |
| **core excl. all MTP** | **15.040115** | **14.007199** | text-generation-only lower bound |

В прежних документах 12.562 GB называлось “routed experts”; это sum main routed 12.109 + MTP routed 0.453. Для actual text generation без MTP правильнее использовать main routed 12.109 GB. Все числа выше — tensor payload bytes из inventory; GGUF container metadata и tokenizer overhead не включены. Фактический core artifact был около 15.538 GB, то есть overhead порядка 11 MB, и он тоже должен входить в настоящий 10 GB budget.

### 2.3 PLE table exact sizes

PLE table: \(160{,}003{,}584\) rows.

| representation | bytes/row | decimal GB | GiB | quality status |
|---|---:|---:|---:|---|
| BF16 | 256 | 40.960918 | 38.147827 | reference artifact |
| scalar 2-bit + BF16 scale | 34 | 5.440122 | 5.066508 | WikiText +1.13/1.21% в разных probes, но math hidden degradation |
| scalar 1-bit + BF16 scale | 18 | 2.880065 | 2.682269 | severe math degradation in small probes |
| VQ4D 16 bytes/row | 16 | 2.560057 | 2.384239 | tensor surrogate only; insufficient quality evidence |

## 3. Exact storage budgets

### 3.1 Current best measured/confirmed candidate

Best confirmed quality/size candidate из Phase 2B/2C:

- IQ3_XXS core incl. MTP + scalar2 PLE: **20.967 GB**;
- WikiText heldout surrogate PPL +1.21%;
- no complete broad-capability proof;
- strict target exceeded by **10.967 GB**, около **2.10×**.

Если исключить MTP entirely, тот же состав занимает **20.480 GB**, всё ещё 2.05× target. MTP removal помогает немного, но не является решением.

Nominal minimal low-bit assembly:

| variant | core excl. MTP | PLE | total | comment |
|---|---:|---:|---:|---|
| VQ4D PLE | 15.040115 | 2.560057 | **17.600173 GB** | insufficient quality evidence |
| scalar1 PLE | 15.040115 | 2.880065 | **17.920180 GB** | severe math degradation evidence |
| scalar2 PLE | 15.040115 | 5.440122 | **20.480237 GB** | best confirmed-ish quality, but target fail |

Следовательно PLE compression необходим, но недостаточен.

### 3.2 Expert budget inside 10 GB

При сохранении current non-expert core excluding MTP (2.931160 GB) и без metadata overhead:

\[
B_{experts}=10-B_{PLE}-B_{nonexpert}.
\]

| PLE representation | expert budget GB | effective bits/param for 32,212,254,720 expert params |
|---|---:|---:|
| VQ4D 2.560 GB | 4.508783 | **1.120 bits/param** |
| scalar1 2.880 GB | 4.188776 | **1.040 bits/param** |
| scalar2 5.440 GB | 1.628719 | **0.404 bits/param** |

Это совпадает с Phase 2C выводом: нужен примерно 1.03–1.11 effective bits/param при aggressive PLE. Current compressed main experts уже 3.007 bits/param. Нужен ещё множитель около **2.7–2.9×** после уже aggressive quantization.

### 3.3 Expert count/width reduction storage table

Baseline expert parameter count for 256 experts across 40 layers: exactly 32,212,254,720 parameters from tensor shapes. Idealized storage без metadata:

\[
B(E,w,b)=32{,}212{,}254{,}720\cdot\frac{E}{256}\cdot w\cdot\frac{b}{8},
\]

где \(E\) — число experts, \(w\) — width fraction, \(b\) — bits/param.

| architecture | 4 bits | 3 bits | 2 bits | 1 bit |
|---|---:|---:|---:|---:|
| E256, full width | 16.106 | 12.080 | 8.053 | 4.027 |
| E128, full width | 8.053 | 6.040 | 4.027 | 2.013 |
| E64, full width | 4.027 | 3.020 | 2.013 | 1.007 |
| E32, full width | 2.013 | 1.510 | 1.007 | 0.503 |
| E64, half width | 2.013 | 1.510 | 1.007 | 0.503 |
| E32, half width | 1.007 | 0.755 | 0.503 | 0.252 |

Примеры nominal total с non-expert excl. MTP 2.931 GB и VQ4D PLE 2.560 GB:

| hypothetical trained architecture | expert storage | nominal total | fits 10 GB |
|---|---:|---:|---|
| E64 full width, 3-bit | 3.020 | **8.511 GB** | yes |
| E128 full width, 2-bit | 4.027 | **9.518 GB** | yes |
| E64 half width, 3-bit | 1.510 | **7.001 GB** | yes |
| E32 half width, 4-bit | 1.007 | **6.498 GB** | yes |

Это storage-only results. Они **не** являются quality evidence.

Важно: reducing expert count alone уменьшает storage и cache working set, но не уменьшает cold active bytes/token, если размер expert и top8 не изменились: читаются всё те же 8 full-size experts. Для memory bandwidth и compute нужно также уменьшать expert width, top-k или dense active dimensions. Post-hoc Phase 2B уже показал catastrophic errors для cheap width/top-k reduction.

### 3.4 Realistic memory residency

Residency отличается от storage: часть модели может оставаться на SSD, но тогда применяются SSD/PCIe/cache limits. Числа ниже — numerical capacity before OS, allocator, runtime workspaces, graphics driver и activation temporaries.

| scenario | compressed weights+PLE | + q4 KV 128K/state | strict 2+3 GiB | actual 24GB RAM + 8GB VRAM |
|---|---:|---:|---|---|
| current text core excl. MTP + VQ PLE | 16.391 GiB | **17.155 GiB** | impossible; даже non-expert+PLE ≈5.114 GiB уже превышают combined 5 GiB без experts | RAM capacity numerically feasible but tight; VRAM-only impossible; hybrid offload mandatory |
| current text core excl. MTP + scalar2 PLE, best confirmed-ish quality | 19.074 GiB | **19.837 GiB** | impossible | RAM capacity possible only with little headroom for OS/runtime; VRAM-only impossible; hybrid offload mandatory |
| trained E64 full-width 3-bit + VQ PLE | 7.927 GiB | **8.690 GiB** | impossible as full residency | does not fit 8GB VRAM with runtime/KV; feasible RAM-resident, hybrid split still needed for GPU compute |
| trained E64 half-width 3-bit + VQ PLE | 6.520 GiB | **7.284 GiB** | impossible as full residency | near VRAM capacity but impractical after runtime; realistic as RAM/hybrid resident |
| trained E32 half-width 4-bit + VQ PLE | 6.052 GiB | **6.815 GiB** | impossible as full residency | potentially VRAM-near-resident after engineering, but quality entirely unproven |
| distilled 1–2B hybrid student | roughly 0.5–1.0 GiB weights at 4bit before metadata | architecture-dependent | numerical capacity possible | most plausible actual-PC residency path |

Для 1M добавьте ещё примерно 4.922 GiB к q4 KV cost относительно 128K: q4 KV+BF16 indexer grows from 0.703 GiB to 5.625 GiB. Поэтому even scenarios that look close at128K cease to be realistic at1M without attention memory redesign/offload.

Вывод по residency: strict target требует streaming/no-full-residency почти для любой strong-model architecture, а значит SSD bandwidth становится hard gate. Actual PC может держать current compressed model mostly in RAM или future reduced model in RAM/VRAM hybrid, но this does not solve compute and memory bandwidth.

## 4. KV/cache memory at 128K and 1M

### 4.1 Exact stock full-attention KV

Per full-attention layer per token:

\[
B_{KV/layer/token}=2\text{ KV tensors}\times2\text{ KV heads}\times256\text{ dim}\times2\text{ bytes}=2048\text{ bytes}.
\]

Across 10 full-attention layers:

\[
B_{KV/token}=20{,}480\text{ bytes}.
\]

QSA compressed indexer additionally stores one BF16 128-dim compressed key per group of 4 tokens per full-attention layer:

\[
B_{index/token}=10\cdot\frac{128\cdot2}{4}=640\text{ bytes}.
\]

Total stock persistent cache stream:

\[
B_{cache/token}=21{,}120\text{ bytes}
\]

plus small tails and constant linear-attention state.

### 4.2 Capacity table

Quantization table below quantizes full K/V but conservatively leaves indexer compressed states BF16; per-row/group scales and allocator overhead ignored, so q4/q2 entries are optimistic lower bounds.

| context | cache type | BF16 | q8 KV | q4 KV | q2 KV |
|---|---|---:|---:|---:|---:|
| 128K =131,072 | full KV only | 2.500 GiB | 1.250 GiB | 0.625 GiB | 0.3125 GiB |
| 128K | KV + BF16 indexer | **2.578 GiB** | **1.328 GiB** | **0.703 GiB** | **0.391 GiB** |
| 1M =1,048,576 | full KV only | 20.000 GiB | 10.000 GiB | 5.000 GiB | 2.500 GiB |
| 1M | KV + BF16 indexer | **20.625 GiB** | **10.625 GiB** | **5.625 GiB** | **3.125 GiB** |

Constant Gated DeltaNet state is much smaller and does not scale with context:

- recurrent state: \(30\cdot32\cdot128\cdot128\) fp32 = **60 MiB**;
- linear conv states: about **1.875 MiB**;
- PLE short conv/context: about **0.141 MiB**;
- total constant state: about **62 MiB**, before runtime padding/copies.

### 4.3 Attention cache traffic per generated token

Even though QSA reads only about 2048 selected full-KV positions per full-attention layer, indexer must score compressed groups over the whole retained context. First-order bytes/token:

\[
B_{attn-scan/token}=L_{ctx}\cdot640 + 2048\cdot20{,}480.
\]

| context | indexer scan | selected BF16 KV read | total attention-cache traffic/token |
|---:|---:|---:|---:|
| 128K | 80 MiB | 40 MiB | **120 MiB/token** |
| 1M | 640 MiB | 40 MiB | **680 MiB/token** |

At 100 tok/s this is 12 GB/s and 68 GB/s respectively **only for attention cache**, before model weights, activations, dequantization and output head. For 1M it alone exceeds theoretical DDR4-3200 bandwidth. Reducing full-KV precision does not reduce BF16 indexer scan; indexer quantization/redesign is separately necessary.

### 4.4 KV consequences

- Strict RAM+VRAM combined is 5 GiB. q4 KV at128K (0.703 GiB) fits numerically, but leaves almost no room for model weights/runtime. q2 KV at1M (3.125 GiB) almost consumes the whole combined budget even before weights.
- Actual PC can hold q4/q8 128K KV in RAM/VRAM numerically, but current model weights already consume most of 24GB if RAM-resident.
- 1M q4 cache (5.625 GiB) is possible as raw capacity on actual PC, but attention scan traffic and prefill cost remain severe.
- Evicting non-selected KV or storing only compressed memory is an architecture change, not a free exact optimization: future queries may select tokens not chosen earlier. Any such policy must be validated on long-context retrieval and broad generation.

## 5. Weight bandwidth, SSD and compute budgets

### 5.1 Current compressed active-weight traffic per token

Using current compressed GGUF byte sizes and counting a weight read once per token:

| component | decimal GB/token | note |
|---|---:|---|
| dense layer weights | 1.496863 | linear attention, full attention/indexer, hyperconn, shared expert, routers, PLE projections |
| lm head | 0.417178 | full vocabulary projection |
| routed experts, top8 across 40 layers | 0.378405 | 360.9 MiB, before considering SSD cache hits |
| **total active compressed weights** | **2.292446** | excludes attention cache, activations, dequant temporaries |

Cache hits reduce SSD traffic, but **do not eliminate memory bandwidth**: a cached/resident weight must still be read from RAM/VRAM to compute. Таблица описывает unbatched single-stream autoregressive token. Continuous batching или speculative verification могут переиспользовать веса между positions и снизить effective weight bytes/accepted token, но они не уменьшают arithmetic per verified position, а acceptance/traffic benefit для этой модели не измерен.

### 5.2 First-order bandwidth ceilings

These are upper bounds, not measurements:

| pathway | assumed bandwidth | weight-only ceiling at 2.292 GB/token | verdict for 100 tok/s |
|---|---:|---:|---|
| DDR4-3200 dual channel theoretical | 51.2 GB/s | **22.3 tok/s** | impossible |
| RX570 memory theoretical | 224 GB/s | **97.7 tok/s** | already below 100 before overhead |
| PCIe 3.0 x16 theoretical | ~15.75 GB/s | depends on copied bytes; expert-only copy gives ~41.6 tok/s | impossible if experts copied/token |
| strict SSD | 0.1 GB/s | 0.0435 tok/s if all active weights streamed | impossible |

For comparison, prior measured/optimistic SSD results for routed experts only:

- cross-window LRU batch32: 89.56 MB/token at1 GiB cache → 1.12 tok/s bandwidth-only;
- cross-window LRU batch32: 33.23 MB/token at4 GiB cache → 3.01 tok/s;
- repeated second-pass cached replay: still 29.88–89.39 MB/token;
- required for 100 tok/s at100 MB/s: <1 MB/accepted token total SSD traffic.

Thus even perfect RAM residency would not give strict target; SSD streaming is much worse.

### 5.3 Compute ceilings

Approximate current active arithmetic: official/model-inventory class ~3B active params/token, hence rough \(2N\approx6\) GFLOP/token for matrix multiplication only.

| hardware path | idealized arithmetic capability | upper tokens/s at 6 GFLOP/token | interpretation |
|---|---:|---:|---|
| strict 2 Zen3-like AVX2 cores at ~4 GHz | 128–256 GFLOPS theoretical SIMD range | **21–43 tok/s** | impossible even before dequant/attention/memory stalls |
| Ryzen 5 5600 all 6 cores | 384–768 GFLOPS theoretical range | **64–128 tok/s** | borderline only in impossible zero-overhead arithmetic model |
| RX570 public class-scale FP32 peak | ~5.1 TFLOPS | **850 tok/s arithmetic-only** | not a practical prediction; memory/residency/dequant dominate |

The RX570 arithmetic number must not be interpreted as achievable LLM throughput: Polaris has no modern tensor-core/int8 acceleration path comparable to newer GPUs, practical Vulkan kernels are unmeasured, and the memory/residency bounds above are already binding.

### 5.4 Prefill cost for long context

Using the same rough 6 GFLOP/token active arithmetic:

| prefill length | approximate arithmetic | ideal RX570 peak lower bound | strict 2-core theoretical range |
|---:|---:|---:|---:|
| 128K | 0.786 PFLOP | ~154 s at impossible 100% utilization | ~0.85–1.71 h |
| 1M | 6.291 PFLOP | ~20.6 min at impossible 100% utilization | ~6.83–13.65 h |

These are arithmetic lower bounds, not predictions. Real attention top-k/indexing, memory traffic, dequantization, kernel efficiency and PCIe/offload make practical cost higher.

## 6. Alternative 1 — knowledge distillation into a smaller model

### Mechanism

Train a smaller student to imitate Qwen4 logits/hidden states/outputs. Possible student shapes:

1. dense small transformer;
2. hybrid linear/sparse attention transformer;
3. smaller MoE with fewer/narrower experts;
4. task/domain-specific student rather than full-capability general model.

### Storage and hardware implications

Idealized weights-only storage/traffic for dense student parameters \(S\):

| student active/total params | 4-bit storage | 2-bit storage | memory traffic at 100 tok/s, 4-bit | arithmetic at 100 tok/s |
|---:|---:|---:|---:|---:|
| 0.5B | 0.25 GB | 0.125 GB | 25 GB/s | 100 GFLOPS |
| 1B | 0.50 GB | 0.25 GB | 50 GB/s | 200 GFLOPS |
| 2B | 1.00 GB | 0.50 GB | 100 GB/s | 400 GFLOPS |
| 3B | 1.50 GB | 0.75 GB | 150 GB/s | 600 GFLOPS |
| 4B | 2.00 GB | 1.00 GB | 200 GB/s | 800 GFLOPS |

Interpretation:

- strict storage is easy for a 1–3B student;
- strict compute remains the blocker: even idealized two cores are around the arithmetic scale of a 0.5–1B model before all overhead;
- actual RX570 memory bandwidth makes 2–3B low-bit students theoretically much more plausible than current Qwen4, but not measured;
- if the student uses standard full attention, long-context KV can dominate. Example 24 layers ×4 KV heads×128 dim BF16 costs 48 KiB/token, i.e. **6 GiB at128K** and **48 GiB at1M**. Therefore the student must preserve/design hybrid sparse/linear attention; dense distillation alone is insufficient for the context target.

### Training resource estimate

Simple first-order training compute model:

\[
C\approx N\left(6S+2A\right),
\]

where \(N\) is training tokens, \(S\) student params in billions, \(A\approx3\) teacher active params in billions, and the bracket is GFLOP/token. \(6S\) is a standard forward+backward approximation and \(2A\) is teacher inference. This omits optimizer, pipeline overlap, activation recomputation, data loading and inefficiency.

| student | tokens | idealized total compute | hours at sustained 1 PFLOP/s | hours at sustained 8 PFLOP/s |
|---:|---:|---:|---:|---:|
| 1B | 10B | 120 EFLOP | 33.3 h | 4.2 h |
| 2B | 10B | 180 EFLOP | 50.0 h | 6.2 h |
| 3B | 10B | 240 EFLOP | 66.7 h | 8.3 h |
| 1B | 100B | 1200 EFLOP | 333.3 h | 41.7 h |
| 2B | 100B | 1800 EFLOP | 500.0 h | 62.5 h |
| 3B | 100B | 2400 EFLOP | 666.7 h | 83.3 h |

These are idealized lower-bound scale estimates, not quotes or measurements. Serious general-capability distillation may require even more tokens and multiple evaluation iterations.

Memory/resources:

- BF16 weights + fp32 master + Adam m/v + gradients are roughly \(16\)–\(18S\) bytes before activations. For a 2B student this is already about 32–36GB before activations and teacher.
- Offline full-vocab logits are impractical: \(248{,}320\cdot2\) bytes ≈0.497 MB/token, so 1B tokens would be ~496.6TB. Training must stream teacher logits online or use heavily truncated/top-k distillation with additional approximation.
- RX570/24GB local machine is not a realistic serious distillation platform. This requires rented/cluster GPU time or an already available institutional GPU. That is a resource constraint, not a paid API issue.

### Quality risk

Publication claims about distillation/BitNet/low-bit students are not evidence for Qwen4 capability preservation. Main risks:

- loss of rare expert behaviors and long-tail knowledge;
- loss of long-context retrieval/copying;
- math/code degradation hidden by aggregate PPL;
- PLE/ngram lexical behavior may not transfer to a standard student;
- multilingual quality requires broad data, not WikiText-only.

### Verdict

**Most promising long-term direction for actual PC**, but not compatible with strict 100+/1M target at current constraints. It is expensive training/architecture work, not a compression patch.

## 7. Alternative 2 — MoE expert count/width reduction

### Variants

1. reduce number of stored experts \(E\);
2. prune/merge whole experts;
3. reduce expert intermediate width;
4. reduce active top-k;
5. train a smaller MoE from the start with fewer/narrower experts.

### Local measured evidence

Post-hoc evidence is negative:

- width256 per expert (2× reduction) causes **39–57%** routed-output error;
- width128 (4× reduction) causes **55–73%** routed-output error;
- fixed top-k6 already gives **18–33%** routed-output error;
- Agent3 heldout screens found no usable shared cross-expert weight basis/dictionary/delta structure;
- pairwise expert cosine is near zero, so naive merging is unsupported.

External publication claims about REAP/HOPE/RAZOR/TENP/Fisher-MoE suggest training-free or lightly calibrated structural pruning can work on some models, but they are not reproduced for Qwen4-35B-A3B and do not override local negative measurements.

### Systems effect

- reducing \(E\) linearly reduces storage and improves cache occupancy;
- it does not reduce compute if top8 and expert width are unchanged;
- reducing width reduces storage, memory traffic and compute per active expert;
- reducing top-k reduces compute/traffic but not stored bytes;
- a trained architecture can combine all three, unlike post-hoc truncation.

### Resource requirements

A credible version needs:

- broad calibration activation capture across domains;
- router-aware training/fine-tuning;
- protection of rare “super experts” or functional outliers;
- downstream quality evaluation, not only layer Frobenius error;
- likely GPU training time comparable to a substantial fine-tune, though cheaper than full distillation from scratch.

### Verdict

**Promising only as training-aware joint expert-count/width/top-k redesign.** Cheap post-hoc reduction is **NO-GO** by local measurements. For strict target it is insufficient unless dense attention/MLP/output head are also reduced.

## 8. Alternative 3 — training-aware quantization

### What changes versus current state

Current IQ3_XXS/GSQ-RCO core is already aggressive post-hoc/mixed quantization. Training-aware quantization would optimize quantized weights against downstream loss instead of local tensor error:

- QAT or quantization-aware fine-tuning;
- learned codebooks/transformations;
- BitNet-style low-bit retraining;
- mixed precision for sensitive channels/experts/PLE rows.

### Storage ceiling

If experts alone reach 1-bit average, main expert storage is about **4.027 GB**. Together with non-expert excl. MTP 2.931 GB and VQ4D PLE 2.560 GB, nominal total is **9.518 GB**. This is exactly why 1-bit experts are mathematically important. At 1.58 bits the same total becomes about **11.85 GB**, so 1.58-bit alone is insufficient without expert reduction or smaller non-expert/PLE parts.

### Quality and resource assessment

- Publication claims for BitNet/BitDistill/BTC-like methods show low-bit models can exist when trained/adapted, but they are not reproduced here and do not prove general-capability preservation of Qwen4.
- QAT requires backprop through the model or student, broad calibration data and downstream loss; it is not a cheap calibration-only export.
- Full-model QAT on 35B-scale teacher weights is beyond actual local PC. Layerwise sequential fine-tuning is cheaper but risks error compounding.

### Verdict

**Necessary component but not standalone sufficient.** Even perfect 1-bit expert quality would still leave strict compute, memory bandwidth, KV and SSD/cache problems. Best used jointly with expert reduction or a smaller distilled student.

## 9. Alternative 4 — KV-cache quantization and attention redesign

### KV quantization

Quantizing stock full KV:

- q8 at128K: 1.328 GiB including BF16 indexer;
- q4 at128K: 0.703 GiB;
- q4 at1M: 5.625 GiB;
- q2 at1M: 3.125 GiB.

Publication experience generally suggests q8/q4 KV can be relatively mild in many transformers, but this is **not measured here**. Qwen4 QSA has an additional risk: quantization error in indexer keys can alter top-k selection, causing nonlinear long-context retrieval failures rather than smooth degradation.

### Attention redesign options

1. **Exact-stock sparse attention**: keep full KV and compressed indexer, use top2048. Highest fidelity, worst memory.
2. **Quantized KV + quantized indexer**: reduces memory/traffic, post-hoc calibration possible, quality unmeasured.
3. **Evict/offload non-selected KV**: reduces residency; approximate if future selections need evicted tokens. SSD traffic may become large.
4. **Compressed memory/landmark tokens**: store compressed representations instead of full KV; requires training/fine-tuning.
5. **More linear-attention layers / fewer full-attention layers**: reduces KV scaling, but changes model quality and requires training.
6. **Retrieval-style long context**: chunk documents and retrieve instead of insisting on full attention over 1M. This is a system-level redesign and often the most practical local answer, but it is not equivalent full-context capability.

### Resources

- q8/q4 KV calibration: comparatively cheap; needs long-context retrieval probes, not full training.
- compressed/evicted attention: moderate-to-expensive fine-tuning and careful evaluation.
- architecture redesign toward more linear attention: expensive training/distillation.

### Verdict

**Necessary for 128K–1M feasibility**, especially on actual PC. It cannot rescue strict target alone because model weights and compute already fail. For practical use, retrieval/hierarchical context may be more realistic than exact 1M full-context semantics.

## 10. Alternative 5 — reduce/replace PLE subsystem

### Current position

PLE table dominates original storage but not runtime bandwidth after compression. Local evidence:

- scalar1/VQ-sized representations fit 2.56–2.88 GB numerically;
- scalar1 math-domain degradation is severe in small probes;
- scalar2 also shows hidden math degradation relative to BF16 in broader probes;
- aggregate WikiText underestimates domain-specific damage;
- PLE lookup streaming is not the main runtime bottleneck.

### Replacement paths

1. **Remove PLE entirely**: saves the whole table, but quality impact unknown. It may harm lexical memory, exact copying, math digits and rare token behavior. This must be measured before use.
2. **Shrink hash vocab/table size**: linear storage reduction, but collisions and missing ngrams change behavior; needs fine-tuning.
3. **Replace with smaller learned ngram encoder**: architecturally cleaner, potentially much smaller; requires training.
4. **Drop PLE in distilled student**: simplest if the student learns equivalent behavior from data, but long-tail lexical fidelity is uncertain.
5. **Keep BF16/high precision only for sensitive rows/heads**: previous cheap mixed allocation did not validate; domain-aware protection remains a hypothesis.

### Verdict

**Required for storage, dangerous for quality.** PLE replacement is best treated as part of distillation/architecture redesign, not as an independent safe compression. A zero-PLE ablation measurement is a cheap high-value next experiment when runtime artifacts are available.

## 11. Alternative 6 — hybrid architecture / hybrid residency

Two different meanings must be separated.

### 11.1 Hybrid execution residency

Example actual-PC split:

- RX570: dense attention/shared expert/lm head/hot experts/KV;
- RAM: cold experts/PLE tables;
- SSD: cold rarely used expert shards.

Problems:

- current compressed core does not fit in 8GB VRAM;
- copying active experts over PCIe at ~378 MB/token gives at most ~41.6 tok/s even at theoretical PCIe 3.0 x16 bandwidth, before dense traffic and latency;
- computing experts on CPU avoids PCIe but hits CPU compute/RAM bandwidth;
- frequency skew helps, but measured cache traffic remains orders above SSD capacity.

Hybrid execution is necessary for actual PC, but **not sufficient for 100 tok/s** with current expert sizes/count.

### 11.2 Hybrid model architecture

A redesigned student could use:

- mostly linear attention;
- few sparse full-attention layers;
- small dense FFN backbone;
- fewer/narrower experts or dense FFN instead of huge MoE;
- compressed memory/retrieval instead of exact 1M attention;
- smaller/tied embeddings or reduced vocabulary.

This is the most coherent way to attack all constraints at once. It is effectively a new model trained/distilled from Qwen4 rather than compressed Qwen4.

### Verdict

**Best systems direction for actual PC if combined with distillation/restructuring.** Hybrid residency alone is an engineering optimization, not a breakthrough.

## 12. Hardware feasibility matrix

Legend: “capacity yes” means raw numerical capacity before allocator/runtime overhead, not a working system. All speed entries are first-order bounds, not measurements.

| candidate/platform | storage ≤10GB | strict RAM+VRAM residency | KV 128K | KV 1M | strict 100 tok/s | actual PC outlook | verdict |
|---|---|---|---|---|---|---|---|
| current IQ3_XXS + scalar2 PLE | **no, 20.97GB incl MTP / 20.48GB excl MTP** | no | q4 capacity possible, but model memory dominates | very hard | no; measured/optimistic SSD expert-only 1–3 tok/s | RAM-resident marginal; RX570 weight-only upper already <100 | **NO-GO for target** |
| current low-bit nominal scalar1/VQ PLE | no, 17.6–17.92GB | no | same | same | no | somewhat easier RAM, same compute/bandwidth | **NO-GO** |
| posthoc width25% + 1-bit PLE | nominally yes, ~9.3GB in old Pareto | no practical residency | unknown | unknown | no | storage fits only by accepting catastrophic quality | **NO-GO quality** |
| trained E64 full-width 3-bit experts + VQ PLE | yes, ~8.51GB storage-only | still difficult because non-expert dense weights remain | q4 possible | hard | no evidence; dense bandwidth remains | plausible research direction if quality training succeeds | **INCONCLUSIVE promising** |
| trained E64 half-width 3-bit + VQ PLE | yes, ~7.00GB storage-only | closer, but dense student still needed | q4 possible | hard | unlikely strict due compute | more plausible actual PC direction | **INCONCLUSIVE promising** |
| training-aware 1-bit experts only | nominal ~9.52GB with VQ PLE | no/very tight | unchanged | unchanged | no: compute/bandwidth/cache remain | useful component, not solution | **INCONCLUSIVE component** |
| KV/attention redesign only | no effect on model storage | improves KV only | yes if q4/q8 validated | still traffic-heavy | no | necessary long-context enabler | **component, not solution** |
| remove/replace PLE | saves 2.5–5.4GB compressed | helps storage/residency | unchanged | unchanged | little speed benefit | high-value only after quality ablation | **BLOCKED quality unknown** |
| distilled 1–2B hybrid student 4bit | yes easily | strict capacity possible, compute still blocker | depends architecture; must be sparse/linear | exact 1M still hard | strict strong quality implausible | most realistic strong-local path | **top direction** |
| exact strict target strong model | yes required | yes required | yes required | yes required | yes required | not applicable | **NO-GO as stated** |

## 13. Comparison with Phase 2 best measured candidates

| candidate | measured/local status | size | quality evidence | speed/bandwidth evidence | Phase 2D interpretation |
|---|---|---:|---|---|---|
| IQ3_XXS core + scalar2 PLE | best confirmed-ish Phase2B point | 20.97GB incl MTP | WikiText surrogate +1.21%; broad capability unproven | expert-only optimistic 1–3 tok/s class | good baseline, nowhere near strict target |
| IQ3_XXS + scalar1/VQ PLE | fits smaller but quality insufficient | 17.6–17.92GB excl MTP | math degradation / incomplete evidence | same fundamental traffic | compression necessary but insufficient |
| width25% experts + 1bit PLE | nominally ≤10GB | ~9.325GB old Pareto | severe measured degradation: width128 error 55–73%, 1bit math degradation | bandwidth still not validated | proof that hitting size alone is meaningless |
| Agent3 cross-expert sharing | heldout NO-GO | no validated savings | no generalization | no runtime benefit | cannot be used as new storage lever |
| activation-aware ASIP-Q | untested GPU candidate | speculative | blocked locally | could reduce storage if functional error low | at best one component; does not solve dense bandwidth/compute |
| Phase2D trained restructure | no measurements yet | 7–10GB nominal designs exist | unknown | potentially large improvement if active width/top-k/dense reduced | only plausible research direction class |

## 14. Три лучших направления

### 1. Distilled smaller hybrid student — highest priority

**Why:** единственный путь одновременно уменьшить dense weights, expert/active compute, storage, memory bandwidth и potentially attention cost. Dense-only student недостаточен для long context; student должен быть hybrid linear/sparse или использовать retrieval-style memory.

**Minimum viable experiment:**

1. выбрать target student class 1–3B active/total parameters;
2. определить hybrid attention/KV budget заранее;
3. собрать broad-domain teacher corpus: WikiText, math, code, Russian/Polish, tool/json, long-context retrieval;
4. проверить small-scale distillation pipeline on limited tokens before any large budget;
5. measure broad heldout quality and long-context retrieval, не только PPL.

**Go/no-go gate:** если small-scale distillation теряет math/code/long-context catastrophically даже без quantization, остановиться.

### 2. Joint trained MoE restructuring: fewer/narrower experts + training-aware quantization

**Why:** это единственный путь использовать MoE storage efficiency без catastrophic posthoc pruning errors. Nominal storage уже сходится: E64 full-width 3-bit + VQ PLE ≈8.51GB, E64 half-width 3-bit ≈7.00GB.

**Minimum viable experiment:**

1. начать с одного или трёх layers 0/10/39, не со всей модели;
2. сравнить E64/full-width, E64/half-width, E32/full-width at equal bytes;
3. использовать routing-weighted downstream loss on broad calibration;
4. защитить/отдельно измерить rare critical experts;
5. end-to-end evaluate after layerwise training because layer errors compound.

**Go/no-go gate:** broad heldout degradation must stay within explicitly accepted threshold at final byte budget; layer tensor error alone insufficient.

### 3. Quantized/redesigned long-context memory

**Why:** даже идеальная маленькая модель не достигнет 128K–1M practical use, если KV/cache memory and attention scan растут линейно без контроля. Qwen4 уже hybrid, но stock cache всё ещё хранит full KV.

**Minimum viable experiment:**

1. implement/evaluate q8/q4 KV and q8/q4 indexer on synthetic retrieval plus real long-context probes;
2. measure top-k selection instability separately from output PPL;
3. compare exact-stock QSA, eviction/offload, compressed memory and retrieval-style chunking;
4. report memory, traffic/token, prefill time and retrieval quality together.

**Go/no-go gate:** no hidden catastrophic retrieval/math degradation at target context; attention-cache traffic must fit the same bandwidth budget as weights.

## 15. Рекомендация

1. **Strict target следует официально считать NO-GO.** Не имеет смысла продолжать compression/runtime optimization под 2 cores, 2 GiB RAM, 3 GiB VRAM, 100MB/s SSD и 100+ tok/s для strong 35B-derived model.
2. **Actual PC target следует переформулировать.** Разумная research цель: distilled/retrained smaller hybrid model, 4/2-bit weights, 32K–128K practical context, RAM/VRAM-resident execution, measured broad quality. Не обещать 100+ tok/s до реального benchmark.
3. **Не продолжать posthoc-only compression как главную линию.** Phase 2/2B/2C/Agent3 уже дали сильные negative screens.
4. **Приоритетно финансировать/планировать один training-aware experiment:** small-scale distillation or joint MoE restructuring. Без training resources оба остаются paper designs.
5. **Отдельно измерить zero-PLE/replace-PLE ablation**, когда runtime artifacts доступны. Это дешёвый эксперимент с большим storage impact, но сейчас quality BLOCKED.
6. **1M context не делать первичным gate для local PC.** Для 1M practical local system скорее нужен retrieval/hierarchical memory, а не exact full-context emulation. Exact QSA q4/q2 cache может быть research fallback, но не решение производительности.

## 16. Evidence separation

### Local measured / calculated from repo artifacts

- exact tensor inventory and compressed GGUF byte decomposition;
- PLE scalar sizes and domain degradation probes;
- expert pruning/top-k negative errors;
- expert cache/LRU/batching traffic;
- Agent3 heldout cross-expert negative results;
- KV/cache arithmetic derived from exact config and inspected cache implementation.

### Source/config exact but not locally executed here

- Hugging Face transformers Qwen4 MoE cache implementation at main commit `792ede79eb2321ebc15150ff5774f340d6525848`;
- upstream architecture layout/config values.

### Publication claims not reproduced

- REAP/HOPE/RAZOR/TENP/Fisher-MoE expert pruning results;
- BitNet/BitDistill/BTC-like low-bit training results;
- GSQ/RCO external benchmark claims;
- KV quantization quality claims from other model families.

### Hypotheses/model estimates only

- all RX570/Ryzen tokens/s upper bounds and the vendor/public hardware specifications behind them;
- student distillation compute/time table;
- nominal trained MoE storage scenarios;
- quality of q4/q2 KV/indexer;
- zero-PLE quality impact;
- practicality of retrieval-style replacement for 1M context.

## 17. Final GO/NO-GO

| target/question | verdict |
|---|---|
| strict target as stated | **NO-GO** |
| current Qwen4 compressed posthoc to strict target | **NO-GO** |
| current Qwen4 on actual PC at 100+ tok/s | **NO-GO as evidence-based expectation; only unproven upper-bound edge cases remain** |
| smaller distilled hybrid for actual PC | **INCONCLUSIVE but best direction** |
| trained MoE restructuring | **INCONCLUSIVE, second-best/component direction** |
| training-aware quantization | **INCONCLUSIVE as component; NO-GO standalone** |
| KV/attention redesign | **necessary component for long context; quality unproven** |
| PLE removal/replacement | **BLOCKED on quality measurement** |
| production runtime now | **NO-GO** |
