# Phase 2D — forensic audit QMoE и эксперимента Agent 4

Дата: 2026-12-08. Работа выполнена CPU-only. Полный checkpoint не скачивался, GPU не использовался, полная компрессия не начиналась, `main` не изменялся.

## Короткий verdict

**INCONCLUSIVE для exact QMoE на Qwen4-35B-A3B.** Предыдущий эксперимент Agent 4 — это полезный negative screening конкретной упрощённой реализации, но **не является корректной репликацией QMoE** и не может закрывать направление.

Одновременно:

- **NO-GO для полной компрессии/production прямо сейчас** — качество exact QMoE на Qwen4 всё ещё не измерено, а memory/SSD/runtime blockers остаются;
- **GO только для маленького исправленного GPU-эксперимента** на одном-двух MoE layers, потому что он дешёвый и может дать decisive negative/positive evidence;
- прежний вывод «simplified activation-aware GPTQ не работает» остаётся корректным **для tested simplified implementation**, но не переносится автоматически на published QMoE pipeline.

---

## 1. Проверенные источники

Внутри репозитория:

- Agent 1: `research/parallel/agent1/PRIOR_ART.md` в ветке `origin/devin/parallel-agent1-prior-art`, commit `b4063de294674cce83ae71c29657e28c126ac9db`;
- Agent 4 QMoE report: `research/parallel/agent4_qmoe/EXPERIMENT_RESULTS.md` в ветке `origin/devin/agent4-qmoe-ternary-screen`, commit `c14c80aacef2b90feaf30dbe4b78c381cc9ac39e`;
- Agent 4 script: `experiments/parallel/agent4_qmoe_ternary.py` в том же commit;
- Agent 4 raw JSON: `results/parallel/agent4_qmoe/qmoe_ternary_screen.json`.

Первичный источник:

- публикация: Elias Frantar, Dan Alistarh, `QMoE: Practical Sub-1-Bit Compression of Trillion-Parameter Models`, arXiv:2310.16795 / MLSys 2024, https://arxiv.org/abs/2310.16795;
- официальный код: https://github.com/IST-DASLab/qmoe, проверен commit `9110baa9466f2a7d8590e3c5dc3a5e11f7446604`;
- ключевые файлы: `switch.py`, `gptq.py`, `quant.py`, `sub1.py`, `test.py`, `sub1_cuda_kernel.cu`.

---

## 2. Точная методика published QMoE

### 2.1 Calibration и expert-specific Hessian construction

QMoE решает layer-wise задачу для каждого linear weight matrix:

\[
\arg\min_Q \|QX-WX\|_F^2
\]

через GPTQ-подобное second-order compensation. Ключевые детали именно из `switch.py` и `gptq.py`:

1. Калибровочные hidden states проходят через модель слой за слоем.
2. Для sparse MoE block сначала вычисляются router assignments.
3. Для каждого expert \(e\) из общего buffer выбираются **только tokens, назначенные этому expert**:

   \[
   X_e=\{x_t: e\in \operatorname{TopK}(r_t)\}.
   \]

   В SwitchTransformer top-1 это означает просто `argmax` expert. Для Qwen4 top-8 правильным аналогом является membership в любом из 8 routed slots.

4. Для каждого expert Hessian считается отдельно:

   \[
   H_e=X_e^\top X_e
   \]

   с точностью до глобального скаляра. В коде стоит `H /= 2 / nsamples`; такой общий множитель не меняет GPTQ direction, потому что damping пропорционален диагонали и scaling сокращается в error compensation.

5. Вход для первой projection — hidden input expert. Вход для output projection — intermediate activation внутри expert, полученный в forward hook при проходе uncompressed reference expert. Hessians для `wi` и `wo` собираются до замены весов.

6. Router probabilities **не входят в Hessian** в published QMoE. Они используются позже при вычислении output contribution:

   \[
   y_t \mathrel{+}= p_e(t)E'_e(x_t).
   \]

7. Есть memory cap: максимальное число tokens на expert для compression равно `4× mean tokens per expert`; избыток обрабатывается batches при eval/writeback. Для Qwen4 top-8 mean calibration slots per expert равно \(T\cdot 8/256=T/32\), где \(T\) — число calibration tokens.

8. Для numerical robustness используется `percdamp=0.1`, то есть damping около 10% mean Hessian diagonal. При неудачном Cholesky конкретный Hessian заменяется identity fallback, что эквивалентно RTN для этого expert/matrix.

9. QMoE делает sequential layer-wise compression: после сжатия expert outputs записываются обратно в central activation buffer, поэтому следующие слои видят уже частично quantized model. Это уменьшает error accumulation по сравнению со static reference activations.

10. В Switch-specific версии special mask tokens исключаются из Hessian. Это не универсальная часть метода и не должна механически переноситься на Qwen; для Qwen надо документировать padding/BOS/EOS policy.

### 2.2 Expert grouping против group-wise quantization

Здесь важно не смешивать два разных понятия:

- **expert grouping**: `par_exp=16` experts обрабатываются batched вместе для GPU utilization. Hessians у них отдельные, веса отдельные, scales отдельные. Это systems optimization, а не joint compression и не shared representation.
- **quantization groupsize**: в коде есть optional `--groupsize`, но default равен `-1`, то есть **full-row scales**. В статье нет результата, что опубликованный sub-1-bit QMoE использовал group-wise scales. Поэтому утверждение «полноценный QMoE обязательно group-wise» неверно.

Для exact replication надо сначала использовать `groupsize=-1`. `groupsize=128` можно тестировать только как ablation.

### 2.3 Ternary grid, clipping и scales

Published ternary grid — row-wise asymmetric min/max:

\[
\{w_{\min},0,w_{\max}\},
\]

где \(w_{\min}\) и \(w_{\max}\) вычисляются по row и нуль всегда включён в grid. В `quant.py` ternary обозначается `bits=1.5`, `maxq=-1`; `scale` repurposed как `xmax`, `zero` repurposed как `xmin`. Деquantized ternary value выбирается порогами halfway:

\[
\hat w =
\begin{cases}
w_{\max}, & w>w_{\max}/2,\\
w_{\min}, & w<w_{\min}/2,\\
0, & \text{иначе}.
\end{cases}
\]

В published QMoE **нет learned clipping и нет alpha/multiplier scale search**. Min/max не клиппятся; они сохраняются в BF16 на каждую row. Это сознательно даёт wide grid и высокую natural sparsity около 88.6% для c2048. Код поддерживает optional symmetric mode, но compression framework вызывает `sym=False`.

### 2.4 GPTQ compensation

`batch_gptq` делает следующее:

- batch dimension — несколько experts, но без смешивания их Hessians/weights;
- damped Hessian invert/cholesky: Cholesky, inverse, upper Cholesky of inverse;
- quantization columns идёт блоками `blocksize=128`;
- error от уже квантованной column распространяется на будущие columns внутри block; после block accumulated error распространяется на оставшиеся columns;
- `actorder` по умолчанию выключен; paper сообщает, что activation reordering harmful в этой задаче;
- `true_sequential` quality-neutral и по умолчанию не используется;
- quantization производит деquantized weights \(Q\), а не только integer codes; именно \(q_{\text{dequant}}\) участвует в compensation.

### 2.5 Dictionary/entropy coding

Published coding — не zlib, не sparse bitmask и не Huffman bitwise stream:

1. quantized ternary symbols `{0,1,2}` рассматриваются как почти independent с вероятностью нуля \(p_0\);
2. используется static dictionary, построенный для \(p_0=0.885\);
3. словарь содержит \(2^{16}\) наиболее вероятных sequences из пар ternary values, максимум 14 pairs = 28 weights;
4. codeword — UINT16 fixed length;
5. каждый codeword отображается в два UINT32 = 64 бита decoded data;
6. rows кодируются независимо greedy longest-prefix через trie;
7. codewords всех rows densely packed in one `w_comp` buffer, а `row_off` хранит boundary offsets.

Это fixed-to-variable code: fixed-length codeword соответствует variable числу ternary weights. Он не Shannon-optimal, но выбран для parallel GPU decoding.

### 2.6 Physical storage overhead

Для матрицы \(h\times w\), где row \(i\) закодирована в \(c_i\) UINT16 codewords, payload/metadata:

\[
S_{\text{bits}}=16\sum_i c_i + 32(h+1) + 32h + S_{\text{dict amortized}}.
\]

Компоненты:

- `w_comp`: \(16\sum_i c_i\) бит;
- `row_off`: INT32 на `h+1`, то есть \(32(h+1)\) бит;
- `ter_minmax`: BF16 min и max на row, то есть \(32h\) бит;
- shared dictionary: \(2^{16}\cdot64\) бит = 512 KiB на compressed model, амортизируется across all matrices.

Для одного Qwen4 routed expert в раздельном виде gate/up/down:

- параметры: \(3\cdot512\cdot2048=3{,}145{,}728\);
- total rows: \(512+512+2048=3072\);
- row offsets + minmax overhead: **0.06253 bit/original parameter**;
- dictionary amortized по 32.212B routed parameters: примерно **0.00013 bit/parameter**;
- baseline overhead до payload: около **0.06266 bit/parameter**.

Если использовать `groupsize=128` и хранить BF16 min/max на row per group, только min/max overhead становится **0.25 bit/parameter**, total baseline overhead около **0.2813 bit/parameter** ещё до entropy payload. Для `groupsize=64` — около **0.5313 bit/parameter**. Поэтому group-wise scales могут легко уничтожить sub-1-bit budget, если scales не сжимать отдельно.

### 2.7 Random-access decoding и runtime

QMoE не даёт random access к отдельному weight. Устройство доступа такое:

- random access granularity — **row**, потому что `row_off` даёт начало compressed stream row;
- внутри row decode sequential по codewords;
- для matvec это достаточно: warp обрабатывает row, fused-decodит weights и сразу умножает на input vector;
- полная матрица не распаковывается в BF16;
- dictionary lookup technically random, но dictionary sorted by probability and small enough for GPU L2/L1 caching;
- официальный CUDA kernel shape-specialized. В `sub1_cuda_kernel.cu` явно есть только Switch shapes `(768,3072)`, `(3072,768)`, `(1024,4096)`, `(4096,1024)`, `(2080,6144)`, `(6144,2080)`. Для Qwen shapes `(512,2048)`, `(2048,512)` и/или fused `(1024,2048)` нужны новые kernel instantiations;
- `Sub1Linear.forward` в официальном коде наивно loops individual matrix-vector products по tokens; batching не оптимизирован;
- RX570/CPU implementation отсутствует. CUDA result нельзя считать target-hardware evidence.

---

## 3. Forensic audit Agent 4

### 3.1 Проверка конкретных подозрений

| пункт | verdict | точное объяснение |
|---|---|---|
| использование всех tokens вместо routed inputs | **подтверждено** | В `agent4_qmoe_ternary.py` gate/up Hessian получает `xh=xcal` для каждого expert, то есть все 1024 calibration rows независимо от routing. Down Hessian получает `hcal`, тоже вычисленный на всех rows. Это прямое противоречие QMoE, где \(X_e\) содержит только tokens assigned to expert. |
| неиспользование router probabilities | **не является replication error; является missed ablation** | Published QMoE не взвешивает Hessian router probabilities. Agent4 uses probabilities in joint output evaluation. Для exact replication unweighted conditional Hessian правилен. Но для Qwen top-8 router-weighted output objective вероятности действительно надо захватывать и тестировать weighted Hessian ablation. |
| оценка только одного заменённого эксперта | **подтверждено** | Joint metric заменяет contribution только выбранного expert в reference mixture. Остальные 255 experts остаются baseline. Это не проверяет compounding/interference при compression всех experts. |
| отсутствие полноценного group-wise QMoE | **частично неверная premise** | В published QMoE default `groupsize=-1`, то есть full-row scales. Отсутствие group-wise scales не является отклонением. Отсутствие batched groups of 16 experts — systems difference, но не главная математическая ошибка. Настоящие ошибки — wrong token support, wrong grid/scales, wrong damping, no sequential pipeline, no QMoE dictionary coding. |

### 3.2 Дополнительные подтверждённые расхождения

#### A. Неправильный ternary grid и scale selection

Agent4 использует symmetric per-row scale `maxabs`, затем ищет multiplier `alpha ∈ {0.25,0.5,0.75,1.0,1.25}` на первых 256 calibration rows. Это не QMoE:

- QMoE использует asymmetric `{row_min,0,row_max}`;
- не делает learned clipping/alpha search;
- alpha search в Agent4 дополнительно выполнен на all-token distribution, а не routed \(X_e\).

Последствие видно в raw JSON: zero fractions часто только **0.31–0.68**, тогда как Agent1 direct `{min,0,max}` screening на BF16 samples давал **0.877–0.940**. Причина — alpha 0.25–0.5 сужает grid и увеличивает nonzero fraction. Поэтому measured Agent4 compressed size 1.52–1.69 bits/weight не является оценкой published QMoE size.

#### B. Неправильный damping

Agent4 использует `damp_frac=0.01`; QMoE robust setting — `percdamp=0.1`. Это 10× различие. Оно меняет numerical stability и compensation behavior.

#### C. Нет cap routed tokens per expert

В QMoE compression tokens per expert capped at `4× mean`. В Agent4 all calibration rows используются независимо от routing. Для Qwen top-8 и 1024 calibration tokens mean slots per expert = \(1024\cdot8/256=32\); QMoE-style cap был бы 128 routed rows. В raw Agent4 high-frequency expert layer10 E235 имеет 588 calibration slot counts, medium E169 — 13, low E10 — 1. Это означает:

- для high expert all-token Hessian статистически ближе к routed distribution, но всё равно неверен;
- для medium/low expert Hessian почти полностью построен из irrelevant tokens;
- для low expert реального routed validation данных почти нет, и результат должен быть BLOCKED, что Agent4 правильно отметил.

#### D. Нет sequential layer-wise compression

QMoE пропускает compressed outputs forward, поэтому downstream Hessians учитывают уже внесённую quantization error. Agent4 использует заранее записанные reference activation dumps. Это static isolated-layer approximation, а не published pipeline.

#### E. Reference не является original BF16

Agent4 сравнивает compression с dequantized mixed IQ2/IQ3 GGUF. Это честно указано в report, но означает, что результаты не измеряют degradation относительно исходной BF16 модели. Ошибка GGUF baseline неизвестна и не входит в metrics.

#### F. Coding/storage experiment не является QMoE coding

Agent4 использует fixed 2-bit packing plus zlib whole-matrix/zlib 4-row blocks. QMoE использует fixed-to-variable UINT16 dictionary coding с row offsets. Поэтому:

- 1.52–1.69 bits/weight у Agent4 не опровергает QMoE sub-1-bit storage;
- zlib 4-row block overhead не является QMoE physical overhead;
- Python/zlib decode time 5.7–6.5 ms не является evidence против CUDA fused QMoE kernel и тем более не evidence за/против RX570.

#### G. Incomplete physical metadata accounting

Agent4 хранит один FP16 scale на row для symmetric ternary. QMoE хранит BF16 min и max, то есть вдвое больше scale metadata. При full-row overhead это небольшая разница, но exact accounting обязан включать оба значения, row offsets, dictionary и serialization metadata.

#### H. Evaluation не является end-to-end quality measurement

Agent4 измеряет local matrix errors и partial routed joint output. Нет validation loss/perplexity, logits KL, generation quality или downstream multi-layer effect. Это допустимый screen, но недостаточный decision evidence.

### 3.3 Что Agent4 всё-таки корректно установил

1. Direct/simplified ternary representations имеют catastrophic local output errors в tested setup.
2. Их simplified GPTQ не даёт consistent large improvement: mean nonlinear output error только 0.752→0.696.
3. Rare expert validation в current English-only split недостаточна.
4. Измеренный zlib/Python random-access format непригоден как production decoder evidence.
5. Tesla T4 results не являются RX570 evidence.

Эти выводы полезны, но они не отвечают на вопрос, работает ли **exact published QMoE** на Qwen4.

---

## 4. Исправленный экспериментальный протокол для GPU-агента

Цель — не начать полную компрессию, а получить decisive evidence по exact QMoE mechanics на минимальном числе слоёв.

### 4.1 Scope

Минимальный decisive scope:

- layers: 10 и 39; optional добавить layer 0;
- все 256 routed experts в выбранном layer, а не 3 representative experts;
- matrices: gate, up, down; если checkpoint хранит fused `gate_up_proj`, сначала разделить rows на gate/up строго по architecture convention;
- shared expert не сжимать;
- full model compression не выполнять;
- primary reference: original BF16 weights для выбранных layer tensors. GGUF IQ2/IQ3 можно использовать только как secondary surrogate, с явной пометкой.

### 4.2 Calibration data

1. Использовать multi-domain teacher-forced corpus: English, Russian, code, math, JSON/tool. English-only недостаточно из-за различий routing.
2. Минимум: **8192 calibration tokens + 2048 disjoint validation tokens** на выбранный layer. Лучше: 16384+4096, если budget позволяет.
3. Записывать для каждого token напрямую из runtime:
   - hidden input \(x_t\) к MoE block после exact normalization;
   - top-8 expert ids;
   - exact router probabilities after model-native normalization;
   - token domain и position metadata.
4. Не recomputing router probabilities отдельной формулой, если можно capture их напрямую. Если recompute необходим, сначала validate against runtime traces.
5. Calibration/validation split делать до Hessian construction. Validation rows не должны влиять на scales, clipping, Hessian, dictionary statistics или model selection.

Ожидаемые counts: при \(T=8192\), mean calibration slots/expert = \(8192\cdot8/256=256\); при validation 2048 — mean 64. Из-за skew low-frequency experts всё равно могут иметь insufficient data. Их нельзя объявлять passed/failed по одному token; они должны быть `BLOCKED/insufficient-support` или требуют более длинного corpus.

### 4.3 Exact routed Hessian construction

Для expert \(e\) и calibration token \(t\):

\[
A_e(t)=1[e\in\operatorname{Top8}(r_t)].
\]

Exact-QMoE unweighted input set:

\[
X_e=\{x_t:A_e(t)=1,\ t\in\mathrm{calibration}\}.
\]

Применить QMoE cap:

\[
n_e\le4\cdot\frac{8T}{256}=\frac{T}{8}.
\]

Если tokens больше cap, использовать deterministic первые routed tokens в calibration order или документированный deterministic subsampling; не использовать validation.

Hessians:

\[
H_{e,\mathrm{in}}=X_e^\top X_e
\]

для gate/up. Для down:

\[
h_t=\operatorname{SiLU}(W_gx_t)\odot(W_ux_t),\quad
H_{e,\mathrm{down}}=H_e(h).
\]

Intermediate \(h_t\) для Hessian считать через uncompressed reference expert, как и в simultaneous forward-hook QMoE. Damping:

\[
H\leftarrow H+0.1\cdot\operatorname{mean}(\operatorname{diag}H)\cdot I.
\]

Fallback при Cholesky failure: identity Hessian/RTN для этого expert-matrix и обязательная запись fallback count.

### 4.4 Router-probability ablation

Exact replication не использует probabilities. Но Qwen routed output contribution равен \(p_e(t)E_e(x_t)\). Если цель — minimize squared router-weighted output error, theoretically correct row weight в squared loss:

\[
H_{e,\mathrm{weighted}}=\sum_t A_e(t)p_e(t)^2x_tx_t^\top.
\]

Поэтому GPU-эксперимент должен иметь минимум два arms:

1. `qmoe_exact_unweighted` — exact published replication;
2. `qwen_weighted_p2` — тот же algorithm, но \(p^2\)-weighted Hessian.

Optional third arm `p`-weighted полезен как heuristic, но не должен подменять exact replication. Router probabilities обязательно использоваться во всех joint output evaluations.

### 4.5 Exact quantization algorithm

Baseline arm должен быть exact QMoE full-row ternary:

1. Для каждой row вычислить \(w_{\min},w_{\max}\), включая zero semantics как в `quant.py`.
2. Grid: \(\{w_{\min},0,w_{\max}\}\).
3. Нет alpha search, clipping или activation-selected scale multiplier.
4. `groupsize=-1`.
5. `blocksize=128`, `percdamp=0.1`, `actorder=false`, `true_sequential=false`.
6. Ошибку compensation считать от деquantized ternary value, не от integer code.
7. Эксперты можно batch по 16 для GPU utilization, но Hessians/scales/weights не смешивать.

Ablations после exact arm:

- RTN identity Hessian на том же grid;
- `groupsize=128` только если exact full-row quality недостаточен, с полным accounting scale overhead;
- symmetric Agent4-style grid только как negative control, не как QMoE result.

### 4.6 Layer evaluation without full compression

Это ограничение минимального эксперимента: exact sequential QMoE нельзя полностью воспроизвести, не сжимая все preceding MoE layers. Поэтому надо явно разделить выводы:

1. ** isolated-layer exact-QMoE screen**: inputs reference, compress all 256 experts target layer, measure output. Это необходимый, но не достаточный test.
2. Если isolated-layer passes, следующий отдельный этап — controlled sequential compression нескольких layers или full research compression. Это уже выходит за рамки текущего запрета и требует нового решения.

### 4.7 Correct quality metrics

Обязательные metrics:

1. Conditional per-expert output error только на validation rows, где expert routed:

   \[
   \frac{\|E'_e(x_t)-E_e(x_t)\|}{\|E_e(x_t)\|}.
   \]

2. **Full-layer routed joint error** после одновременной замены всех 256 routed experts:

   \[
   \frac{\|\sum_{e\in Top8(t)}p_e(t)(E'_e(x_t)-E_e(x_t))\|}
        {\|\sum_{e\in Top8(t)}p_e(t)E_e(x_t)\|}.
   \]

   Это ключевой metrics, которого не было в Agent4.

3. Stratification by expert frequency/domain: high/medium/low и English/Russian/code/math/JSON.
4. Support counts: calibration routed rows и validation routed rows per expert. Метрики experts с validation support <32 помечать low-confidence; <8 — blocked.
5. Optional downstream logit KL/perplexity при replacement одного target layer в reference model, если runtime позволяет. Это лучше local Frobenius, но всё ещё не full sequential compression.

### 4.8 Exact physical accounting

Для каждой matrix вычислять actual QMoE dictionary encoding, не zlib:

\[
S=16N_{\mathrm{codes}}+32(h+1)+32h+S_{\mathrm{dict\ amortized}}.
\]

Обязательно выводить отдельно:

- raw fixed 2-bit payload bits/weight;
- independent ternary entropy lower bound;
- QMoE actual dictionary payload bits/weight;
- row offsets bits/weight;
- minmax scales bits/weight;
- shared dictionary amortized bits/weight;
- total bits/original-parameter;
- fixed-point/serialization overhead, если checkpoint format добавляет его.

Baseline full-row overhead для Qwen expert — около **0.06266 bit/parameter** с amortized dictionary. Для `groupsize=128` baseline overhead уже **0.2813 bit/parameter**; это нужно включать до оценки payload.

Так как Qwen natural sparsity может отличаться от \(p_0=0.885\), нужны две coding evaluations:

1. exact static QMoE dictionary \(p_0=0.885\);
2. Qwen-recalibrated static dictionary по aggregated calibration quantized weights. Это уже modified QMoE, но potentially necessary. Dictionary size/selection metadata учитывать.

### 4.9 Random-access/runtime measurements

Для runtime experiment:

1. Реализовать exact row-offset decoder или CUDA fused matvec для Qwen shapes `(512,2048)`, `(2048,512)` и optional fused `(1024,2048)`.
2. Измерять не только total decode time, но и:
   - bytes read per expert matvec;
   - bytes read per accepted token при routing top-8;
   - row-level random access latency;
   - whether any BF16 expert matrix materializes;
   - memory resident compressed vs decompressed.
3. CUDA/T4 result считать quality/kernel proof-of-concept, но не RX570 evidence. Для target feasibility нужен отдельный Vulkan/OpenCL/CPU kernel experiment.

### 4.10 Acceptance gates

Предлагаемые quantitative gates:

| gate | condition | действие |
|---|---|---|
| G1 implementation correctness | exact QMoE coded total включая overhead <1.0 bit/original routed parameter на tested layer | если нет, exact sub-1-bit storage claim для Qwen failed |
| G2 isolated layer quality | median full-layer routed joint error ≤5%, p90 ≤10% на validation rows с sufficient support | если нет, NO-GO для direction без новой идеи |
| G3 consistency | exact unweighted и weighted variants не дают catastrophic frequency/domain failures | stratified regressions documented |
| G4 runtime feasibility | fused decoder не materializes BF16 и memory traffic ниже BF16 baseline; kernel correctness exact vs CPU decode | если нет, production runtime remains blocked |
| G5 next-stage justification | G1+G2 пройдены одновременно на layer10 и layer39 | только тогда можно обсуждать расширение до multi-layer sequential compression |

Не использовать Frobenius weight error как pass/fail: QMoE intentionally может увеличивать weight error ради output error. Основной gate — routed functional output и downstream effect.

---

## 5. Итоговый gate

| item | verdict |
|---|---|
| exact published QMoE on Qwen4 quality | **INCONCLUSIVE** — not yet tested |
| Agent4 simplified implementation | **NO-GO** — negative result valid only for that implementation |
| using Agent4 as evidence against exact QMoE | **invalid** — methodology mismatch too large |
| starting full compression now | **NO-GO** |
| corrected minimal GPU experiment | **GO** — cheap decisive screen |
| production target 10GB/100tok/s/2GiB RAM/3GiB VRAM | **NO-GO на текущих evidence** |

## Краткое резюме для GPU-агента

Не повторяй Agent4 как есть. Сначала реализуй exact routed conditional Hessian, QMoE min/max ternary grid, `percdamp=0.1`, full-row scales, correct GPTQ compensation и actual QMoE dictionary coding. Сожми **все 256 experts** одного layer, а не один expert, и измерь full routed mixture error на disjoint multi-domain validation. Router probabilities не входят в exact QMoE Hessian, но должны быть captured и проверены в отдельном \(p^2\)-weighted arm. Если exact full-row QMoE не проходит isolated-layer 5%/10% gate на layers 10 и 39, направление закрывается без полной компрессии.
