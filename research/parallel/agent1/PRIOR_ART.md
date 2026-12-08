# Agent 1: глубокий prior-art обзор новых методов сжатия готовых MoE

Дата: 2026-12-08. Ветка: `devin/parallel-agent1-prior-art`. База исследования: `origin/devin/phase2c-sensitivity-codec` (`eb63b08`), потому что `main` содержит только Phase 1 и не содержит подтверждённых измерений Phase 2/2B/2C.

## 0. Короткий вывод

**Исходная цель — одновременно полная автономная модель ≤10 GB, RAM ≤2 GiB, VRAM ≤3 GiB, CPU ≤2 физических ядер, SSD ≤100 MB/s, ≥100 accepted output tokens/s и контекст 128K–1M — остаётся NO-GO.**

Причина не в отсутствии идей совместного представления экспертов. Такие идеи существуют и частично работают. Причина в разрыве масштабов:

1. Качество при структурном сжатии экспертов в лучших первичных источниках обычно проверено на **20–60% сжатии**, иногда до 4.8× после объединения с квантованием. Цели нужно примерно **20× по routed experts** относительно BF16.
2. Единственный найденный первичный источник, который реально демонстрирует суб-1-битное хранение MoE с сохранением приемлемого качества, — **QMoE**. Но это SwitchTransformer top-1, CUDA-кernels, огромная модель c2048 и GPU-калибровка. Перенос на Qwen4-35B-A3B top-8/256, CPU/RX570 и маленькие эксперты не подтверждён.
3. Даже если файл удастся сжать примерно до 8.6–9 GiB арифметически, это **не решает resident memory**. Оптимистичная оценка горячей части — около 5.9 GiB без KV/state/runtime overhead, при лимите суммарно 5 GiB RAM+VRAM. Контекст 1M делает задачу ещё жёстче.
4. Streaming с SSD несовместим со скоростью: при 0.74 бита/параметр активные routed experts — около **92 MB на токен** до кэширования, а нужно **<1 MB/accepted token** для 100 tok/s при 100 MB/s. Требуемый hit rate >98.9%; измеренные в Phase 2 hit rates намного ниже. Если веса resident, SSD-проблема уходит, но тогда упираемся в RAM/VRAM.

**Самое важное новое самостоятельное измерение этого агента:** простая row-wise ternary RTN-сетка вида `{min,0,max}` на небольших range-request образцах экспертов Qwen4 даёт высокую естественную разреженность 87.7–94.0% нулей и entropy-порядка 0.33–0.68 бита/вес; словарный код в стиле QMoE на четырёх образцах даёт **0.649–0.916 бита/вес включая row metadata**. Это подтверждает **теоретическую хранимостью** направления sub-1-bit. Но прямая Frobenius-ошибка такого ternary RTN — **0.816–0.895**, то есть представление без data-dependent коррекции бесполезно. Качество возможно только через GPTQ/activation-aware компенсацию и должно быть доказано отдельно.

---

## 1. Что именно проверялось

Прочитаны актуальные файлы Phase 1, 2, 2B, 2C из ветки `origin/devin/phase2c-sensitivity-codec`, а не старые пересказы:

- `research/RESULTS.md`
- `research/MODEL_ARCHITECTURE.md`
- `research/phase2/DECISION.md`
- `research/phase2b/DECISION.md`
- `research/phase2c/DECISION.md`
- JSON-результаты `results/phase2*`

Для методов ниже искались первичные статьи, формулы, таблицы качества/скорости и официальный код. Не использовались GPU, CUDA, полные checkpoint-файлы, обучение больших моделей и платные API. Для независимого screening-измерения использованы только маленькие HTTP range slices отдельных экспертов из Hugging Face safetensors; полный checkpoint не скачивался.

Ключевые первичные источники:

- QMoE: https://arxiv.org/abs/2310.16795, код https://github.com/IST-DASLab/qmoe
- RESCODE: https://aclanthology.org/2026.emnlp-main.2691/, код https://github.com/snudatalab/ResCode
- SLBF: https://aclanthology.org/2026.findings-emnlp.1853/, код https://github.com/ctxGou/MoE-Compression
- PuzzleMoE: https://arxiv.org/abs/2511.04805, код https://github.com/Supercomputing-System-AI-Lab/PuzzleMoE
- TileQ: https://arxiv.org/abs/2605.09281, код https://github.com/grysgreat/TileQ
- TD-MoE: https://proceedings.iclr.cc/paper_files/paper/2026/hash/fc8ee7c7ab5b5f6b1615045dfb617ed6-Abstract-Conference.html
- Независимая критическая проверка tensor decompositions: https://aclanthology.org/2026.emnlp-main.2679.pdf, код https://github.com/brain-lab-research/TT-LLM
- D2-MoE: https://proceedings.mlr.press/v267/gu25c.html, код https://github.com/lliai/D2MoE
- MoE-SVD: https://proceedings.mlr.press/v267/li25az.html; заявленный `github.com/lliai/MoE-SVD` на момент проверки не открывается через `git ls-remote`
- ResMoE: KDD 2025, код https://github.com/iDEA-iSAIL-Lab-UIUC/ResMoE
- PARSER: EMNLP 2026, `Residual Sparsification via Output Importance for Compressing Mixture-of-Experts LLMs`
- GPTVQ: https://arxiv.org/abs/2402.15319, код https://github.com/qualcomm-ai-research/gptvq
- AQLM: https://arxiv.org/abs/2401.06118, код https://github.com/vahe1994/AQLM
- QuIP#: https://arxiv.org/abs/2402.04396, код https://github.com/Cornell-RelaxML/quip-sharp
- MINE: preprint `MINE: Entropy-Coded Memory-Efficient Inference for Large Language Models`; открытый artifact заявлен в статье, но `github.com/eth-sri/mine` на момент проверки не найден
- Hyper-Compression: https://arxiv.org/abs/2409.00592, код https://github.com/Juntongkuki/Hyper-Compression

### 1.1 Библиографическая сверка

| метод | точное название / публикация | авторы | код на дату проверки |
|---|---|---|---|
| QMoE | `QMoE: Practical Sub-1-Bit Compression of Trillion-Parameter Models`, arXiv 2023, MLSys 2024 | Elias Frantar, Dan Alistarh | официальный `IST-DASLab/qmoe`, доступен |
| RESCODE | `RESCODE: Accurate Expert Compression of Sparse MoE Models via Residual-code Restoration`, EMNLP 2026 | Hyunwoo Yang, Minjun Kim, U Kang | официальный `snudatalab/ResCode`, доступен |
| SLBF | `Shared Low-rank Basis Factorization for Data-free Mixture-of-Experts Compression`, Findings of EMNLP 2026 | Tianxiao Cao, Jiahe Shao, Yuning Qiu, Kyohei Atarashi, Hisashi Kashima, Qibin Zhao | `ctxGou/MoE-Compression`, доступен |
| PuzzleMoE | `PuzzleMoE: Efficient Compression of Large Mixture-of-Experts Models via Fine-Grained Expert Merging and Bit-packed Inference`, arXiv 2025 / ICML 2026 | Yushu Zhao, Zheng Wang, Minjia Zhang | официальный `Supercomputing-System-AI-Lab/PuzzleMoE`, доступен |
| TileQ | `TileQ: Efficient Low-Rank Quantization of Mixture-of-Experts with 2D Tiling`, ICML 2026 | Hongyaoxing Gu, Xinzhe Chen, Lijuan Hu, Fangfang Liu | `grysgreat/TileQ`, доступен |
| TD-MoE | `TD-MoE: Tensor Decomposition for MoE Models`, ICLR 2026 | Yuebin Xu, Yanhong Wang, Xuemei Peng, Hui Zang, Minghao Chen, Pengfei Xia, Zeyi Wen | статус официального кода не подтверждён |
| Tensor-negative | `Rethinking the Role of Tensor Decompositions in Post-Training LLM Compression`, EMNLP 2026 | Artur Zagitov, Alexander Miasnikov, Maxim Krutikov, Vladimir Aletov, Gleb Molodtsov, Nail Bashirov, Aleksandr Beznosikov | `brain-lab-research/TT-LLM`, доступен |
| D2-MoE | `Delta Decompression for MoE-based LLMs Compression`, ICML 2025 | Hao Gu, Wei Li, Lujun Li, Qiyuan Zhu, Mark Lee, Shengjie Sun, Wei Xue, Yike Guo | `lliai/D2MoE`, доступен |
| MoE-SVD | `MoE-SVD: Structured Mixture-of-Experts LLMs Compression via Singular Value Decomposition`, ICML 2025 | Wei Li, Lujun Li, Hao Gu, You-Liang Huang, Mark Lee, Shengjie Sun, Wei Xue, Yike Guo | заявленный `lliai/MoE-SVD` не найден |
| ResMoE | `ResMoE: Space-efficient Compression of Mixture of Experts LLMs via Residual Restoration`, KDD 2025 | Mengting Ai, Tianxin Wei, Yifan Chen, Zhichen Zeng, Ritchie Zhao и др. | `iDEA-iSAIL-Lab-UIUC/ResMoE`, доступен |
| PARSER | `Residual Sparsification via Output Importance for Compressing Mixture-of-Experts LLMs`, EMNLP 2026 | Seungwoo Jung, Dohyeok Kwon, Seungmin Cha, Junseok Lee, Yeonho Yoo, Chuck Yoo, Gyeongsik Yang | в статье заявлен, URL в нашем extracted text не сохранился |
| AQLM | `Extreme Compression of Large Language Models via Additive Quantization`, ICML 2024 | Vage Egiazarian, Andrei Panferov, Denis Kuznedelev, Elias Frantar, Artem Babenko, Dan Alistarh | `vahe1994/AQLM`, доступен |
| GPTVQ | `GPTVQ: The Blessing of Dimensionality for LLM Quantization`, arXiv 2024/2025 | Mart van Baalen, Andrey Kuzmin, Ivan Koryakovskiy, Cedric Bastoul, Peter Couperus, Eric Mahurin, Tijmen Blankevoort, Markus Nagel, Paul Whatmough | `qualcomm-ai-research/gptvq`, доступен |
| QuIP# | `QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks`, ICML 2024 | Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov, Christopher De Sa | `Cornell-RelaxML/quip-sharp`, доступен |
| MoEQuant | `MoEQuant: Enhancing Quantization for Mixture-of-Experts Large Language Models via Expert-Balanced Sampling and Affinity Guidance`, ICML 2025 | Xing Hu, Zhixuan Chen, Dawei Yang, Zukang Xu, Chen Xu, Zhihang Yuan, Sifan Zhou, Jiangyong Yu | не проверен |
| MiLo | `MiLo: Efficient Quantized MoE Inference with Mixture of Low-Rank Compensators`, MLSys 2025 | Beichen Huang, Yueming Yuan, Zelei Shao, Minjia Zhang | не проверен |
| MC/PMQ | `Mixture Compressor for Mixture-of-Experts LLMs Gains More`, ICLR 2025 | Wei Huang, Yue Liao, Jianhui Liu, Ruifei He, Haoru Tan, Shiming Zhang, Hongsheng Li, Si Liu, Xiaojuan Qi | не проверен |
| MoPEQ | `MoPEQ: Mixture of Mixed Precision Quantized Experts`, arXiv 2025 | Krishna Teja Chitty-Venkata, Jie Ye, Murali Emani | не проверен |
| MINE | `MINE: Entropy-coded Memory-efficient Inference for Large Language Models`, arXiv 2026 | Emil Schätzle, Markus Püschel | ожидаемый `eth-sri/mine` не найден |
| Hyper-Compression | `Hyper-Compression: Model Compression via Hyperfunction`, arXiv/journal version 2025 | Feng-Lei Fan, Juntong Fan, Dayang Wang, Jingbo Zhang, Zelin Dong, Shijun Zhang, Ge Wang, Tieyong Zeng | `Juntongkuki/Hyper-Compression`, заявлен |

---

## 2. Базовая арифметика Qwen4-35B-A3B

Из `research/MODEL_ARCHITECTURE.md` и Phase 2:

- BF16 payload: **105.842 GiB**, 56.823B скалярных параметров.
- Routed experts: **32.212B параметров / 60.000 GiB / 56.69%** payload.
- N-gram embeddings/PLE: **20.501B параметров / 38.187 GiB / 36.08%**.
- 40 MoE layers; 256 routed experts/layer; top-8 routed experts/token; один shared expert.
- Expert tensor shapes: `gate_up_proj` `[256,1024,2048]`, `down_proj` `[256,2048,512]`.
- Активные routed parameters/token до учёта shared expert: \((8/256)\times32.212B\approx1.0066B\).
- BF16 traffic этих активных routed experts: около **2.013 GB/token** decimal.
- Текущий IQ3_XXS core: **14.4606 GiB**, из них routed main layers **11.2773 GiB**; следовательно не-expert часть core примерно **3.1832 GiB**.
- Scalar Lloyd 1-bit PLE: **2.6823 GiB**, heldout PPL 7.7626 против BF16 7.4901 (+3.64%); 2-bit PLE — 5.0665 GiB и лучшее качество.
- Цель 10 decimal GB = **9.3132 GiB**.

Пусть effective bits per routed expert parameter равны \(b\). Тогда:

\[
\text{expert storage GiB} = 60\frac{b}{16}=3.75b
\]

\[
\text{active routed bytes/token} \approx 1.0066\times10^9\frac{b}{8}\text{ bytes}=125.8b\text{ MB/token}
\]

При 100 MB/s и 100 tok/s SSD budget — <1 MB/accepted token. Даже при \(b=1\) нужно <1% miss rate. При \(b=0.74\) без кэша это около 92 MB/token; требуемый hit rate — >98.9%.

Важно: если все compressed experts resident в RAM/VRAM, SSD traffic перестаёт быть главной проблемой, но тогда ограничение — память. Это разные ресурсы, их нельзя смешивать.

### 2.1 Узкое storage-окно

Если принять 1-bit PLE 2.6823 GiB и текущую compressed non-expert часть core 3.1832 GiB, то на routed experts остаётся:

\[
9.3132 - 2.6823 - 3.1832 = 3.4477\text{ GiB}
\]

что соответствует:

\[
b \le \frac{3.4477}{60}\times16 = 0.919\text{ bit/param}
\]

Если оставить хотя бы 0.3 GiB на metadata/runtime structures, уже нужно около **0.84 bit/param**. Это совпадает по порядку с выводом Phase 2C о необходимости примерно 1.03–1.11 effective bits/param; различие зависит от того, какие metadata и какая PLE-конфигурация учитываются.

Таким образом, sub-1-bit по routed experts — не «желательно», а практически необходимо даже для storage-only варианта, и это ещё не доказывает speed/memory feasibility.

---

## 3. Обязательное различие метрик

В обзоре различаются:

1. **Размер файла** — сколько байт занимает checkpoint на SSD.
2. **Bytes read/token** — сколько весов реально читается при autoregressive decode на один accepted token.
3. **Resident RAM/VRAM** — что должно постоянно находиться в памяти.
4. **FLOPs** — арифметическая работа активного пути.
5. **Decode latency** — реальная скорость autoregressive generation после decoding/decompression/kernel overhead.

Метод может уменьшать файл, но не ускорять decode; может ускорять GPU decode, но не помещаться в RX570; может уменьшать resident memory, но требовать SSD traffic на два порядка выше лимита.

---

## 4. Совместное представление нескольких экспертов

### 4.1 Shared base + residual / residual restoration

**ResMoE** (KDD 2025, Mengting Ai et al.) — один из ранних вариантов: barycenter/shared expert plus per-expert residual. Заявлено one-shot, data-agnostic, без retraining; на Mixtral/Switch/DeepSeek до 75% reduction параметров эксперта при сопоставимом качестве. Но результаты Mixtral в первичной таблице неблагоприятны при агрессивных вариантах: базовый Mixtral WikiText PPL 3.87, а многие baseline/ResMoE конфигурации заметно хуже. RESCODE позже прямо показывает слабость ResMoE: при 50% expert-memory reduction Mixtral average accuracy ResMoE 0.4475 против RESCODE 0.6096.

**RESCODE** (EMNLP 2026, Hyunwoo Yang, Minjun Kim, U Kang) — сильнейший найденный residual-code метод. Идея:

\[
\hat W_i = S_G + A_G\,\mathrm{diag}(z_i)\,B_G
\]

где \(S_G\) — saliency-weighted база кластера, \(A_G,B_G\) — cluster-shared low-rank bases, \(z_i\) — компактный diagonal residual-code конкретного эксперта. Плюс output-guided fitting по calibration data.

Подтверждено первичным источником:

- модели: Qwen1.5-MoE-A2.7B, Mixtral-8x7B, DeepSeek-MoE-16B;
- compression: главные таблицы на 25% и 50% expert-memory reduction;
- Mixtral 50%: average accuracy RESCODE 0.6096 против baseline 0.6772; Qwen 50%: 0.5466 против baseline 0.6008;
- deployment на B200: resident memory 46.7 GB против 87.0 GB full, decode 149.9 tok/s против 158.5 tok/s;
- требуется calibration corpus DCLM и output-guided fitting; это не полное переобучение, но и не zero-data/zero-compute метод;
- официальный код существует.

Ограничение: даже идеальный перенос даёт только 2× по экспертам в проверенном режиме. Для Qwen4 нужно порядка 20× по хранению экспертов. RESCODE может быть множителем перед quantization, но сам не является ответом.

### 4.2 Shared low-rank bases / cross-expert low-rank factorization

**SLBF** (Findings EMNLP 2026, Tianxiao Cao et al.) — наиболее релевантный современный data-free reconstruction метод. Формула:

\[
\hat W_i = A_i\Phi\left(\sum_j w_{ij}U_jV_j\right)
\]

Авторы сравнивают с MoBE и pruning/merging. Таблица параметров одной projection:

- standard: \(n d_1 d_2\)
- pruning/merging: \(n' d_1 d_2\)
- MoBE: \(n d_1 r + m r d_2 + nm\)
- SLBF: \(n d_1 r + m k(r+d_2-k)+nm\)

Сильная сторона: метод проверен на **Qwen3-30B-A3B-Instruct-2507** — архитектурно близкой granular MoE (128 experts, top-8). На Qwen3-30B при 24% total parameter reduction average 84.3 против 84.9 у original; при 36% — 82.4. Это лучший quality-preserving structural evidence среди найденных работ. Для Mixtral при 24% compression average 70.7 против original 72.5; при 30% — 70.6.

Важные оговорки:

- «data-free» не означает «без оптимизации»: веса reconstruction обучаются AdamW по weight reconstruction objective, но без calibration dataset и без downstream fine-tuning;
- compression ratio в главной таблице — по total model, а не только по routed experts;
- нет доказательства сохранения качества при 5–20×;
- факторы \(A,U,V\) после reconstruction ещё нужно хранить и квантовать; их распределение может быть менее сжимаемым, чем исходные веса;
- inference speed для целевых CPU/RX570 не показан.

**TD-MoE** (ICLR 2026) делает Tucker decomposition по expert dimension с whitening и rank allocation. В собственной статье заявлены сильные результаты на Qwen2-57B-A14B и Mixtral: при 20% compression почти lossless, при 40–60% лучше MoE-SVD/NAEE. Однако независимая работа `Rethinking the Role of Tensor Decompositions in Post-Training LLM Compression` (EMNLP 2026) на Qwen3-30B-A3B получает противоположный вывод: TD-MoE существенно хуже matrix-based MoBE; авторы объясняют это structural mismatch и heavy-tailed spectra expert unfolding. Это прямой конфликт evidence. Из-за независимой репликации и фундаментального spectral argument TD-MoE нельзя считать надёжным направлением для Qwen4.

### 4.3 Expert merging с сохранением routing-conditioned outputs

**PuzzleMoE** (Yushu Zhao, Zheng Wang, Minjia Zhang; arXiv 2511.04805 / ICML 2026) — fine-grained element-wise merging. Метод хранит merged matrix и packed mask/sign bits, повторно используя 3 почти неиспользуемых exponent bits BF16. Идея:

\[
W^{merged}=M_{sim}\odot\frac{|W_i|+|W_j|}{2}+(1-M_{sim})\odot(M_{sal,i}\odot|W_i|+M_{sal,j}\odot|W_j|)
\]

\[
\hat W_i=(-1)^{S_i}\odot M_i\odot W^{merged}
\]

Подтверждено:

- модели: Mixtral, DeepSeek-MoE, Qwen1.5-MoE, **Qwen3-30B-A3B**;
- Qwen3-30B 50% sparsity: Wiki PPL 9.50 против 8.70, average 71.2 против 72.6;
- Mixtral 50%: Wiki PPL 4.36 против 3.84, average 72.6 против 74.1;
- end-to-end throughput до 1.80× на Mixtral за счёт custom Triton decode-GEMM;
- при объединении с symmetric group quantization заявлено 4.8× compression с accuracy drop 1.7% для Mixtral и 1.0% для DeepSeek;
- официальный код есть, включая Qwen3-30B-A3B и Triton kernel.

Это один из самых сильных практических результатов. Но 4.8× — далеко от нужных ~20× по routed experts. Triton kernel GPU-oriented; перенос на RX570/CPU не показан. Метод может быть preprocessing-множителем, но не решает цель сам.

### 4.4 D2-MoE, MoE-SVD, PARSER

**D2-MoE** (ICML 2025) разлагает \(W_i=W_b+\Delta W_i\), delta low-rank/sparse с Fisher merging. На Mixtral 60% compression average 0.52 против original 0.63, Wiki 6.46 против 3.98; на Qwen2-57B 40% average 0.58 против 0.59, но Wiki 8.19 против 5.12. На 80% compression throughput лучше, но Wiki 12.95 — уже существенная деградация. Не подходит как доказанный путь к 20× без quality loss.

**MoE-SVD** (ICML 2025) использует selective SVD, shared V matrix и trimming U matrices. На Mixtral 20% compression average 0.58 против 0.63; 40% — 0.50; 60% — 0.37. Это слабее современных SLBF/PuzzleMoE/RESCODE. Официальный репозиторий, указанный в статье (`lliai/MoE-SVD`), на момент проверки не найден. Не shortlist.

**PARSER** (EMNLP 2026) улучшает residual sparsification с учётом output importance. При «90% compression ratio» авторы сжимают только residual matrices последних двух третей layers, поэтому фактическая peak GPU memory reduction всего 36% на Qwen и 33.9% на DeepSeek. Это хороший пример опасности сравнения nominal compression ratio и real memory. Не подходит как доказательство 10 GB.

---

## 5. Quantization / vector quantization / entropy coding

### 5.1 QMoE — единственный подтверждённый sub-1-bit MoE precedent

**QMoE: Practical Sub-1-Bit Compression of Trillion-Parameter Models** (Elias Frantar, Dan Alistarh, MLSys 2024). Это наиболее важный первичный источник для цели.

Что сделано:

- data-dependent GPTQ-like quantization отдельных experts в ternary или 2-bit;
- ternary grid row-wise `{wmin,0,wmax}`;
- высокая natural sparsity нулей: c2048 ternary 88.6%;
- fixed-to-variable dictionary coding, 2^16 UINT16 codewords; co-designed CUDA kernel decoding fused with matrix-vector multiplication;
- compressed inference не распаковывает весь checkpoint целиком как BF16.

Точные результаты:

- SwitchTransformer-c2048, C4 validation loss: BF16 1.18; QMoE 2-bit 1.20; ternary 1.26;
- additional validation c2048: BF16 / 2-bit / ternary — arxiv 1.31/1.34/1.42, github 0.99/1.05/1.13, stackexchange 1.15/1.17/1.22, wiki 1.20/1.24/1.32;
- compression c2048: full checkpoint 3142 GB → 158.6 GB, 19.81× overall, **0.807 bit/param**;
- compression time c2048: 16 часов на одной A6000 при 160K calibration samples;
- GPU kernels были быстрее или сопоставимы с BF16 matvec, end-to-end overhead <5% относительно идеализированного uncompressed execution на 4×A6000 или 8×3090.

Почему это не доказывает цель для Qwen4:

1. SwitchTransformer — encoder-decoder top-1 MoE; Qwen4 — top-8 из 256. Активный bytes/token в 8 раз больше при той же доле параметров.
2. c2048 — 1.6T параметров и очень широкие experts; избыточность и робастность к ternary могут быть намного выше.
3. QMoE использует GPU CUDA kernels; у цели CPU ≤2 cores и RX570-class GPU. Нет реализации для RX570/CPU.
4. Calibration требует activation statistics и в оригинале GPU/CPU-memory heavy pipeline. Это не полное переобучение, но и не мгновенный data-free PTQ.
5. Paper не измеряет Qwen-like granular experts (малые intermediate sizes, 256 experts/layer).

Тем не менее это единственный метод, доказавший, что sub-1-bit MoE — не фантазия в принципе.

### 5.2 Независимый screening на образцах Qwen4

Проведён маленький CPU-only numerical screening без скачивания checkpoint. Через range requests прочитаны отдельные expert slabs:

- layer 0 `gate_up_proj` expert 0;
- layer 0 `down_proj` expert 0;
- layer 20 `gate_up_proj` expert 127;
- layer 39 `down_proj` expert 127.

Для каждого row применён простой RTN на grid `{row_min,0,row_max}`. Затем измерены zero fraction, entropy, relative Frobenius error и реализован greedy fixed-to-variable dictionary coding в формате QMoE. Результаты:

| tensor | zero frac | entropy bit/weight | QMoE-like coded bit/weight incl. row metadata | rel. Frobenius error |
|---|---:|---:|---:|---:|
| L0 gate_up E0 | 0.9403 | 0.386 | 0.649 | 0.895 |
| L0 down E0 | 0.8834 | 0.636 | 0.897 | 0.821 |
| L20 gate_up E127 | 0.9256 | 0.457 | 0.671 | 0.882 |
| L39 down E127 | 0.8771 | 0.660 | 0.916 | 0.816 |

Грубая weighted оценка по размерам gate/up и down: около **0.742 bit/weight**, что соответствует **2.78 GiB** для 60 GiB BF16 routed experts. Арифметический total с 1-bit PLE и текущей non-expert compressed core частью:

\[
3.1832 + 2.6823 + 2.7834 = 8.6489\text{ GiB}
\]

Это ниже 9.313 GiB, но только при очень сильных допущениях:

- quality ternary GPTQ сохранится — не доказано;
- 1-bit PLE acceptable — не доказано для полной capability;
- sample slices репрезентативны — не доказано;
- metadata/router/vision/runtime вписываются в оставшиеся ~0.66 GiB — не доказано;
- compressed representation можно исполнять без full unpack в RAM — не доказано на целевом hardware.

Самое важное: **storage-only арифметика внезапно не выглядит абсурдной**, но именно качество, память и decode являются блокерами.

### 5.3 AQLM, GPTVQ, QuIP# — additive/vector quantization

**AQLM** — additive quantization, state-of-the-art PTQ около 2 бит. Для Mixtral 1.98 bit: Wiki PPL 4.61 против 3.46 FP16, C4 5.75 против 5.02, average accuracy 67.68 против 72.33. CPU kernel до ~4× faster than FP32 для friendly configurations, но результаты quality на 2 битах не lossless. AQLM не достигает нужного ~0.8 bit/param и использует calibration/optimization.

**GPTVQ** — vector quantization с маленькими LUT для mobile CPU. На Mixtral 2.25 bpv 4D: Wiki PPL 5.16 против 3.84 FP16, zero-shot avg 69.3 против 75.9. На mobile CPU 3.125-bit Llama3-8B: footprint -19% и token rate +10% против INT4. Важно как доказательство, что VQ может быть CPU-friendly, но битность всё ещё в 2.5–4 раза выше требуемой.

**QuIP#** — Mixtral 2.01 bit: Wiki 4.75, C4 5.89, avg 66.34. Не решает цель по размеру.

### 5.4 TileQ и low-rank quantization

**TileQ** (ICML 2026) — fine-tuning-free PTQ с 2D tiling shared low-rank factors across experts. Особенно важен тем, что тестирован на Qwen3-30B-A3B, Qwen3-Next-80B-A3B, Mixtral, DeepSeek, Qwen1.5.

На Qwen3-30B-A3B:

- FP16 Wiki 8.07, MMLU 79.6;
- 2-bit TILEQv Wiki 10.1, MMLU 71.3;
- 3-bit TILEQs Wiki 8.58, MMLU 77.9.

То есть 3-bit почти приемлем, 2-bit уже заметно деградирует. Дополнительный low-rank overhead для Qwen3-30B оценён авторами всего в ~0.041 bit/weight против 0.427 bit у per-expert low-rank. Это хорошее инженерное направление, но не sub-1-bit. Заявленные latency improvements получены на GPU A800 и не переносимы напрямую на RX570/CPU.

### 5.5 MoEQuant, MiLo, MC/PMQ, MoPEQ

**MoEQuant** (ICML 2025) — expert-balanced sampling + affinity-guided quantization. При 4-bit на Mixtral average 55.58 против FP 56.80; при 3-bit average 49.75 против 56.80. Это сильное 3–4-bit качество, но битность слишком высока.

**MiLo** (MLSys 2025) — 3-bit quantized MoE + mixture of low-rank compensators + Tensor Core-friendly INT3 kernels. Mixtral MiLo-s2: memory 21.0 GB, Wiki PPL 3.9076, average accuracy выше базовых RTN/GPTQ/HQQ. Но это W3A16 и memory 21 GB только для Mixtral; для Qwen4 experts масштаб хуже. Не решает 10 GB/5 GiB memory.

**MC/PMQ** (ICLR 2025) — mixed-precision expert quantization + dynamic pruning. В первичной таблице при average 2.54 bit accuracy drop 3.8%, при 2.05 bit — 8.0%, при 1.57 bit — 16.8%. Это прямой negative evidence против уверенности в acceptable quality около 1.5–2 bit.

**MoPEQ** — mixed precision 2/3/4 bit per expert для vision-language MoE. Полезен как allocation strategy, но не даёт требуемой битности.

### 5.6 MINE и entropy-coded inference

**MINE** показывает lossless entropy coding поверх уже quantized dense LLM. На Llama3.1-8B 2.1-bit EntQuant effective bitrates 2.24/3.43 bits/weight и speedups 2.52×/1.48× на RTX4060Ti/RTX5090. Главный урок: entropy coding может ускорять memory-bound decode, если decoding fused в kernel. Но это GPU CUDA/vLLM, dense models, и effective bitrate зависит от уже quantized distribution. Потеря точности задаётся нижележащим quantizer; MINE сам качество не спасает.

---

## 6. Parameter tying, tensor decomposition, implicit weight generation

**Weight sharing / parameter tying.** FoldGPT, DeltaLLM и related layer-sharing methods обычно удаляют/делят transformer blocks или weights across depth, часто требуют recovery fine-tuning/distillation и дают десятки процентов compression, не 20×. Они не эксплуатируют specifically MoE expert redundancy и не имеют evidence на Qwen4-like 256-expert top-8. Для исходной задачи это не самостоятельное решение.

**Tensor decomposition.** Как указано выше, TD-MoE имеет противоречивые результаты. Независимый EMNLP 2026 анализ прямо утверждает fundamental mismatch между shared subspaces tensor decompositions и heterogeneous representations modern LLMs. Даже при благоприятном исходе compression ratios 20–60% недостаточны.

**Hyper-Compression / implicit hyperfunction.** Hyper-Compression кодирует веса как индексы/trajectory lengths динамической системы. На LLaMA2-7B заявлено 2.60× с малой потерей; для pruned TinyLLaMA до 16×, но уже с заметной потерей. Метод восстанавливает параметры слоёв перед inference и parallelizes decompression/inference; для autoregressive decode не показана устойчивая схема, которая одновременно избегает materializing weights и не платит decompression каждый token. Нет evidence на MoE, нет sub-1-bit quality-preserving result, нет RX570/CPU decode evidence. Не shortlist.

---

## 6.1 Точные форматы хранения и overhead, насколько они раскрыты первичными источниками

Ниже — только формулы из статей/кода. Если авторы не дают closed-form или не включают часть overhead, это указано явно.

### QMoE

Формат compressed linear layer в официальном коде:

- `w_comp`: массив UINT16 codewords, variable length per row;
- `row_off`: INT32 offsets, `(height+1)` значения;
- `ter_minmax`: BF16 min и max на row, то есть 32 бита/row;
- shared decoding dictionary: \(2^{16}\) entries, каждая entry 64 бита, то есть 512 KiB на модель, амортизируется across tensors;
- compressed bits по одной матрице примерно:

\[
\frac{16N_{codes}+32(h+1)+32h}{hw}+\frac{2^{16}\cdot64}{N_{all\ weights\ using\ dictionary}}
\]

где \(h\) — число rows, \(w\) — row width, \(N_{codes}\) — total codewords. В test-коде authors используют упрощённое metadata accounting \(64\cdot len(row\_off)\), что почти совпадает при больших \(h\).

Важно: format variable-length; random access без decode state не бесплатен. GPU kernel читает compressed stream построчно и fused-decodит его в matvec.

### PuzzleMoE + quantization

Appendix A.8.1 даёт точную average bitwidth при 50% merging и 3-bit symmetric group quantization:

\[
\mathrm{Avg\ bitwidth}=(2_{\mathrm{sign}}+1.58_{\mathrm{compressed\ mask}}+3_{\mathrm{quant}}+0.125_{\mathrm{per-group\ scale}})/2=3.35
\]

Compressed mask принадлежит `{01,10,11}`, поэтому требует \(\log_2 3\approx1.58\) бита. Деление на 2 — следствие 50% merging. Это объясняет заявленное \(16/3.35\approx4.8\times\) compression. В таблице: Mixtral PuzzleMoE 3.35 bits Wiki 4.50 / avg accuracy 72.4; AWQ 3.25 bits Wiki 4.41 / avg 73.0. То есть PuzzleMoE почти не проигрывает plain AWQ, но это всё ещё 3.35 bit/original weight, а не sub-1-bit.

### RESCODE

Формат:

\[
\hat W_i=S_G+A_G\operatorname{diag}(z_i)B_G
\]

Residual memory сравнивается как:

- ResMoE: \(O(r(d_{in}+d_{out})N)\)
- RESCODE: \(O(r(d_{in}+d_{out})C)\)

где \(N\) — число experts, \(C\) — число clusters. Фактическое хранилище включает cluster bases \(S_G\), low-rank bases \(A_G,B_G\), expert codes \(z_i\), singleton experts, cluster assignments и sensitivity-dependent bit allocation. Единой closed-form bits/param авторы не дают, потому что budget allocation non-uniform; exact accounting зависит от singleton ratio и bit allocation. Это важный overhead caveat.

### SLBF

Для одной projection authors дают точные parameter counts:

- standard: \(n d_1d_2\)
- pruning/merging: \(n'd_1d_2\)
- MoBE: \(nd_1r+mrd_2+nm\)
- SLBF: \(nd_1r+mk(r+d_2-k)+nm\)

где \(n\) — experts, \(m\) — shared bases, \(r\) — intermediate dimension, \(k\) — basis rank, \(nm\) — mixing coefficients. Gauge fixing удаляет \(mk^2\) redundant parameters. Это parameter count, а не encoded entropy size; factors пока считаются в float precision. После quantization нужны дополнительные scales/metadata, которые paper не нормирует под sub-1-bit target.

### TileQ

Paper раскрывает overhead decomposition. Базовое quantization cost:

\[
d_{basic}=d+\frac{d_{fp}}{g}
\]

где \(d\) — target bit width, \(g\) — group size, \(d_{fp}\) — scale precision.

Per-expert low-rank extra:

\[
\Delta b_{per-expert}\approx r d_{fp}\left(\frac1i+\frac1o\right)+\frac{r^2d_{fp}}{io}
\]

1D shared low-rank extra:

\[
\Delta b_{1D}\approx \left(\frac{r}{Ki}+\frac{r}{o}\right)d_{fp}
\]

TileQ 2D extra:

\[
\Delta b_{TileQ}\approx r d_{low}\left(\frac{M}{Ko}+\frac{N}{Ki}\right)
\]

plus negligible \(r^2d_{fp}/(Koi)\) singular values. Для Qwen3-30B example authors оценивают TileQ overhead около 0.041 bit/weight против 0.257 bit у 1D sharing и 0.427 bit у per-expert low-rank. Это именно overhead поверх 2/3-bit quantized weights, не total sub-1-bit format.

### D2-MoE и MoE-SVD

D2-MoE paper записывает static storage после delta decomposition как approximately:

\[
(n\cdot p\%+s\%/2)m
\]

в notation статьи: \(n\) — experts, \(m\) — original per-expert parameter scale, \(p\%\) — сохраняемая доля delta parameters, \(s\%/2\) — shared base contribution. Точное приведение к bits/param зависит от pruning format/index overhead, который не полностью нормирован в main text.

MoE-SVD даёт parameter reduction ratio:

\[
\frac{2mr+rn}{Nmn}
\]

для compressed/original parameters, где \(N\) — число experts, \(r\) — rank, matrix \(m\times n\). Это parameter count before quantization; indices/metadata и optional LoRA не включены в единую deployment bitstream formula.

### AQLM / GPTVQ / QuIP#

- AQLM хранит additive codebook indices и codebooks; exact average bits зависит от числа codebooks, codebook width и grouping. В paper explicit caveat: reported average bits учитывают только quantized weights, а параметры, оставленные в floating precision, не включаются. Поэтому published 1.98 bit/param нельзя напрямую считать полным checkpoint bitstream.
- GPTVQ использует \(\log_2(k)/d\) bits per value для VQ indices плюс codebook overhead; paper задаёт overhead 0.125 или 0.25 bit/value для сравнений. Mobile deployment использует small LUTs.
- QuIP# аналогично требует хранения lattice/vector indices, sign/flips/scales и metadata; published average bitwidth — research quantization operating point, не полная системная модель памяти.

### MINE / entropy coding

MINE — lossless entropy coding поверх уже quantized tensors. Нет универсальной fixed bits/param formula: effective bitrate определяется эмпирическим distribution quantized weights и auto-tuned ANS parameters. Overhead включает entropy tables/tile offsets/kernel tune metadata. MINE может уменьшить file/memory traffic только относительно уже выбранного quantizer; он не делает 3-bit quality лучше и не превращает BF16 в sub-1-bit.

### Hyper-Compression

Hyper-Compression хранит compact representation параметров через hyperfunction/dynamic-system indices. У статьи нет развёрнутой random-access bitstream model для MoE или autoregressive decode. Восстановление весов происходит layer-wise перед inference; если делать это один раз, weights materialize in memory, если каждый token — возникает repeated decompression cost. Это ключевой unresolved systems blocker.

---

## 7. Отрицательные результаты и конфликты evidence

1. **Phase 1 уже измерил:** эксперты Qwen4 почти не похожи pairwise cosine; mean-expert prediction оставляет relative Frobenius error ~0.935; independent rank-128 SVD ошибка ~0.739–0.786. Это против простого общего базиса.
2. **Phase 2B:** exact-object fractional LP cache traffic даже с 4 GiB — 59.78 MB/token и bandwidth-only upper bound 1.673 tok/s; нужно <1 MB/token.
3. **Phase 2C:** sensitivity-weighted scalar scaling дал только best mean improvement 1.317%; routed expert compression не получил нового positive evidence.
4. **Tensor decomposition конфликт:** TD-MoE paper positive, independent `Rethinking...` negative на Qwen3-30B.
5. **Sub-2-bit quality degradation:** MC/PMQ, AQLM/GPTVQ/TileQ показывают заметную деградацию к 2 битам; требуемая битность ещё ниже.
6. **Сжатие файла ≠ решение:** RESCODE/PARSER/ResMoE часто считают memory по-разному; nominal 90% residual compression может означать только ~36% peak memory reduction.
7. **Entropy coding не создаёт качество:** QMoE/MINE кодируют уже quantized weights losslessly или near-losslessly; если ternary quantization разрушает функцию, entropy coding ничего не исправит.

---

## 8. Итоговая оценка направлений

### Подтверждено первичными источниками

- Sub-1-bit MoE storage технически возможен на SwitchTransformer-c2048 с QMoE: 0.807 bit/param, minor quality loss, custom CUDA fused decode.
- SLBF сохраняет почти исходное качество на Qwen3-30B-A3B при 24–36% total parameter reduction, но это не sub-1-bit.
- PuzzleMoE сохраняет большую часть качества на Qwen3-30B-A3B при 50% expert merging и достигает 4.8× в сочетании с quantization на Mixtral/DeepSeek.
- TileQ 3-bit почти сохраняет качество Qwen3-30B, 2-bit уже заметно хуже.
- Все сильные практические speed results получены на NVIDIA GPUs/custom kernels, не на CPU 2 cores/RX570.

### Измерено самостоятельно этим агентом

- На малых sampled expert slices Qwen4 row-wise ternary RTN имеет zero fraction 87.7–94.0%.
- QMoE-like dictionary coded rate на четырёх samples: 0.649–0.916 bit/weight including row metadata.
- Но direct weight reconstruction error того же RTN: 0.816–0.895 relative Frobenius.
- Это не measurement качества модели и не measurement decode speed.

### Гипотезы

- GPTQ/activation-aware компенсация может сделать ternary Qwen4 experts функционально приемлемыми, несмотря на большой weight error. Это только гипотеза, основанная на QMoE c2048.
- Structural compression SLBF/PuzzleMoE/RESCODE может мультиplicatively уменьшить объём перед ternary coding. Совместимость и компаундирование ошибок не доказаны.
- Некоторую часть non-expert core можно сжать сильнее, особенно embedding/output matrices. Качество не доказано.

### Окончательный gate

**NO-GO для production/implementation по исходной цели.** Единственное разумное research-исключение: проверить QMoE-style activation-aware ternary compression на маленьком наборе реальных activation Hessians для Qwen4. До такого измерения нельзя честно утверждать даже storage-feasibility с сохранением capability.
