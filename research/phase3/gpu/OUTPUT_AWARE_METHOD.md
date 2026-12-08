# Output-aware g²-weighted GPTQ: методика

## Статус метода

Проверенная гипотеза:

\[
y=\sum_e g_e f_e(x), \qquad \Delta y_e=g_e\Delta f_e(x), \qquad
L_e=\sum_x g_e(x)^2\|\Delta f_e(x)\|^2 .
\]

В рамках этой гипотезы Hessian для локальной квадратичной модели строился как

\[
H_e^{g^2}=\sum_x g_e(x)^2 x x^\top
\]

для входов `gate/up`; для `down` вместо `x` использовались соответствующие reference hidden states

\[
h_e(x)=\operatorname{silu}(xW_g^\top)\odot(xW_u^\top).
\]

Это новая экспериментальная модификация, а не утверждение о том, как работает опубликованный QMoE.

## Что показал аудит официального QMoE

Использовались публичные источники:

- paper: <https://arxiv.org/abs/2310.16795>;
- official implementation: <https://github.com/IST-DASLab/qmoe>;
- `gptq.py`: <https://github.com/IST-DASLab/qmoe/blob/main/gptq.py>;
- `quant.py`: <https://github.com/IST-DASLab/qmoe/blob/main/quant.py>;
- `switch.py`: <https://github.com/IST-DASLab/qmoe/blob/main/switch.py>.

Факты из официальной реализации:

1. `hessian(inp)` вычисляет обычную невзвешенную ковариацию `inp.T @ inp`; routing probability там не входит.
2. GPTQ Hessians собираются отдельно для каждого expert по tokens, реально routed в этот expert.
3. Routing probabilities используются при последующем распространении compressed expert outputs через модель, но не как множитель `g²` в Hessian.
4. Default damping в публичном CLI — `percdamp=0.1`; `actorder` по умолчанию выключен; `groupsize=-1` по умолчанию, но groupwise режим поддерживается.
5. Ternary режим в официальном `quant.py` использует asymmetric min/max levels, а не симметричную схему из предыдущего simplified screen.

Поэтому ближайший воспроизводимый baseline для данного эксперимента — **matrix-level official-QMoE-core GPTQ с unweighted routed Hessian**. Он обозначен в результатах `qmoe_unweighted`.

## Что является exact, а что нет

Exact на уровне матричного GPTQ core:

- damped Hessian;
- inverse-Hessian upper-Cholesky compensation;
- blockwise sequential compensation;
- official ternary min/max quantization rule;
- official asymmetric affine 2-bit quantization rule;
- groupwise scale/zero refresh внутри compensation loop.

Не exact end-to-end QMoE:

- Qwen4 MoE top-8 архитектура отличается от Switch Transformer top-1 pipeline, для которого написан официальный `switch.py`;
- reference здесь — local mixed IQ2/IQ3 GGUF surrogate, не original BF16 checkpoint;
- `down` inputs вычислены аналитически из reference `gate/up`, а не captured forward hooks из полной HF/PyTorch модели;
- storage — research random-access zlib block container, не official QMoE custom compressed format и bespoke CUDA kernels;
- teacher-forced hidden activations, не autoregressive generation.

Следовательно, результаты можно использовать для сравнения Hessian weighting и matrix/function-space quality, но нельзя называть полным воспроизведением published QMoE end-to-end.

## Данные

- Diverse corpus: English, Russian, Python code, math, JSON/tool.
- 7,680 обработанных token positions.
- Calibration: 5,124 positions.
- Heldout validation: 2,466 positions.
- Layers: 10 и 39.
- Router IDs и input vectors capture: local bounded `llama-imatrix` research hook.
- Routing probabilities: softmax router logits, затем renormalization по фактическим top-8 IDs.
- Sanity check: top-1 ID из activation vector/router weights совпал с записанным router ID в 100% positions для обоих слоёв.

## Sample gate и охват

Для каждого expert требовались минимум 128 calibration и 64 validation active samples.

- Layer 10: eligible 85/256 experts; они покрывают 74.40% validation routed slots.
- Layer 39: eligible 106/256 experts; они покрывают 76.15% validation routed slots.

Experts с insufficient samples не считаются PASS и не заменялись в joint evaluation. Поэтому joint mixture error относится к simultaneous replacement всех eligible experts, а не полному сжатию всех 256 experts. Замена blocked experts могла бы только ухудшить полный результат; вывод STOP не зависит от этого limitation.

## Конфигурации

Методы:

1. `rtn` — official-quantizer round-to-nearest без GPTQ compensation;
2. `qmoe_unweighted` — official-QMoE-core GPTQ с unweighted routed Hessian;
3. `g2_weighted` — тот же GPTQ core, но Hessian взвешен `g²`.

Bit widths: ternary и 2-bit. Group sizes: 128 и 64. Основной damping: 0.1. Дополнительный limited sensitivity: 0.01 на шести representative experts.

## Метрики

Для каждого eligible expert измерены:

- mean/p95/p99 expert output relative L2 error только на active validation rows;
- packed physical bytes;
- bits/parameter включая scales, zeros, block metadata и container metadata;
- random-access 4-row zlib block size;
- Python zlib decode time.

Для каждой конфигурации измерены:

- simultaneous weighted mixture error после замены всех eligible experts;
- mean/p95/p99;
- domain breakdown;
- paired difference `g2_weighted - qmoe_unweighted` по одним и тем же experts.

Teacher KL и NLL не измерялись: кандидаты уже не проходят function-space gate, а для честного KL/NLL потребовалось бы внедрение quantized experts в end-to-end runtime. Такое внедрение после STOP не оправдано.
