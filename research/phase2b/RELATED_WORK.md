# Phase 2B: related work audit

Проверены первичные или близкие к первичным источники. External claims не считаются reproduced results для Qwen4-35B-A3B.

## Structural/channel MoE pruning

### Attribution-Guided and Coverage-Maximized Pruning

Ding et al., ICML/PMLR 2026, *Attribution-Guided and Coverage-Maximized Pruning for Structural MoE Compression*.

Заявления paper:

- redundancy concentrated in a few channels even inside high-importance experts;
- 50% or 25% structural pruning jointly with 4-bit quantization;
- memory footprint Qwen3-30B-A3B reduced by 5.27×;
- attribution-based coverage objective.

Что метод потенциально улучшает: total storage and active computation одновременно, потому что удаляются intermediate channels. Не доказывает automatically memory traffic при SSD streaming и не является нашим measured result.

Значение для нас: прямое подтверждение, что neuron/channel-level granularity важнее whole-expert pruning. Но Qwen3-30B-A3B не Qwen4-35B-A3B, и external accuracy claims требуют independent validation.

### TENP

*Trapezoidal Expert Neuron Pruning For Mixture-of-Experts*, ACL Findings 2026.

Метод сохраняет routing topology, но применяет neuron pruning внутри менее важных experts, с layer-dependent trapezoidal allocation. Paper claims small accuracy drop в некоторых DeepSeek/Qwen evaluations и даже improvement on some code generation tasks; последнее следует трактовать осторожно как benchmark-specific.

Что улучшает: storage и active expert parameters. Не решает random expert access pattern само по себе.

### Fisher-MoE / Less-is-MoE

Fisher importance на intermediate dimensions; claims that tiny task-critical dimensions exist and naive removal may collapse specific capabilities. Важно методологически: mean aggregate quality может скрывать catastrophic task-specific degradation.

## Whole-expert pruning and cooperative criteria

### REAP

Router-weighted Expert Activation Pruning: saliency \(S_j\) усредняет router gate × norm expert output. Уменьшает total expert storage/count, но criterion independent per expert. Calibration data strongly affects safety.

### HOPE

Higher-Order Pruning of Experts, arXiv 2609.18916 / llm-compressor documentation. Uses pairwise expert co-selection/interaction and solves small quadratic program per layer. Это ближе к mathematically cooperative pruning, но всё ещё pruning whole experts, не joint output error minimization в смысле нашей гипотезы A.

### RAZOR

RAZOR оценивает replaceability expert через consensus residuals и router refill: важно не magnitude самого expert output, а damage после удаления с учётом surviving experts and promoted replacement. Это сильная functional baseline для expert deletion. Training-free, available in llm-compressor. Уменьшает storage and active compute if experts removed; random access working set may improve, но quality зависит от calibration.

## Super Experts

Su et al., *Unveiling Super Experts in Mixture-of-Experts Large Language Models*, ICLR 2026 / arXiv:2507.23279.

Основной вывод: очень малое число experts может быть критически важным; pruning even 3 out of 6144 в Qwen3-30B-A3B may cause catastrophic repetitive/uninformative output. Super Experts связаны с rare extreme activation outliers и systematic outlier mechanism. Distribution model-specific and data-agnostic по claims authors.

Значение для нас: frequency или average contribution недостаточны. Rare critical experts должны явно защищаться/анализироваться. Это прямое предупреждение против naive pruning.

## Speculative/prefetching MoE

### MoE-SpeQ

arXiv:2511.14102, 2025. Uses quantized model as high-fidelity predictor for expert selection and proactive prefetch/offload. Reports INT4 draft expert-selection fidelity около 90.9% total accurate prediction в described Qwen-MoE setup, из них substantial soft matches. Это systems result: reduces latency/memory traffic exposure, не уменьшает logically required storage само по себе.

Важно: high prediction fidelity не равен zero SSD traffic. Для 100 tokens/s нужно учитывать misprediction bytes, prefetch lead time, bandwidth, queueing и accepted tokens.

### AcceptMoE

arXiv:2608.02989, 2026. Commitment-weighted self-sizing verifier expert sets for speculative decoding. Uses offline verification traces to weight positions by marginal commitment probability and restrict/prioritize experts. Это наиболее релевантная работа для `unique expert bytes / accepted output token`, но она не устраняет fundamental cold miss volume при маленьком cache.

## Sub-1-bit representations

### BitNet b1.58

Native 1.58-bit ternary LLM trained from scratch. Это не post-hoc compression existing Qwen4. Показывает, что low-bit architectures могут работать при training-time adaptation, но не доказывает возможность сжать уже trained Qwen4 experts до sub-1-bit без качества потерь.

### BitNet Distillation / BitDistill

Fine-tuning off-the-shelf full-precision LLM into 1.58-bit task-specific model. Claims up to 10× memory savings and CPU speedups for specific tasks, but requires continual pretraining/distillation. Это выходит за cheap post-hoc compression и не является evidence for complete general-capability preservation without retraining.

### BTC-LLM

Sub-1-bit quantization via binary codebook and learnable transformation; reports 1.11–0.7 bits on LLaMA/Qwen/FBI-LLM families with modest zero-shot degradation in authors' evaluation. Potentially relevant mathematically, но требует careful primary-code/revision audit и не доказывает MoE expert quality или SSD feasibility.

## Вывод для experimental design

Related work поддерживает приоритет:

1. neuron/channel-level structured pruning вместо whole-expert-only pruning;
2. functional replaceability/consensus residual criteria вместо frequency/magnitude;
3. защита rare super experts;
4. joint/cooperative criteria are plausible, но должны быть validated on held-out activations;
5. speculative prefetch может уменьшить latency exposure, но не отменяет fundamental bytes/accepted-token budget;
6. sub-1-bit quality обычно требует training/distillation или transformation, поэтому cheap post-hoc path к 10 GB остаётся недоказанным.
