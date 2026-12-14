# Phase 13 — EVAL_PROTOCOL

Классификация: **pre-registered evaluation protocol**, зафиксировано до новых GPU runs Phase13.

## Ресурсы и evidence boundary

- GPU owner: этот Agent4 session; другие агенты CPU-only.
- Device: Tesla T4, 15360 MiB. T4 — diagnostic, не RX570 evidence.
- Искусственный cap Phase12 900s не наследуется. При этом не утверждается бесконечный/неоплаченный бюджет: каждая GPU job идёт через `GPU_QUEUE.json`, checkpoint/reuse и accounting; платные внешние jobs запрещены.
- Полный BF16 checkpoint отсутствует и не скачивается. Controlled surrogate = IQ3_XXS core + exact BF16 PLE. Это не parity original BF16.

## Зафиксированный screen protocol

Corpus: Phase8 balanced independent corpus, 7 chunks x 512 tokens. Для сопоставимости с Phase12 используется тот же sequential reference `phase8_ref_sequential.kld`. Это validation/diagnostic corpus, не закрытый final test. Train/calibration = chunks0-3, validation = chunks4-6 для recovery. Выбор codec для downstream screen не использует validation/test tuning: кандидаты заранее перечислены в GPU_QUEUE.

Canonical surrogate gates остаются diagnostic: mean-domain KLD <=0.03, worst-domain mean KLD <=0.05, PPL ratio <=1.05; pooled mean отдельно. Для release дополнительно нужны original BF16 parity, broad abilities, RX570 speed и runnable complete artifact; surrogate screen сам по себе release не доказывает.

## Предварительно зарегистрированные кандидаты

1. external BF16 identity control — обязан быть near-zero KLD и bitwise/equivalence controlled;
2. gguf_q8_0, gguf_iq4_nl, scalar_lloyd4/3/2_rms — exact numerical dequantization replacement rows;
3. uniform PVQ17/PLENC1 M17 — exact decode rows, encoded offline из canonical BF16 rows с Phase11/Agent3 codebooks/grams;
4. PVQ33 blocked, если точные H33 codebooks/assignments отсутствуют: нельзя выдумывать codec;
5. recovery pilot только после positive validation slope/screen, один bounded arm; rank16 Phase12 не повторять.

## Metrics

Per-token KLD, delta NLL, top1, mean-domain KLD (unweighted mean of domain means), worst-domain mean, pooled mean, p90/p99, PPL ratio where available, paired cluster bootstrap by whole domain chunk. Все входы/outputs SHA256. Generation отдельно от teacher-forced KLD.

## Запреты

Не считать byte ledger моделью; не считать controlled replacement integrated packed codec; не использовать T4 throughput как RX570; не тренировать/выбирать по validation rows; не использовать final test; не коммитить веса/большие tensors.
