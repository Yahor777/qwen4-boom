# DECISION: H7 progressive width против текущего q3_K/direct-I/O layout

## Статус

**FAIL_CURRENT_LAYOUT_AS_TRAFFIC_REDUCTION / INCONCLUSIVE_FOR_REPACKED_LAYOUT**. Это layout arithmetic + deterministic simulation на реальном GGUF metadata, не runtime speed/quality proof и не RX570 measurement.

## Гипотеза

H7 k320 теоретически уменьшает expert traffic на 25%, если up rows и down columns можно читать channel-granular. Проверяемая системная гипотеза: текущий fused q3_K GGUF layout может дать эту экономию через direct-I/O row/column skipping без repack.

## Исходные хэши и данные

- Model: `/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf`
- Model sha256: `803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`
- Script sha256: `143506058776fc3adb697cdd4849630f9d3b832492d9a15c4b3ad366d1d2c163`
- JSON sha256: `abc1917c9054005dabc4741ec23af00032571029e47b0ff674a91e91d2242647`
- Проверенный tensor layer10: `ffn_gate_up_exps.weight` dims `(2048,1024,256)`, q3_K; `ffn_down_exps.weight` dims `(512,2048,256)`, q3_K.
- q3_K: 256 input values/block, 110 bytes/block. Поэтому gate/up row = 880 B, down row = 220 B. Один expert pair = 1,351,680 B.

## Точный запуск

```bash
python3 runtime/boom_final/tools/analyze_h7_q3k_directio_layout.py \
  /home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf \
  --model-sha256 803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2 \
  --output results/boom_final/h7_q3k_directio_layout/h7_q3k_directio_layout.json
```

## Результат

Ratio физических bytes к full expert pair, меньше 1.0 = экономия:

| k | ideal logical, если down columns бесплатно skippable | current down logical | random scattered direct-I/O mean | best-case contiguous direct-I/O |
|---:|---:|---:|---:|---:|
| 256 | 0.667 | 0.833 | **0.996** | 0.836 |
| 320 | 0.750 | 0.875 | **1.002** | 0.879 |
| 384 | 0.833 | 0.917 | **1.003** | 0.921 |
| 448 | 0.917 | 0.958 | **1.003** | 0.964 |

При k320 random scattered selection имеет mean ~120 contiguous runs из 320 rows; после 4 KiB direct-I/O alignment почти весь gate_up expert всё равно затрагивается. Даже идеально contiguous k320 сохраняет только ~12.1% expert-pair traffic, потому что down columns в текущем q3_K row-block layout не дают contiguous skippable ranges.

## Интерпретация

1. **Текущий GGUF layout не может реализовать H7 traffic saving.** Scattered token-dependent top-k rows приводят к 4 KiB amplification; down side вообще не даёт экономии, потому что два 256-column q3_K blocks interleaved внутри каждой down row.
2. **Tier A decode-full-block/mask не решает strict SSD gate:** он может сократить FLOPs, но не bytes read/token.
3. **Tier B требует нового physical layout/conversion**, а не маленького runtime patch: channel/cluster-granular или transposed/repacked representation с отдельно читаемыми units. Для down это должно сохранить или честно переупаковать q3 codes/scales; иначе качество изменится отдельно от H7.
4. Даже perfect H7 k320 — только ~25% от routed expert share; по integrated estimate routed experts составляют ~19.6% total active scan, значит model-wide effect лишь ~4.9%. H7 не закрывает strict 1 MiB/token gate сам по себе.

## Byte ledger

- Full expert pair: 1,351,680 B.
- k320 current-layout logical lower bound без down saving: 1,182,720 B (87.5%).
- k320 random scattered simulated direct-I/O mean: 1,353,888 B (100.16% full), то есть no saving/слегка хуже из-за alignment.
- k320 best-case contiguous direct-I/O: 1,187,840 B (87.9%).

## Ограничения

- Random scattered indices — neutral simulation, потому что tokenwise H7 index sets не входят в integrated artifacts. Это не доказывает поведение каждого реального selection, но best-case contiguous контроль показывает верхнюю границу текущего layout.
- Не выполнялся model inference, PPL/KLD, RX570/Vulkan или реальный NVMe benchmark.
- Не учитывалось возможное merge reads across neighboring experts для baseline full sequential reads; это не меняет вывод, потому что sub-row H7 reads не могут merge across expert boundaries.
- Вывод относится к q3_K fused tensors в проверенном checkpoint. Другой physical layout может изменить результат.

## Решение

**Не инвестировать в H7 runtime gather поверх текущего q3_K GGUF как traffic optimization.** Следующий проверяемый шаг — offline repacked-layout feasibility: сначала lossless/quality-separated channel-unit format для up+down с measured read amplification и downstream quality, затем runtime prototype. До такого layout H7 остаётся quality-side local evidence, а не ускорителем.
