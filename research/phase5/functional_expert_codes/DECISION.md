# DECISION — Phase 5 functional expert factorization

## Verdict

**NO-GO для tested bounded CPU implementation. INCONCLUSIVE для fully-converged paper-scale SLBF/RESCODE. BLOCKED для любого full-MoE PASS из-за insufficient coverage.**

## Количественный итог

лучший measured 2x candidate `rescode_functional_budget2x` имеет mean active-slot relative L2 0.7055, median 0.9785, p90 1.0130 и full-top8 mixture mean 0.7020 на 44 fully-covered validation rows. Заранее зафиксированный STOP gate: mean routed mixture или active-slot relative L2 >0.20 либо p90 >0.40 при 2x означает сильное разрушение функций. Он сработал для всех measured 2x candidates.

4-bit physical accounting формально дает 0.926 effective bits для SLBF budget4x и 0.818 для ResCode budget4x, но true-2x ResCode q4 составляет 1.950 bits/original parameter; routed quality во всех cases catastrophic. Следовательно, storage-only результат не является успехом.

## Ответ на главный вопрос

В tested subset screen общие обучаемые базы и compact residual codes **не сохранили expert functions** при moderate 2x/4x compression. Даже до quantization routed errors существенно превышают допустимые 5%/10%. Quantization факторов не является главной проблемой: основная ошибка уже существует в BF16 factorized representation.

## Execution verdict

- SLBF: exact execution требует materialization reconstructed dense matrices или невыгодной runtime generation из-за nonlinear `Phi`; runtime memory benefit не доказан.
- ResCode: execution без materialization возможен алгебраически. Isolated per-expert FLOPs ratio 1.94x для r=384 и 1.62x для r=256; с cluster reuse 2x/r384 всё равно минимум 1.06x для ideal one-cluster top-8, то есть no-extra-FLOPs нарушен.

## Почему не PASS

1. STOP quality gate сработал.
2. Coverage недостаточен: layer 0/top32 вместо representative full MoE layer.
3. Нет BF16 end-to-end teacher evidence.
4. Нет multi-domain regression evidence.
5. Runtime execution constraints не выполняются.

## Что не доказано

Это не доказательство универсальной невозможности RESCODE/SLBF. Paper-scale optimization, larger calibration и полный end-to-end teacher могут улучшить качество. Однако они не отменяют independent execution/FLOPs constraints и не были доступны в CPU-only bounded screen.

## Воспроизведение

```bash
# activation capture, после применения experiments/llama_cpp_activation_dump.patch к локальному llama.cpp
# packaged mixed corpus sha256: 2787edf528c0db8647bb5967a74ae70fa31a36689508052125b76212c8cfa4eb
bash experiments/phase5/functional_expert_codes/capture_mixed_activations.sh

# subset screen
PYTHONPATH=src:. python3 experiments/phase5/functional_expert_codes/run_subset_screen.py --weight-steps 40 --output-steps 20

# deliverables
python3 experiments/phase5/functional_expert_codes/make_deliverables.py

# tests
PYTHONPATH=src:. python3 -m pytest -q tests/test_phase5_functional_expert_codes.py
```

Raw artifacts: `results/phase5/functional_expert_codes/subset_screen_raw.json`, `subset_screen_training_stability_quick.json`, `EXPERT_PARETO.csv`, `PHYSICAL_ACCOUNTING.json`.
