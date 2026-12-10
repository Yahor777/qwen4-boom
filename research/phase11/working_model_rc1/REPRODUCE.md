# REPRODUCE — Phase11 working model RC1

CPU-only. Требуется local ignored teacher cache `data/phase5/ple_compensation/teacher_activations_s256_all.npz`; полный original PLE checkpoint не используется и на VM отсутствует. Phase10 codec state является regeneration prerequisite и не committed из-за размера/intermediate status.

```bash
python3 experiments/phase10/value_metric_ple/explore_metric_vector_codebooks.py
python3 experiments/phase11/working_model_rc1/analyze_head_causal.py
python3 experiments/phase11/working_model_rc1/train_extra_pvq_configs.py
python3 experiments/phase11/working_model_rc1/build_adaptive_candidates.py
python3 experiments/phase11/working_model_rc1/functional_adapter_screen.py
python3 experiments/phase11/working_model_rc1/pack_bounded_candidate.py
python3 experiments/phase11/working_model_rc1/benchmark_streaming_encoder.py
python3 experiments/phase11/working_model_rc1/write_phase11_outputs.py
python3 experiments/phase11/working_model_rc1/validate_phase11_results.py
pytest -q tests/test_phase11_working_model_rc1.py
```

Порядок важен: causal ranking используется только как calibration-derived allocation signal; validation/test не используются для fitting selectors, thresholds, codebooks, adapter или model selection. Encoding each row использует только собственное original value. `train_extra_pvq_configs.py` также детерминированно экспортирует `PVQ_ENCODING_GRAM_BLOCKS.npz`, необходимый streaming encoder. Layout использует 4096-byte section alignment для совместимости с Agent1 `RC1_CONTRACT` из PR41.

`pack_bounded_candidate.py` создает deterministic sparse bounded artifact и exact vectors. `streaming_encoder.py` — offline one-time encoder canonical raw BF16 rows; `streaming_builder.py` — production direct builder для машины, где есть full encoded rows. Команды:

```bash
python3 experiments/phase11/working_model_rc1/streaming_encoder.py original_ple_rows.bf16 encoded_rows.plenc1 --config research/phase11/working_model_rc1/PLE_CANDIDATE.json
python3 experiments/phase11/working_model_rc1/streaming_builder.py encoded_rows.plenc1 PLE_RC1_DIRECT.bin --config research/phase11/working_model_rc1/PLE_CANDIDATE.json
```

На этой VM такие команды не выполнялись: full canonical raw BF16 PLE и full encoded rows отсутствуют. Нельзя считать analytic direct file size существующим файлом.
