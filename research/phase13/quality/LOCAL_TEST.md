# Phase 13 — LOCAL_TEST

Использованная проверка на исследовательской машине:

```bash
PYTHONPATH=src python3 -m pytest -q
```

Дополнительные runtime checks:

1. exact BF16 external replacement identity: mean KLD около нуля, Same top p = 100%;
2. PVQ17 encoder committed test vectors: 0 decoded BF16 bit mismatches;
3. generation strict final runs: full coverage, no missing-row fallback;
4. GPU accounting: каждый launch записан в `GPU_ACCOUNTING.json`, failures counted.

Ограничения: captures/model/cache artifacts в `/home/ubuntu/data` не являются репозиторными файлами; их hashes зафиксированы в manifests. Тесты репозитория проверяют committed metrics/docs/scripts, не наличие 40GB model files.
