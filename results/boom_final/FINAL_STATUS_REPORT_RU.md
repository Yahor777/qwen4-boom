# Qwen4-Boom: итоговый статус

Сформировано автоматически: 2026-12-12T14:30:30Z

## Решение

**NO_RELEASE_GO** — релиз по исходным одновременным gates не объявлен.

## Проверка acceptance gates

| Gate | Статус | Лучшее подтверждённое | Пробел |
|---|---|---|---|
| `model_identity` | PASS_PARTIAL |  | none for identity |
| `package_bytes` | PASS_FOR_FALLBACK_ONLY | hybrid fallback 19,761,910,616 B with mmproj; densemix2 19,819,939,520 B | package gate alone passes, but joint profile fails |
| `ram` | FAIL_OR_UNPROVEN | best logical active scan densemix 1787.399 MiB/token before physical amplification; Windows smoke RSS about 12.3-13.2 GiB | orders of magnitude; no bounded runtime proof |
| `vram` | PARTIAL_MEASURED | Vulkan cache0 peak process dedicated 2.904 GiB | not whole-device/system attribution and not joint with RAM/SSD/speed |
| `cpu` | PARTIAL_MEASURED | benchmarks used 4 logical threads pinned to logical processors 0-3, interpreted as 2 physical cores+SMT | physical topology enforcement not proven |
| `ssd` | FAIL_OR_UNPROVEN | strict arithmetic budget 1 MB/output token; current logical active scan ~1.87 GB/target scan before amplification | requires simultaneous dynamic/low-bit execution, exact amortization, near-1x physical reads |
| `speed` | MEASURED_FAIL | hybrid Windows RX570 CPU-only AVX2 decode 4.911 tok/s warm 5.117; Vulkan cache0 4.703 | about 20x speed gap before stricter memory enforcement |
| `quality` | MEASURED_FAIL_OR_UNPROVEN | BF16 PPL 5.4098; hybrid fallback PPL 5.8641 KLD 0.217780; q3d6 KLD 0.215371 | quality gap remains; task-level noninferiority not proven |
| `context128k_1m` | UNVERIFIED | layout-specific arithmetic: q4 KV/indexer + densemix nonrouted weights alone require about 8.37 GiB at 1M single sequence and 10.13 GiB for 10x128K, before overhead | requires new compressed memory/attention layout or rejection of simultaneous strict 1M/concurrency gates |
| `parallel10` | SHORT_PASS_NOT_FULL_PROOF | 10/10 short isolation requests completed; aggregate 2.749 tok/s, no sentinel leaks | not long workload, not joint strict memory/context/speed |
| `vision` | FUNCTIONAL_SMOKE_ONLY | real synthetic image request passed on Windows/RX570; controlled harness added but not run | controlled vision eval and BF16 comparison not run |
| `offline` | PARTIAL | release boom-final-20261212-c exists publicly; manifest hash matches pinned value and all file/part asset size+sha256 metadata match | full clean-directory offline validation incomplete |
| `exact_mtp` | FAIL_OR_INCONCLUSIVE | small selective-control integrated MTP exact 3/3 short only; owner audit says not default/long proof | fixed IDs+binary/flags/checkpoint attribution and long-context proof missing |

## Канонический teacher

BF16 teacher SHA256: `da4fab999440ce8039fa289293da1233cb4ad7575da4cff1562def3a9ca1f033`; heldout PPL: `5.4098` ± `0.26941`.

## Доступный fallback-пакет

GitHub release `boom-final-20261212-c` проверен: PASS_RELEASE_ASSETS_PRESENT_AND_MANIFEST_HASH_MATCH.
Assets: `16`; manifest hash совпадает, размеры и sha256 всех файлов/part assets совпадают с manifest metadata.
Это лучший рабочий fallback, но не final release по strict gates.

## Скачивание и запуск fallback на Windows

Текущий проверенный fallback-пакет публикуется в GitHub release `boom-final-20261212-c`. Используются только E: для моделей/artifacts; C:/D: не трогать.

```powershell
# из чистой папки проекта на Windows
.\download.ps1
.\build.ps1
.\start.ps1
```

`download.ps1` проверяет SHA256 parts и assembled GGUF/mmproj. `start.ps1` запускает текущий fallback, но это НЕ выполнение strict final gates: измеренный RSS около 12.3-13.2 GiB и decode около 5 tok/s. Запуск является рабочим fallback/диагностикой, а не RELEASE_GO.

## Pareto / главный bottleneck

SSD budget at strict gate is 1 MB/output token. Even routed experts alone require extreme simultaneous compression/dynamic width and exact multi-token amortization; dense/output/router/PLE/KV are additional. This dominates candidate selection beyond package bytes.

## Границы evidence

- measured и analytical значения хранятся раздельно в manifests; analytical arithmetic не является measured speed.
- cloud/T4 результаты не являются RX570 acceptance.
- 6 GiB/8GiB/relaxed SSD — development diagnostics only, не final success.
- отсутствие RELEASE_GO означает невыполнение хотя бы одного simultaneous original gate.
