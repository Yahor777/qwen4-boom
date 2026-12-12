# Qwen4-Boom: итоговый статус

Сформировано автоматически: 2026-12-12T16:26:34Z

## Решение

**NO_RELEASE_GO** — релиз по исходным одновременным gates не объявлен.

## Проверка acceptance gates

| Gate | Статус | Лучшее подтверждённое | Пробел |
|---|---|---|---|
| `model_identity` | PASS_PARTIAL |  | none for identity |
| `package_bytes` | PASS_FOR_FALLBACK_ONLY | hybrid fallback 19,761,910,616 B with mmproj; densemix2 19,819,939,520 B | package gate alone passes, but joint profile fails |
| `ram` | FAIL_OR_UNPROVEN | Windows Job Object hard cap and suspended-before-assignment synthetic validation pass; resident streaming prototype bounds controlled Python slots but full qwen4exp still assumes complete host expert tensor storage | file-backed/page-cache attribution and actual bounded full-model integration unresolved; strict 2 GiB far from current runtime |
| `vram` | PARTIAL_MEASURED | RX570 DXGI dedicated memory 8,531,038,208 B; Vulkan cache0 peak process dedicated 2.904 GiB | process/device counter mapping and strict <=3 GiB joint enforcement not proven |
| `cpu` | PARTIAL_MEASURED | CPU topology measured: logical processors 0-3 exactly two physical cores with both SMT siblings; prior benchmarks used logical 0-3 | affinity enforcement under all runtimes still needs validation; physical topology itself now confirmed |
| `ssd` | FAIL_OR_UNPROVEN | PDH physical disk telemetry validated on Windows; exact MTP nmax2 measured scan counts imply idealized logical weight traffic about 1074.7-1511.3 MiB/output before physical amplification | strict 1 MiB/output budget remains roughly three orders away; per-process physical traffic and bounded full-model integration unresolved |
| `speed` | MEASURED_FAIL | controlled exact external reduced-vocab MTP on cloud CPU reaches at most about 1.22x on code prompt and regresses on Russian; Windows/RX570 fallback remains around 5 tok/s measured diagnostic | still about 20x below 100 tok/s on Windows fallback before strict memory enforcement; multilingual acceptance and active bytes dominate |
| `quality` | MEASURED_FAIL_OR_UNPROVEN | BF16 PPL 5.4098; hybrid fallback PPL 5.8641 KLD 0.217780; q3d6 KLD 0.215371; densemix2 PPL 5.9003 KLD 0.241962 diagnostic | quality gap remains; broad q3 dense and raw IQ1 output compression measured rejected; current same-package mixed-bit expert recipe increases routed execution bytes/token and is not conversion-ready |
| `context128k_1m` | UNVERIFIED | layout-specific arithmetic: q4 KV/indexer + densemix nonrouted weights alone require about 8.37 GiB at 1M single sequence and 10.13 GiB for 10x128K, before overhead | requires new compressed memory/attention layout or rejection of simultaneous strict 1M/concurrency gates |
| `parallel10` | SHORT_PASS_NOT_FULL_PROOF | 10/10 short isolation requests completed; aggregate 2.749 tok/s, no sentinel leaks | not long workload, not joint strict memory/context/speed |
| `vision` | FUNCTIONAL_SMOKE_PASS_NOT_QUALITY_PROOF | controlled Linux CPU synthetic eval PASS 6/6 with exact model/mmproj hashes; prior real synthetic image request also passed on Windows/RX570 | synthetic smoke only; no broad vision benchmark, no BF16 teacher comparison, no strict-resource vision run |
| `offline` | PARTIAL | release boom-final-20261212-c exists publicly; manifest hash and asset metadata match; already present Windows E: fallback model+mmproj exactly match release SHA256 | full clean-directory offline assembly validation incomplete; runtime strict gates unaffected |
| `exact_mtp` | SMALL_CPU_EXACT_PASS_NOT_FULL_PROOF | integrated and external reduced-vocab MTP exact token/content 3/3 in controlled fixedsplit/exactfull CPU runtime; rv32/rv64 nmax2/nmax3 pass | default kernels, long context, 10 concurrency, RX570/Vulkan and fast batch-invariant matmul unproven |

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
