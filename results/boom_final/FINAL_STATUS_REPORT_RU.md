# Qwen4-Boom: итоговый статус

Сформировано автоматически: 2026-12-12T19:38:49Z

## Решение

**NO_RELEASE_GO** — релиз по исходным одновременным gates не объявлен.

## Проверка acceptance gates

| Gate | Статус | Лучшее подтверждённое | Пробел |
|---|---|---|---|
| `model_identity` | PASS_PARTIAL |  | none for identity |
| `package_bytes` | PASS_FOR_FALLBACK_ONLY | hybrid fallback 19,761,910,616 B with mmproj; densemix2 19,819,939,520 B | package gate alone passes, but joint profile fails |
| `ram` | PARTIAL_MEASURED_NOT_FINAL | streamed lazy-PLE RX570 32-token diagnostic: peak RSS 853,991,424 B; exact post-request RSS 726,544,384 B decomposed into 627,843,072 B resident private + 98,619,392 B resident mapped/image with zero unclassified; 19.15 GB model-file mapping only 64,753,664 B resident after 32 tokens, increasing by only 491,520 B from post-load; batched Windows attribution scanner mechanics separately synthetic-validated with exact 32 MiB target file match and 8 MiB touched resident control, zero query errors | resident candidate is within 2 GiB for this tiny diagnostic only, not final: scan not synchronized peak and scanner full-model consistency not yet rerun; private commit 4.217 GiB/nonresident private 3.589 GiB is commit backing and cannot be assigned to RAM or VRAM from MEM_PRIVATE; Job caps constrain commit not resident RAM; shared-page/unmapped-cache ownership, Vulkan object attribution, long context, concurrency and enforcement remain unresolved |
| `vram` | PARTIAL_MEASURED | streamed lazy diagnostic device model+context+compute 2,932,597,604 B = 2.731 GiB with 1 GiB MoE cache; prior Vulkan cache0 process dedicated 2.904 GiB | about 269 MiB nominal margin before unknown driver/runtime allocations; exact system-wide/device attribution and long-context/parallel memory unproven |
| `cpu` | PARTIAL_MEASURED | CPU topology measured: logical processors 0-3 exactly two physical cores with both SMT siblings; prior benchmarks used logical 0-3 | affinity enforcement under all runtimes still needs validation; physical topology itself now confirmed |
| `ssd` | MEASURED_FAIL | measured RX570 streamed warm request: 6.844 GB physical/system-wide read integral for one 32-token request; independent attribution run: about 8.583 GB physical read integral for load plus 32 generated tokens; system cache decreased rather than increased, confirming direct-I/O disk traffic is real demand | no measured quality-preserving mechanism closes the roughly 100x strict routed-traffic gap: cache oracle misses 98.4 MB/token at 1 GiB; topK is catastrophic downstream; broad width costs +34/+94% teacher-KLD for only 1.14/1.33x; current-layout direct-I/O H7 reads about 92.3% of full expert bytes; correction/re-encoding classes are null; cross-expert sharing and trained low-rank/shared bases are information-theoretically rejected |
| `speed` | MEASURED_FAIL | streamed RX570 warm generation 2.22-2.34 tok/s; two concurrent aggregate 1.98 tok/s; prior non-streamed fallback around 5 tok/s diagnostic | about 45x below 100 tok/s even before strict simultaneous enforcement; disk traffic, not cache policy alone, is the measured bottleneck |
| `quality` | MEASURED_FAIL_OR_UNPROVEN | BF16 PPL 5.4098; hybrid fallback PPL 5.8641 KLD 0.217780; q3d6 KLD 0.215371; densemix2 PPL 5.9003 KLD 0.241962 diagnostic | quality gap remains and every tested traffic-reduction mechanism either fails quality or is structurally insufficient. Final trained shared-basis falsification: even independent per-expert SVD r64 has 68% weight error versus about 2.3% for q3_K; quantization/correction/topK/low-rank/sharing cannot currently reach strict active-byte budgets near BF16 quality |
| `context128k_1m` | UNVERIFIED | layout-specific arithmetic: q4 KV/indexer + densemix nonrouted weights alone require about 8.37 GiB at 1M single sequence and 10.13 GiB for 10x128K, before overhead | requires new compressed memory/attention layout or rejection of simultaneous strict 1M/concurrency gates |
| `parallel10` | MEASURED_FAIL_OR_UNPROVEN | 10/10 short isolation requests completed in prior fallback; new streamed parallel2 measured 48/48 tokens but aggregate only 1.977 tok/s and 218.8 MB read/output token | no traffic amortization measured at 2 concurrent requests in disk-saturated streaming layout; 10 active concurrent strict-gate workload remains impossible/unproven |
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

`download.ps1` проверяет SHA256 parts и assembled GGUF/mmproj. `build.ps1` применяет текущий combined local patch к pinned llama.cpp в отдельных assistant-owned paths `E:\qwen4-boom-llama.cpp-stream-worktree` и `E:\qwen4-boom-llama.cpp-build-stream-avx2`, не изменяя старый пользовательский checkout; noncanonical dirty worktree fail-closed. На машине владельца текущие streaming binaries признаны stale относительно canonical patch, поэтому новые correctness/resource claims требуют rebuild и новых hashes. `start.ps1` теперь по умолчанию запускает guarded direct-I/O streamed-expert diagnostic (parallel1, ctx512, batch/ubatch32, 1 GiB MoE cache, resource guard), а не stock mmap. Это всё ещё НЕ strict final gates: измеренная скорость streamed RX570 около 2.2-2.3 tok/s, старый non-streamed fallback около 5 tok/s использовал RSS порядка 12.3-13.2 GiB. Запуск является рабочим fallback/диагностикой, а не RELEASE_GO.

## Pareto / главный bottleneck

SSD budget at strict gate is 1 MB/output token. Even routed experts alone require extreme simultaneous compression/dynamic width and exact multi-token amortization; dense/output/router/PLE/KV are additional. This dominates candidate selection beyond package bytes.

## Границы evidence

- measured и analytical значения хранятся раздельно в manifests; analytical arithmetic не является measured speed.
- cloud/T4 результаты не являются RX570 acceptance.
- 6 GiB/8GiB/relaxed SSD — development diagnostics only, не final success.
- отсутствие RELEASE_GO означает невыполнение хотя бы одного simultaneous original gate.
