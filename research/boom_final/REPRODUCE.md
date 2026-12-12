# REPRODUCE — Qwen4-Boom fallback package

Статус: **PARTIAL / NO_RELEASE_GO**. Это лучший воспроизводимый fallback-пакет и guarded diagnostic runtime, а не доказанное выполнение strict acceptance gates.

## Что скачивается

Release `boom-final-20261212-c`:

- `Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf`, 19,147,716,088 bytes, SHA256 `1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1`
- `mmproj-Qwen4-35B-A3B-Q8_0.gguf`, 614,194,528 bytes, SHA256 `c9fef59704ee06d4dfdc462515f7553377c2e49a8ff771b0a6f5d63d3b6ffb21`
- model payload total: **19,761,910,616 bytes** из decimal limit 20,000,000,000 bytes

`download.ps1` скачивает exact-size/sha256-verified release parts, собирает файл атомарно и не перезаписывает несовпадающий существующий файл.

Runtime: pinned llama.cpp `59b716523f1ba73be12a9f0f51eb4c072b7fa523` плюс current combined local patch `runtime/boom_final/patches/llama_cpp_full_local_diff_59b7165.patch` (SHA256 `b6702d7954f2e2db54991bb9ef4d756c8e49eece2774a7886abd5f58c7ed84c5`).

## Windows install

Требования: Windows PowerShell, Git, CMake, MSVC/Build Tools, Vulkan SDK для RX570 build. Работать только в согласованных каталогах на `E:`.

```powershell
git clone --branch devin/boom-final-gpu --single-branch https://github.com/Yahor777/qwen4-boom.git
cd qwen4-boom
powershell -ExecutionPolicy Bypass -File .\download.ps1 -WeightsRoot E:\qwen4-boom-models
powershell -ExecutionPolicy Bypass -File .\build.ps1
```

`build.ps1` по умолчанию использует отдельные assistant-owned paths `E:\qwen4-boom-llama.cpp-stream-worktree` и `E:\qwen4-boom-llama.cpp-build-stream-avx2`, применяет combined patch и не изменяет старый пользовательский checkout `E:\qwen4-boom-llama.cpp`. Если streaming worktree уже существует с отличающимися local changes, скрипт fail-closed отказывается его модифицировать; используйте clean separate `-LlamaCppDir`/`-BuildDir` или восстановите worktree вручную. Существующие пользовательские build/source directories не считаются доверенными, если их binary/shared-library hashes не совпадают с current runtime manifest. На машине владельца текущие streaming binaries после read-only проверки признаны stale относительно canonical patch; до новых correctness/resource claims нужен rebuild.

## Windows guarded diagnostic start

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

Endpoint: `http://127.0.0.1:9940/v1/chat/completions`.

Текущие defaults: direct-I/O streamed experts, `parallel=1`, `ctx=512`, `batch/ubatch=32`, `moe-cache=1024 MiB`, Windows Job/private-commit guard, system-available stop threshold 5 GiB, conservative E: free-space threshold 40 GiB. Это development diagnostic, не strict acceptance. CPU-only streamed-expert mode запрещён: streamed experts требуют GPU/external-backend path.

`smoke.ps1`, `run.ps1` и `validate_strict_rx570.ps1` сейчас fail-closed by default, потому что являются legacy/incomplete harnesses и могли запускать unguarded mmap full-model execution. Не используйте их как acceptance proof.

## Что уже измерено

- Package size gate измеренно проходит: 19.7619 GB < 20 GB.
- Streamed RX570 diagnostic реально генерирует токены, но warm generation только около 2.2-2.3 tok/s.
- 32-token resident RAM diagnostic candidate около 692.8 MiB после запроса, но private commit/driver-backed memory, long context и concurrency не закрыты; это не final RAM gate.
- q3_K hybrid fallback quality: heldout PPL около 5.86, teacher KLD около 0.218 против BF16 teacher PPL 5.4098; near/noninferior quality gate не закрыт.
- MTP correctness exact только в controlled fixedsplit/exactfull cloud-CPU environment; measured speed break-even или отрицательный, RX570/default-kernel/long-context exactness не доказаны. MTP отключён в fallback profile.

## Strict validation

Полного strict validator сейчас нет. До ACCEPTANCE требуются одновременно: exact eager/streamed parity, enforceable resident RAM attribution включая file-backed/cache, VRAM/driver attribution, physical SSD traffic, physical core policy, BF16-quality comparison, 128K-1M context, 10 active concurrent requests и RX570 speed >=100 accepted output tok/s. Текущий честный статус — **NO_RELEASE_GO**.
