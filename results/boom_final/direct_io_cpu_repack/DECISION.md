# DECISION: direct-I/O CPU_REPACK full-tensor staging

## Статус

**PASS_BOUNDED_CORRECTNESS_FIX / NOT_SPEED_EVIDENCE**. Исправлен P0 loader defect: canonical CPU_REPACK direct-I/O full-model load больше не падает в `ggml_backend_cpu_repack_buffer_set_tensor` при bounded chunked read. Это Linux/cloud correctness evidence, не RX570 и не strict-gate speed proof.

## Гипотеза

CPU extra buffers типа `CPU_REPACK` являются non-host и выполняют целый tensor repack в `set_tensor`; их нельзя корректно заполнять partial chunks с nonzero offset. Поэтому bounded direct-I/O loader обязан для таких tensors сначала собрать полный raw tensor в host staging, затем вызвать один full-tensor `ggml_backend_tensor_set`.

## Patch и хэши

- Patch: `runtime/boom_final/patches/llama-direct-io-cpu-repack-full-tensor.patch`
- Patch sha256: `74820642cf8d21a6bb8dc1974829652ea59bd12ebe722aa7534acde2d56abd17`
- Patch forward dry-run: PASS; reverse dry-run: PASS; patched output byte-identical reference copy.
- Test artifact: `results/boom_final/direct_io_cpu_repack/test_llama_moe_stream_cpu_repackfix.json`
- Test artifact sha256: `e12d830d9d7621a3d2b6b5b584578580430a6def840bbd1f1a12ea4acd437cf6`
- Tested `libllama.so.1.1.0` sha256: `5670d6079575f514cd51581d10e47c84a5b6e5d952cda1b5cb5cbda39353de5e`
- Model sha256: `803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`

## Точный запуск

```bash
CUDA_VISIBLE_DEVICES='' /usr/bin/time -v \
  /home/ubuntu/repos/llama-stream-work/build-stream/bin/test-llama-moe-stream \
  /home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf \
  /tmp/test-llama-moe-stream-repackfix.json
```

Внутри harness: `LLAMA_BOOM_IO_STAGE_BYTES=1048576`, `LLAMA_BOOM_IO_FAIL_CLOSED=1`, direct-I/O baseline затем streamed metadata-only load.

## Measured result

- Exit status: `0`; JSON status `PASS_METADATA_ONLY_EXPERT_LOAD`.
- До fix coordinator canonical CPU build: rc134, `repack.cpp:5176 GGML_ASSERT(size == ggml_nbytes(tensor))`.
- После fix baseline direct-I/O full-model load завершился, CPU_REPACK tensors реально repacked (`q4_K_8x8` lines в stderr), затем streamed load завершился.
- Wall 51.24s, max RSS 18,627,552 KiB во время full baseline load; это ожидаемо для whole-model baseline и не является streamed memory claim.
- Streamed model buffer bytes: 4,943,502,848 против baseline 18,784,706,048; reduction 13,841,203,200 равен logical external expert bytes.
- Streamed RSS delta после baseline free: 4,961,996,800 B; file-backed model RSS/PSS в streamed metadata-only режиме: 0.
- Probe expert bytes: 450,560; direct probe stage peak 451,072; buffered bytes 0; fallback events 0.

## Семантика и tradeoff

1. Для CPU non-host extra buffer partial `set_tensor` невозможен, потому что backend перепаковывает весь tensor целиком. Full staging является минимальным correctness-preserving вариантом без изменения quantization/runtime format.
2. Physical/direct-I/O chunking сохраняется: файл по-прежнему читается bounded aligned chunks через fixed stage; full staging является memory copy destination только для CPU-repack tensors.
3. Это компромисс памяти: transient host allocation до размера одного largest CPU-repack tensor плюс fixed read stage. В canonical log весь CPU_REPACK buffer pool 405 MiB, поэтому это bounded model-dependent memory, но не zero-cost. Для strict <=2GiB RAM нужно отдельно измерить largest tensor и attributable peak на target build.
4. GPU/non-host buffers с async upload path не затронуты; host buffers не затронуты.
5. Если allocation fails, vector allocation завершает load exception/fail-closed вместо assert/abort.

## Ограничения

- Не доказывает generation speed, numerical parity или RX570 behavior.
- Full-model baseline потребляет много RAM по design; strict memory оценивается только streamed/lazy configuration отдельно.
- Не измерен largest CPU_REPACK tensor отдельно; следующий memory handoff должен добавить exact per-tensor staging maximum в ledger.
- Windows canonical binaries остаются stale до coordinator-controlled rebuild.

## Решение

**Интегрировать patch как P0 correctness fix.** Не использовать его как evidence ускорения. Следующий полезный шаг — добавить точный `largest_full_tensor_stage_bytes` в I/O ledger и затем проверить strict memory attribution на target-like memory budget.
