# P0 runtime parity и fail-closed: решение

Статус: **PASS в ограниченном runtime-correctness объёме**. Это не speed acceptance, не RX570/Vulkan результат, не доказательство sampling/noninferiority и не long-context/MTP proof.

## Гипотеза

Если streamed external expert bytes и lazy-read path исполняются корректно, то control-режим `hostcache`, который заранее читает те же веса на host, но использует тот же MoE-cache/GPU execution path, должен дать побитово те же full logits на заранее замороженных позициях, что и `streamed`.

Формально для каждой строки logits \(r\) требовалось:

\[
\forall i\in[0,248320): f32_{hostcache}(r,i)=f32_{streamed}(r,i)
\]

Проверка выполнялась как точное equality после round-trip float32, `max_abs=0.0`, плюс SHA256 little-endian float32 байтов строки в `capture_digests.json`.

## Замороженный протокол

Протокол был зафиксирован до прогона и не менялся после coordinator aid:

- raw prompt `2+2=`: input IDs `[17,10,17,28]`; forced IDs `[20,198,198,17]`; logit positions `[3,4,5,6,7]`; greedy steps 4.
- chat prompt `<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n2+2=<|im_end|>\n<|im_start|>assistant\n<think>`: 26 input IDs из `input_manifest.json`; те же forced IDs; positions `[25,26,27,28,29]`; greedy steps 4.
- vocab size 248320; fresh context каждый capture; prompt cache/speculation off; sampler chain не используется для forced export.

Coordinator aid предлагал forced `[19]`, но он поступил после фиксации, поэтому не применялся. Токены подтверждены tokenizer utility: `4 -> 19`, `5 -> 20`.

## Точные артефакты и хэши

Модель:

- path: `/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf`
- bytes: `18795708096`
- sha256: `803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`

Финальный harness/build:

- `forced_logits.cpp` sha256 `69bdfed77f20b75188531b06d38c8bca57b6de0e2a4ab6eb83c341bc7719ec33`
- exporter `/home/ubuntu/build-forced-logits/forced_logits` sha256 `10391a46959a3b844b7ead422b6a5a1abb9471859a1424d8a47601e5a674be27`
- shared-library hashes записаны в `run3/build_manifest.json`; главная `libllama.so.1.1.0` sha256 `5ed44b32dbbce6d233359fd7b95e9535473e44b652f2e3cf33b702a02678401a`
- input manifest file sha256 `7cb77ebee5ffa66a0b2296e85daec6c4b0a5cbc678c207b67fecc5c6e0caeba2`
- compact row digests: `capture_digests.json` sha256 будет зафиксирован git-объектом в ветке

Важно: полные 15MiB JSON logits не включены в git, чтобы не раздувать репозиторий. `capture_digests.json` содержит generated IDs, SHA256 каждой full-vocab row и top5. Полные captures воспроизводятся командами ниже; streamed и hostcache captures bitwise repeatable в этом окружении.

## Точные команды

Paired naive control:

```bash
python3 runtime/boom_final/tools/run_paired_parity.py \
  --exporter /home/ubuntu/build-forced-logits/forced_logits \
  --model /home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf \
  --manifest results/boom_final/runtime_parity/input_manifest.json \
  --outdir results/boom_final/runtime_parity/run3 \
  --device all --ubatch 8 --lazy on --cache-mib 1024 --timeout 900
```

Runner устанавливал `A1_CLOUD_PREFLIGHT=budget-and-build-verified`; для `eager` также `A1_HOST_EXPERTS=1`; для каждого capture использовался fresh `LLAMA_BOOM_IO_LEDGER`. Exporter вызывался в форме:

```bash
forced_logits MODE MODEL CACHE_MIB all 8 on INPUT_IDS FORCED_IDS LOGIT_POSITIONS 4
```

Hostcache control, с переиспользованием финальных streamed captures из run3:

```bash
python3 runtime/boom_final/tools/run_hostcache_control.py \
  --exporter /home/ubuntu/build-forced-logits/forced_logits \
  --model /home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf \
  --manifest results/boom_final/runtime_parity/input_manifest.json \
  --outdir results/boom_final/runtime_parity/hostcache_final \
  --device all --ubatch 8 --lazy on --cache-mib 1024 \
  --reuse-streamed-dir results/boom_final/runtime_parity/run3
```

## Результаты parity

### Naive eager-vs-streamed

`run3/SUMMARY.json`: verdict `MISMATCH`, exit code paired comparator `2`.

- raw: first greedy mismatch generated index 1; first full-logit tolerance mismatch position 3; first argmax mismatch position 4 (`eager=30`, `streamed=271`); max_abs `5.152339576999999`.
- chat: generated IDs совпали `[760,1156,16561,328]`; first full-logit tolerance mismatch position 25; first argmax mismatch position 26 (`eager=283`, `streamed=13`); max_abs `3.2267054340000003`.

Это **не evidence streaming corruption**: eager control использует host-resident expert tensors через CPU/host numerical path, а streamed execution использует MoE-cache/GPU path. Поэтому backend numerics и streaming bytes смешаны в одном сравнении.

### Correct hostcache-vs-streamed control

`hostcache_final/SUMMARY.json`: verdict **BITEXACT**.

| case | generated hostcache | generated streamed | positions | result |
|---|---|---|---|---|
| raw | `[20,271,17,10]` | `[20,271,17,10]` | 3..7 | 5/5 rows bitexact, max_abs 0.0 |
| chat | `[760,1156,16561,328]` | `[760,1156,16561,328]` | 25..29 | 5/5 rows bitexact, max_abs 0.0 |

`capture_digests.json` подтверждает одинаковые SHA256 float32 row digests для всех 10 paired rows. Пример raw position 3 digest prefix `d99db716`; chat position 25 prefix `f19a7e4b` в обоих режимах.

Интерпретация: в данном bounded Linux/T4/provenance окружении streamed bytes/lazy expert execution не даёт observable divergence относительно того же MoE-cache/GPU execution mechanics. Это сильный positive runtime-correctness control.

### Неправильный ответ `5`

Raw prompt действительно greedy выбирает токен `20` (`"5"`), а не `19` (`"4"`): generated first token `20` в streamed и hostcache, и тот же raw-prefix argmax наблюдается в eager control. Следовательно, “5” является поведением модели/prompt в этой checkpoint/configuration, а не доказательством streamed runtime fault.

## Byte ledger и ресурсы

Initial-load direct-I/O ledger для raw case:

| mode | logical read B | system read request B | syscalls | deferred tensor B | fallback |
|---|---:|---:|---:|---:|---:|
| streamed | 2,063,827,456 | 2,063,828,288 | 771 | 13,841,203,200 | 0 |
| eager/hostcache | 15,905,030,656 | 15,905,072,448 | 1011 | 0 | 0 |

Boundary из ledger: `system_read_request_bytes` — это byte lengths, переданные read APIs после direct-I/O alignment, не доказательство физических секторов устройства. GGUF metadata parsing ещё не полностью attributed.

Wall/RSS final captures:

| capture | wall | max RSS |
|---|---:|---:|
| raw eager | 32.18 s | 14,424,920 KiB |
| raw streamed | 13.02 s | 909,184 KiB |
| chat eager | 36.91 s | 14,424,964 KiB |
| chat streamed | 28.58 s | 908,096 KiB |
| raw hostcache | 31.31 s | 14,424,972 KiB |
| chat hostcache | 32.54 s | 14,424,916 KiB |

Hostcache является control mode, а не целевым low-memory execution mode: он преднамеренно читает expert weights eagerly, чтобы убрать external streaming как переменную.

## Fail-closed fault injection

Patch delta:

- `runtime/boom_final/patches/llama-streamed-read-failclosed-delta.patch` sha256 `4934d0193075a08946c7f50fb1c62b02b195c2f30e3c7fc62bfe842baa8f39f9`
- `runtime/boom_final/patches/llama-direct-io-test-fail-after-reads.patch` sha256 `93f0d091e5dddd93a04c65bb16ab35abae520579e6c087df72c42620ec8fc903`

Delta предполагает уже существующий coordinator patch, который ловит исключение вокруг `process_ubatch`, rollback memory и poison decode. Delta добавляет только:

1. propagation streamed expert read failure через exception вместо `GGML_ABORT`;
2. conservative encode-side poison guard;
3. отдельный test-only injection hook `LLAMA_BOOM_IO_TEST_FAIL_AFTER_READS`, default OFF.

Обратный `patch --dry-run` к текущему дереву прошёл для обоих patch files, значит hunks точно соответствуют валидированному дереву.

Точный тест:

```bash
LLAMA_BOOM_STREAM_EXPERTS=1 \
LLAMA_BOOM_IO_FAIL_CLOSED=1 \
LLAMA_BOOM_IO_TEST_FAIL_AFTER_READS=771 \
/home/ubuntu/build-forced-logits/test_decode_failclosed \
/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf
```

Результат `failclosed/failclosed.stdout.json`:

```json
{"first_decode_rc":-4,"second_decode_rc":-4,"failclosed":true}
```

Log evidence: ровно один injected exception, затем один `refusing to reuse a context`; повторного injected exception во втором decode нет. Test binary sha256 `85580da71d82d6ae1267760c631264871dc538bc721fd2c20076a111622758d3`; test source sha256 `646442740c6c5ae5a7d8629f51b9a29832c4e659b0df86a53696e336bb58345e`.

## Проверки harness

- `python3 -m unittest tests/test_paired_parity.py -v`: **20/20 PASS**.
- Компактный digest extractor `extract_capture_digest.py` py_compile PASS.
- Linux compile forced harness PASS; Windows не запускался из-за resource/lease constraints.

Train/val/test metrics: не применимо; это deterministic runtime correctness experiment, не обучение. Единственные test metrics — comparator fixtures 20/20, bitexact matrix выше и fault-injection exit codes.

## Ограничения

1. Только Linux/Tesla T4/CUDA diagnostic. Нельзя переносить результат на RX570/Vulkan или Windows.
2. Только два коротких fixed prompts и 4 greedy steps. Нет 128K, concurrency, sampling distribution или MTP acceptance proof.
3. Hostcache bitexact доказывает отсутствие observed streaming divergence в этом bounded config, но не доказывает физическую память/SSD gates или universal correctness всех backend paths.
4. Naive eager mismatch является confounded control и не должен использоваться как evidence streamed corruption или model quality.
5. Fault injection искусственный и покрывает lazy direct-read failure после 771 syscalls в одном файле/модели; это не exhaustive backend fault matrix.
6. `LLAMA_BOOM_IO_TEST_FAIL_AFTER_READS` — diagnostic-only hook, не включать по умолчанию и не считать production feature.

## Итоговое решение

**PASS**: streamed expert execution parity подтверждена правильным hostcache control на frozen raw/chat cases; fail-closed behavior воспроизводимо работает для injected lazy-read failure.

**НЕ ПРИНЯТО как evidence runtime fault**: naive eager mismatch и raw answer `5`.

**INCONCLUSIVE вне scope**: Windows/RX570/Vulkan, long context, sampling, concurrency, speed acceptance, physical SSD/RAM attribution.
