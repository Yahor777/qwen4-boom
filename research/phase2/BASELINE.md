# Phase 2: полноценный inference baseline

## Runtime

Использован локально собранный llama.cpp commit `8b8662c3707ca0b23bfb8ff69096d34e089e8b3d` с CUDA для T4 и OpenBLAS. Сборка не является вкладом в upstream llama.cpp.

Команда perplexity baseline:

```bash
./build-cuda/bin/llama-perplexity \
  -m Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --ple Qwen4-35B-A3B-ngram-BF16.gguf \
  -ngl 99 -cmoe -c 512 -t 4 -tb 4 \
  --seed 20261207 -f data/phase2/heldout.txt --chunks 89
```

`-cmoe` удерживает MoE weights на CPU; остальное по возможности размещается на T4. PLE table используется как lazy/mmap shard.

## Измеренная работоспособность

Полноценный inference работает. Короткий smoke test сгенерировал осмысленный ответ; типичная интерактивная скорость была около 10.6 generation tokens/s. Более аккуратный `llama-bench` дал на этой VM:

| test | T4 hybrid result |
|---|---:|
| pp32 | 41.25 ± 0.47 tokens/s |
| tg32 | 13.09 ± 0.84 tokens/s |

Это не RX570 и не Ryzen результат.

`llama-bench` сообщает logical total model size 52.61 GiB, потому что BF16 PLE shard включён в загруженную модель.

## Потребление ресурсов на bounded perplexity run

Для full heldout run (89 chunks по 512 tokens, 45,568 chunk positions):

| metric | значение |
|---|---:|
| wall time | 231.46 s |
| max process RSS | 23.60 GiB |
| max GPU memory observed | 3.00 GiB |
| результат | PPL 7.4901 ± 0.13321 |

RSS включает страницы mmap/page-cache-attributed memory и не является минимальным runtime requirement. Он доказывает только то, что данный конкретный llama.cpp режим на этой VM не удовлетворяет целевому лимиту RAM 2 GiB. Не использовались скрытые swap/external storage; swap на VM отсутствует.

## Validation baseline на первых 2048 tokens

| PLE shard | PPL |
|---|---:|
| BF16 PLE | 4.4655 ± 0.32029 |
| существующий IQ4_NL PLE | 4.4142 ± 0.31537 |

Различие маленькое и не должно трактоваться как улучшение от IQ4_NL; выборка мала, а оценки шумные. Важен другой факт: заметной катастрофической деградации от 4.5-bit IQ4_NL нет.

## Ограничения baseline

1. Core уже IQ3_XXS GSQ-RCO, а не BF16 reference. Поэтому это baseline практического compressed runtime, не official BF16 quality baseline.
2. WikiText — узкий английский corpus.
3. Не измерялись coding, math, multilingual, long-context behavior.
4. MTP/speculative decoding в данном baseline не включался.
5. 13 t/s на T4 hybrid не является доказательством достижимости или недостижимости скорости на целевом железе, но показывает масштаб сложности.
