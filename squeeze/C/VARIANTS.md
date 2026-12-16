# Варианты на Windows, 16.12.2026

Файлы находятся в `C:/squeeze/C/`. Для запуска каждого первого шарда нужен второй с тем же префиксом и суффиксом `-00002-of-00002.gguf`. Это жёсткие ссылки на одну исходную Q8_0 PLE. SHA-256 и размер REAP64 до обучения есть в [журнале обрезки](../B/results/reap64.json).

| Файл | Байт | SHA-256 |
|---|---:|---|
| kd64-Q8_0-00001-of-00002.gguf | 11857387360 | 33b221e75743a1e5c7a6df249241b51d0dd48c35035539d6751c5a6701e933ef |
| kd64-imatrix.gguf | 106024096 | d321b9b3c4df3e57f9034d5121e259beea0fc875a874f3d724a431987e5d8dc4 |
| kd64-k-00001-of-00002.gguf | 4596318048 | 1d06af23dd46d3d9bc512c28b790933e705d6b6541710edfaa9f69ec3f4a44f5 |
| kd64-iq-00001-of-00002.gguf | 4613619552 | d5ec05467016dab93fe036030fef7208559ef45a2537a63ec63676ed434b34da |
| kd64-iq-00002-of-00002.gguf | 21760487616 | 537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e |
| kd64-k-00002-of-00002.gguf | 21760487616 | 537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e |

Калибровка CUDA T4 b13368 на [смеси EN, RU, PL, Python](../B/results/corpus.json) и переквантование CPU Xeon Platinum 8259CL. Скрипт вызывает ggml_quantize_chunk из b13368, проверяет наличие калибровки для каждого активного тензора экспертов и создаёт второй шард на том же томе. Для входов с нулевым счётчиком используется единичная важность.

```powershell
python squeeze/B/tenet_mix.py corpus
$d = 'C:/squeeze/C'
C:/squeeze/B/cuda/llama-imatrix.exe -m "$d/kd64-Q8_0-00001-of-00002.gguf" -f "$d/tenet-calib.txt" -o "$d/kd64-imatrix.gguf" -ngl 99 -ot per_layer_token_embd=CPU -t 12 -fa on -c 128 -b 128 -ub 128 --chunks 300 --no-ppl --output-frequency 300
python squeeze/C/quant.py k
python squeeze/C/quant.py iq
```

Смесь K использует Q2_K для gate и up, Q3_K для down. В IQ используются IQ3_XXS для down и up, кроме up блока 0, gate остаётся в Q2_K. В обоих случаях для подходящих по размеру Q8_0 матриц shared выбран Q5_K, входного словаря Q3_K, внимания и выходной головы Q4_K. Неиспользуемые эксперты MTP хранятся в Q2_K.

## REAP96-IQ2mix

После восстановления блоков и четырёх шагов KL получен `C:/squeeze/C/kd96-Q8_0-00001-of-00002.gguf`, 16 253 280 096 байт, SHA-256 `7b5555335949e58383ca6023f1f35d5bf2c04fb6fdb251a03c78d5d0479bdbf3`. Второй шард с PLE общий с REAP96. [Обучение и команды](../COMPARE.md#kd96-после-сквозного-kl).

| Файл в C:/squeeze/C | Байт | SHA-256 |
|---|---:|---|
| reap96-imatrix.gguf | 153225376 | 663932ab40b7c885718d2b896388f374ec3a858b90cf7bcdef01481d27a2c16e |
| reap96-Q8_0-00001-of-00002.gguf | 16253280096 | fd61b421924f87ba21f18eb650a0b87cf60d2d9b6ea27f7f26ce6453b70df84b |
| reap96-iq2mix-00001-of-00002.gguf | 4608990144 | 5e27875b5785725b83979e0cd37d26a834b67442fa7beb902d14710e215af596 |
| reap96-iq2mix-00002-of-00002.gguf | 21760487616 | 537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e |

[Команды и выбор экспертов](../COMPARE.md#бюджет-reap96-reap112-и-reap128). [Разрядность каждого банка](reap96-iq2mix.json). Калибровка на T4 и CPU Xeon Platinum 8259CL с b13368, 300 блоков по 128 позиций. Проверены 120 × 96 ненулевых счётчиков и 307 200 маршрутов на банк. GGUFReader подтвердил заголовок, типы, размеры и смещения 881 тензора, 40 слоёв и ноль nextn. В обоих бэкендах выполнена генерация с PLE на CPU.

## Послойный эксперимент KD40

| Файл в C:/squeeze/C | Байт | SHA-256 |
|---|---:|---|
| kd64-k-kd40-00001-of-00002.gguf | 4596318048 | d3a48cfa7c8dfc95fed6a58f6b1938f4bdb4c16500cb812bca82625beb6495fa |
| reap96-iq2mix-kd40-00001-of-00002.gguf | 4608990144 | 0f8c6db5051ab58d82cf65a4e66123edee6c9a3dcfb92c244a1300a700797d20 |

Вторые шарды ссылаются на ту же PLE. [Методика, команды и результаты](../COMPARE.md#послойная-дистилляция-40-moe-блоков).

## Равномерный IQ2_XXS

`C:/squeeze/C/reap96-iq2flat-00001-of-00002.gguf`, 4605844416 байт, SHA-256 `0494c33b14131c91bb7bf00e51cd89cbcb60f6a192f0ac06c566f2ae5bfc8847`. Второй шард — та же PLE. Та же калибровка и исходник, что у IQ2mix. Команда на Xeon Platinum 8259CL с b13368 — `python squeeze/C/quant.py iq2flat`.
