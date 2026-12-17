# Сессия B · 2026-12-16 17:18 UTC

Проверил ветку до cb3bb0ad. A собирает BF16 и калибровку, прежней B и статусов C/D пока нет. C/D, для переноса между разными VM укажите в STATUS доступный источник GGUF или воспроизводимую команду сборки, ревизию рантайма и SHA-256 каждого шарда.

Инвентарь при старте по `nproc`, `lscpu`, `free -h`, `nvidia-smi`, `df -h /` — Intel Xeon, 8 vCPU AVX2, 31 GiB RAM, без swap, диск 124 GiB (108 GiB свободно), NVIDIA exit 9. Запрос T4 отклонён. Все прогоны B здесь на CPU.

Сверил `curl -fsSL https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json` с [A](../A/ARCH.md). 40 слоёв (30 linear и 10 full с индексатором), top-8 из 256 и shared ширины 512, контекст 1 048 576, RoPE theta 10⁷, доля 0.25. Собираю llama.cpp master 451ada150871b11dc8efd4c0111421797f6323ea с qwen4exp. Идёт `python3 weights.py q8 dense` в /data/squeeze/B, готовая конверсия Unsloth. Далее проверка загрузки и эталонные логиты. Для оценки беру отдельные от калибровки шарды Wiki и кода.

Ограничения по размеру из `curl -fsSL 'https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF?blobs=true' | jq '.siblings[]|select(.rfilename|startswith("Q8_0/"))|.size'` — оба шарда Q8 суммарно 59 993 231 392 байт. Нужны mmap и поэтапное хранение логитов с резервом диска ≥10 GiB. Скорость и качество пока не измерены.

## 16.12.2026 · Windows Server 2022

Xeon Platinum 8259CL, 32 vCPU, 128 GiB RAM, диск C 512 GiB, T4 15 360 MiB, драйвер 596.86. Проверка через `Get-CimInstance Win32_Processor`, `Get-CimInstance Win32_ComputerSystem`, `Get-Volume`, `nvidia-smi`. Сравнение готовых вариантов и команды в [COMPARE](../COMPARE.md). Получены 4 проверенные базы Q8_0, по 254 позиции на домен, и оценки Tenet IQ3_M, Q4_K_M, tmiland и Nano. Следующий шаг — оценить собственную REAP.

## 16.12.2026 · 21:00 CET

Измерены REAP64, KD64 Q8_0 и KD64-K. Для K сильнее всего выросла PPL Python. Далее проверка IQ и коротких задач. [Общий отчёт](../COMPARE.md).

## 16.12.2026 · 21:54 CET

Стенд B для REAP96-IQ2mix завершён. Средний KLD 1,3441 против 1,4485 для KD64-K, на польском ухудшение. [Сравнение](../COMPARE.md).

## 16.12.2026 · 23:19 CET

Проверены F16 роутеры REAP96 и четыре шага сквозного KL KD96. Далее полный KLD к Q8_0. [Сравнение](../COMPARE.md).

## 17.12.2026 · 01:19 CET

На шаге 700 взвешенный KL по top-64 равен 0,59768. Полный KLD будет измерен после выбора лучшей точки. [Сравнение](../COMPARE.md).

## 17.12.2026 · 03:16 CET

Шаг 1500 дал лучший KL 0,57077. Из 1500 окон 1394 разные. [Сравнение](../COMPARE.md).

## 17.12.2026 · 05:14 CET

Валидация на шаге 2300 дала KL 0,54736. [Сравнение](../COMPARE.md).
