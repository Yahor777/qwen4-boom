# Сессия C · 2026-12-16 17:17 UTC

При старте прочитан статус A (bf38ffe8), B/C/D ещё отсутствовали. CPU VM по `nproc; lscpu; free -h; nvidia-smi; df -h /` — 8 vCPU Intel Xeon AVX2, 31 GiB RAM, swap 0, диск 124 GiB, свободно 108 GiB. NVIDIA недоступна, запрос T4 отклонён. Рабочая папка /data/squeeze/C, резерв диска ≥10 GiB.

Проверил `curl -fsSL https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json` и `curl -fsSL https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B`. Ревизия c93e56b88723044caa5fb44d752795e41f7a0cc8 совпадает с A. В text_config 40 слоёв (30 linear, каждый четвёртый full с indexer), 256 routed top-8, один shared ширины 512, контекст 1048576, RoPE theta 10000000, доля 0.25, mRoPE [11,11,10].

Идут загрузка шардов BF16 с проверкой хешей, сбор корпуса A и сборка CPU llama.cpp 451ada150871b11dc8efd4c0111421797f6323ea. Далее prune.py, контроль логитов, конвертация и imatrix. Жду mass от A. Для B/D пока нет готовых файлов.

Ограничение для B/D — только PLE при 4 битах занимает больше 9 GiB (`python -c 'print(16*10**7*128*4/8/2**30)'` на CPU, нижняя оценка без блоков). Проверю компактную таблицу с новыми модулями хеша по корпусу A, без внешних весов. Это отдельная потеря качества. В штатном qwen4exp глобальное число экспертов, для неравномерного хранения нужен адаптер.

## 16.12.2026 · Windows Server 2022

Xeon Platinum 8259CL, 32 vCPU, 128 GiB RAM, диск C 512 GiB, T4 15 360 MiB, драйвер 596.86. Проверка через `Get-CimInstance Win32_Processor`, `Get-CimInstance Win32_ComputerSystem`, `Get-Volume`, `nvidia-smi`. У Tenet Q4_K_M большой разрыв по RU/PL. Собран imatrix Tenet 300 × 128. Остановил переквантование Tenet на выходной голове. Для своей REAP необходим новый imatrix и повторная проверка B.

## 16.12.2026 · 21:00 CET

Обучен последний блок KD64. Готовы imatrix 300 × 128 и K 4,281 GiB. Идёт переквантование IQ. [Размеры и команды](VARIANTS.md). [Общий отчёт](../COMPARE.md).

## 16.12.2026 · 21:54 CET

Проверен REAP96-IQ2mix 4,29246 GiB. Пробую послойную коррекцию 40 MoE-блоков от KL финальных логитов. [Сравнение](../COMPARE.md).

## 16.12.2026 · 23:19 CET

Готов KD96-Q8_0. Все 40 блоков прошли MSE и сквозной KL. Идёт сбор imatrix на новой смеси A. [Сравнение](../COMPARE.md).

## 17.12.2026 · 01:19 CET

Продолжается сквозной KL на T4. На шаге 700 использовано 700 разных окон. Контрольная точка и состояние AdamW сохранены. [Сравнение](../COMPARE.md).
