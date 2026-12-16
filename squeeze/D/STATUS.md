# D · Windows Vulkan / Polaris · 16.12.2026 17:18 UTC

Стартовая VM Ubuntu 22.04, Intel Xeon AVX2, 8 vCPU, RAM 31 GiB, swap 0, диск 124 GiB, свободно 108 GiB. Команды `nproc; lscpu; free -h; nvidia-smi; df -h /`. Запрос T4 отклонён. Работаю на CPU и llvmpipe. Каталог /data/squeeze/D локален для VM D.

При старте прочитаны A/STATUS.md и A/ARCH.md, B/C/D ещё отсутствовали. Проверил `curl -fsSL https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/config.json | sha256sum` (14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba). Совпадает с описанием A. Нативно 1048576, YaRN до этой длины не нужен.

Идёт сборка ggml-org/llama.cpp master 451ada150871b11dc8efd4c0111421797f6323ea (qwen4exp). По ggml/src/ggml-vulkan/ggml-vulkan.cpp FP32 BK64 37984 B относится к Lightning Indexer. Для него готовлю BK32, отдельно проверяю MUL_MAT_ID и QSA. Далее фактические аллокации KV, индекса и состояния, оценка графа, пакет MinGW.

Для B и C нужны команда воспроизведения GGUF, SHA и доступное расположение, когда появятся. Веса между VM не разделяются. B может использовать нативный RoPE для needle вплоть до 1M. Нужен один слот (`-np 1`), замеры с `-fa on -ctk q8_0 -ctv q8_0` и парой q4_0.

## 16.12.2026 · Windows Server 2022

Xeon Platinum 8259CL, 32 vCPU, 128 GiB RAM, диск C 512 GiB, T4 15 360 MiB, драйвер 596.86. Проверка через `Get-CimInstance Win32_Processor`, `Get-CimInstance Win32_ComputerSystem`, `Get-Volume`, `nvidia-smi`. На Windows T4 проверена загрузка b13368 Vulkan и CUDA. В b13368 Lightning Indexer FP32 BK64 требует 37 984 байт, ggml_vk_lightning_indexer_shmem_support отклоняет его на 32 KiB. Вопрос сборки BK32 остаётся открытым. Цель 50–70 ток/с требует замера на RX 570.

Сборка BK32 завершена, архив и результаты test-backend-ops на T4 описаны в [PACKAGE.md](PACKAGE.md).

## 16.12.2026 · 21:00 CET

Для теста VRAM и короткой генерации на T4 Vulkan подготовлен KD64-K. Замеры на RX 570 требуют доступа к карте. [Общий отчёт](../COMPARE.md).

## 16.12.2026 · 21:54 CET

Оба GGUF прошли llama-bench на T4 Vulkan и CUDA. Буферы 128K Q4_0 KV у REAP96 составили 5249,37 MiB. Идёт проверка заполненного контекста. [Сравнение](../COMPARE.md).

## 16.12.2026 · 23:19 CET

Проверено заполнение контекста до 131 008 токенов на T4. Передан архив с выбором Q4_0 и Q8_0. RX 570 требует отдельного измерения. [Сравнение](../COMPARE.md).
