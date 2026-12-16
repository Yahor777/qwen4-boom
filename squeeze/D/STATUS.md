# D · Windows Vulkan / Polaris · 16.12.2026 17:18 UTC

Стартовая VM Ubuntu 22.04, Intel Xeon AVX2, 8 vCPU, RAM 31 GiB, swap 0, диск 124 GiB, свободно 108 GiB. Команды `nproc; lscpu; free -h; nvidia-smi; df -h /`. Запрос T4 отклонён. Работаю на CPU и llvmpipe. Каталог /data/squeeze/D локален для VM D.

При старте прочитаны A/STATUS.md и A/ARCH.md, B/C/D ещё отсутствовали. Проверил `curl -fsSL https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/config.json | sha256sum` (14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba). Совпадает с описанием A. Нативно 1048576, YaRN до этой длины не нужен.

Идёт сборка ggml-org/llama.cpp master 451ada150871b11dc8efd4c0111421797f6323ea (qwen4exp). По ggml/src/ggml-vulkan/ggml-vulkan.cpp FP32 BK64 37984 B относится к Lightning Indexer. Для него готовлю BK32, отдельно проверяю MUL_MAT_ID и QSA. Далее фактические аллокации KV, индекса и состояния, оценка графа, пакет MinGW.

Для B и C нужны команда воспроизведения GGUF, SHA и доступное расположение, когда появятся. Веса между VM не разделяются. B может использовать нативный RoPE для needle вплоть до 1M. Нужен один слот (`-np 1`), замеры с `-fa on -ctk q8_0 -ctv q8_0` и парой q4_0.
