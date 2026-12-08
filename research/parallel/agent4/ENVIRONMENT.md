# Agent 4: среда выполнения

## Проверка старых процессов

После restart VM старые experiment processes отсутствовали. `nvidia-smi` показывал только desktop processes (`Xorg`, `kwin`, `plasmashell`, browser) с суммарно около 239 MiB VRAM; активных llama/python model processes не было. Убивать или дожидаться старый эксперимент не потребовалось.

## GPU/software

- GPU: NVIDIA Tesla T4, 15360 MiB VRAM, compute capability 7.5, 40 SMs.
- Driver: 580.196.07; driver-reported CUDA version 13.0.
- PyTorch: 2.14.1+cu130, CUDA available.
- Python: 3.10.12.
- Runtime: локально собранный CUDA `llama.cpp` в `/home/ubuntu/repos/llama.cpp/build-cuda`.
- RAM VM: 31 GiB; это research VM, не target machine.
- Свободное место при старте: около 14 GB.
- Это не Ryzen 5 5600 / RX570 target environment.

## Git/model state

- Base: `devin/phase2c-sensitivity-codec`, commit `eb63b08ac56356b853f5dbab7607d57ef037f65b`.
- New branch: `devin/parallel-agent4-gpu-evidence`.
- `main` не изменялся.
- Модели уже существовали локально и не скачивались заново:
  - core GGUF `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`, 15,537,914,144 bytes;
  - BF16 PLE shard `Qwen4-35B-A3B-ngram-BF16.gguf`, около 39 GB.
- Дополнительные полные веса не сохранялись.

## Ограничения измерений

- `/proc/pid/io read_bytes` корректно показывает cold page-cache reads для simple `llama-cli`, но warm runs могут показывать почти ноль даже когда происходит memory-mapped access. Поэтому read bytes не является complete storage traffic metric.
- Host RSS включает runtime/mmap/staging и не является target RAM consumption.
- GPU measurements относятся к T4 и CUDA, не к RX570/Vulkan.
