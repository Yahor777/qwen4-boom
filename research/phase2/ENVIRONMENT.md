# Phase 2: исследовательская среда

## Аппаратная и программная среда

Исследование выполнялось на временной Devin Cloud VM. Это **не** целевая машина Ryzen 5 5600 / RX 570.

| Компонент | Значение |
|---|---|
| CPU | Intel Xeon Platinum 8259CL, 8 виртуальных CPU, AVX2 и AVX-512 доступны на VM |
| RAM | 31 GiB |
| GPU | NVIDIA Tesla T4, 15,360 MiB, compute capability 7.5 |
| NVIDIA driver | 580.196.07 |
| CUDA runtime torch | 13.0; локальный CUDA toolkit для сборки llama.cpp: 12.8 |
| torch | 2.14.1+cu130 |
| Python | 3.10.12 |
| OS | Ubuntu 22.04, Linux 6.8.0-1060-aws x86_64 |
| Диск | 124 GB; после загрузки моделей и активационных дампов оставалось примерно 22 GB свободно |

GPU был активирован только внутри текущей сессии. Постоянный Blueprint не изменялся. Платные ресурсы не включались.

## Важное ограничение интерпретации

Tesla T4 используется только как исследовательский ускоритель для получения полноценного baseline и реальных активаций. Все результаты производительности T4/Xeon **нельзя** переносить на Ryzen 5 5600 или Radeon RX 570. Целевая RX 570 не поддерживает CUDA; конечный runtime не должен зависеть от NVIDIA.

Для микробenchmark`ов на CPU исходник компилировался с `-mavx2 -mfma -mno-avx512f`, чтобы не измерять кодовые пути AVX-512. Это всё ещё не является измерением Ryzen 5600, но исключает явное использование недоступных на целевом CPU инструкций AVX-512.

## Использованные revision/artifacts

| Артефакт | Источник/revision |
|---|---|
| BF16 checkpoint | `Qwen/Qwen4-35B-A3B`, revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d` |
| FP8 checkpoint metadata | `Qwen/Qwen4-35B-A3B-FP8`, revision `aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c` |
| ISTA GSQ-RCO GGUF | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, revision `44ffdcf79f095f919c39039aec829d7591813fe9` |
| Unsloth GGUF/engram metadata | revision `400b9113d44de8dfb8541a690aebbeaf8f597d3b` |
| llama.cpp | commit `8b8662c3707ca0b23bfb8ff69096d34e089e8b3d` |
| core GGUF | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`, 15,537,914,144 bytes |
| PLE/ngram BF16 GGUF | `Qwen4-35B-A3B-ngram-BF16.gguf`, 40,960,917,696 bytes |
| PLE/ngram IQ4_NL GGUF | `Qwen4-35B-A3B-engram-IQ4_NL.gguf`, tensor bytes 11,520,258,048 |

Локальные пути не являются частью репозитория; большие веса в git не коммитились.

## Датасет и split policy

Использовались bounded prefixes WikiText parquet, записанные `experiments/prepare_phase2_data.py`:

| split | назначение | символы | токены Qwen |
|---|---|---:|---:|
| calibration | fitting, activation statistics | 384,000 | 86,243 |
| validation | выбор методов | 192,000 | 45,471 |
| heldout | только финальная проверка | 192,000 | 45,911 |

Тестовые/heldout данные не использовались для fitting codebook, калибровки активаций или выбора метода. WikiText — узкий английский encyclopedic corpus, поэтому он не является доказательством сохранения всех общих способностей модели.

## Известные ограничения среды

1. FLORES/multilingual parquet не удалось получить без approval; multilingual проверка не выполнена.
2. 8 vCPU Xeon — не 2 физических ядра Ryzen 5600.
3. На VM доступны AVX-512, поэтому все CPU результаты явно маркируются как VM measurements.
4. Для активаций использовался уже квантованный IQ3_XXS core, а не BF16 reference. Это реальные активации выбранного baseline, но не точные активации BF16 checkpoint.
