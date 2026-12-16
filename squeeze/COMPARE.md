# Готовые Qwen4 для RX 570 8 GB

## Отбор по размеру, 16 декабря 2026

Из шести предложенных вариантов ближайшие к бюджету основного GGUF 4,3 GiB — tmiland и Tenet. Для первого нужно убрать ещё 1,23 GiB, для второго 1,65 GiB. Первый шард включает метаданные и потенциально неиспользуемые тензоры MTP. Фактическая VRAM требует измерения. Включил Nano как контроль внутри бюджета.

| Источник на фиксированной ревизии | Размер в GiB | Методика и данные по карточкам авторов |
|---|---|---|
| [tenet-lab](https://huggingface.co/tenet-lab/Tenet-Qwen4-12B-A3B-UltraCompact-Terse-Unslop-v4-GGUF/tree/78983f76b6fb79d84a30ec7415adf7209dffdfdd) | IQ3_M 5,952 или Q4_K_M 7,771 + 10,729 PLE | 80/256, REAP по активациям и forward KL по top-64 учителя. Есть imatrix, состав корпуса в карточке не раскрыт. |
| [tmiland](https://huggingface.co/tmiland/Qwen4-35B-A3B-REAP-GGUF/tree/21d6509d280aaadda34268eb9919df2151787b1a) | UD-IQ1_S 5,528, UD-IQ2_XXS 6,443, UD-IQ3_XXS 8,306 + 10,729 PLE | REAP 128/256, top-8, 1280 примеров до 2048 токенов, seed 42. Evol-CodeAlpaca, Mixture-of-Thoughts (код, математика, наука), SWE-smith trajectories. Imatrix 400 × 512. Есть BF16 GGUF. |
| [verycoololiver](https://huggingface.co/verycoololiver/Qwen4-35B-A3B-REAP-20B-12GB-GGUF/tree/55bffb69fc582ea78e0200c886dad6bb6664941e) | IQ4_XS 9,883, Q4_K_M 11,098, Q8_0 19,198 целиком | TableFree gr0010 после дообучения, 128/256, weighted_ean_sum. 128 диалогов по коду, математике и общим темам, 65 536 токенов. Imatrix WikiText-2 train, кванты из Q8_0. |
| [chuurbz](https://huggingface.co/chuurbz/Qwen4-35B-A3B-REAP128-IQ3_XXS/tree/b6cb57d4ff9660a29812fd555b3d06bf03a1fb99) | IQ3_XXS 8,581 + 20,266 | 128/256, прокси на частотах токенов вместо измерения выходов экспертов, code/math/reasoning/tools/docs. Байтовая нарезка GGUF. |
| [kataguru](https://huggingface.co/kataguru/Qwen4-29B-A3B-REAP208-No-CJK-Bleed-GGUF/tree/a85a06d085ab0e985e7a19d136f210a188649b32) | IQ3_S 23,999, Q4_K_M 27,191 с PLE | 208/256. Защита обученных экспертов, европейских языков, STEM, кода, BFCL, удаление китайских специализаций, ослабление Han в выходной голове. Микс imatrix не указан. |
| [amazeble](https://huggingface.co/amazeble/Qwen4-35B-A3B-Uncensored-Pruned-128exp/tree/45b16dab73916ff8310fc3dce66ce5ed97e917c5) | основной 12,382, отдельный MTP 1,869 | Uncensored AtomicChat, 128/256, MSAN/Frequency/AIMER 70/15/15, imatrix Unsloth. Низкий приоритет по заданию. |
| [macncrash](https://huggingface.co/macncrash/Qwen4-4B-Nano-40L-10E-TableFree-v0.1/tree/bdfd580220d642d5dff6c3d67c7ec5d97e47831a) | Q4_K_M 2,542, IQ4_XS 2,424 | Усечение до 10 экспертов, top-4, 40 слоёв, без PLE и MTP. 1200 микрошагов CE без учителя. По автору BF16 coding 0/10, английская PPL 301–354. Safetensors уже NVFP4. |
| [dryson](https://huggingface.co/dryson/Qwen4-35B-A3B-Mini/tree/bf34f84ab7af7aeba5e1e5499c5fec6048a1d001) | HF BF16 29,662 | Mini, 16/40 слоёв, 15,9B, текст. Нет готового GGUF или описанной REAP-калибровки. |
| [HadrianLabs](https://huggingface.co/HadrianLabs/Qwen4-35B-A3B-Hadrian-Compact-IQ4-GGUF/tree/b7430fc4e4fa3fb3c3c94bfeefba53234cf4cde2) | IQ4_XS 29,908 целиком | Квант исходной модели с сохранением таблицы. |
| [unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad) | Q8_0 35.607 + 20.266 | Эталон Qwen4-35B-A3B. |

На Windows CPU для каждого id и sha из [манифеста](B/candidates.json) запросить `curl -fsSL "https://huggingface.co/api/models/$id/revision/$sha?blobs=true"` и `curl -fsSL "https://huggingface.co/$id/raw/$sha/README.md"`. Размер = siblings[].size / 2**30. Поиск через `curl -fsSL 'https://huggingface.co/api/models?search=Qwen4&limit=1000&sort=lastModified&direction=-1'` с фильтром REAP, prun, compact, TableFree, Mini, а также по Qwen4-35B-A3B-REAP и Qwen4-12B.

## Воспроизведение

Windows Server 2022, Xeon Platinum 8259CL, 32 vCPU, 128 GiB. Из корня репозитория запустить `python squeeze/B/quick_weights.py`. Путь каждого скачанного GGUF — `C:\squeeze\B\` плюс последнее имя из поля path. Скрипт проверяет количество байт и SHA-256 по манифесту. У Tenet и tmiland второй шард идентичен, используются два имени одного файла NTFS. Для таблицы в llama.cpp используется `-ot per_layer_token_embd=CPU`.

По [архитектуре](A/ARCH.md) один токен обращается к 16 строкам ширины 128. При IQ4_NL это `16 * (128 // 32) * 18 = 1152` байта полезных данных, при Q8_0 `16 * 4 * 34 = 2176`. При 70 ток/с для IQ4_NL получается 80 640 байт/с полезных данных. При холодном mmap возможны отдельные чтения страниц по 4 KiB и переходы через границу страницы. Физический трафик зависит от ОС и кеша.
