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

## Стенд B · короткий прогон 16.12.2026

**Перехожу к собственной REAP с акцентом на RU/PL/код.** Даже у Tenet Q4_K_M на RU совпадает лишь 21,3% первых предсказаний с Q8_0. Результаты относятся к коротким фрагментам. Нельзя приписать весь разрыв числу экспертов, поскольку у кандидатов различаются кванты, PLE и настройка модели.

| Модель | PPL EN | RU | PL | Python | MMLU | GSM8K | HumanEval |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B Q8_0 | 5.31 | 4.53 | 5.88 | 4.36 | — | — | — |
| Tenet IQ3_M | 11.87 | 1246.25 | 582.03 | 4.74 | 3/8 | 3/4 | 1/3 |
| Tenet Q4_K_M | 11.89 | 1034.15 | 503.83 | 4.93 | 3/8 | 2/4 | 3/3 |
| tmiland UD-IQ1_S | 62.32 | 11721.82 | 1131.67 | 6.31 | 0/8 | 0/4 | 1/3 |
| Nano Q4_K_M | 223.63 | 26569.82 | 3842.77 | 34.84 | 0/8 | 0/4 | 0/3 |

В каждой ячейке ниже средний KL(Q8_0 ‖ кандидат) в натах, p99 и доля совпадений top-1.

| Модель | EN | RU | PL | Python |
|---|---:|---:|---:|---:|
| Tenet IQ3_M | 1.042 / 8.321 / 66.1% | 6.023 / 15.826 / 18.9% | 5.174 / 13.342 / 20.1% | 0.372 / 3.068 / 80.3% |
| Tenet Q4_K_M | 1.083 / 8.441 / 68.1% | 5.781 / 14.933 / 21.3% | 4.972 / 12.708 / 22.4% | 0.375 / 4.790 / 79.1% |
| tmiland UD-IQ1_S | 2.887 / 13.242 / 42.9% | 8.263 / 16.103 / 13.4% | 5.857 / 15.054 / 19.7% | 0.762 / 4.911 / 70.9% |
| Nano Q4_K_M | 3.862 / 12.816 / 35.8% | 9.043 / 15.396 / 15.0% | 6.978 / 14.472 / 16.5% | 2.337 / 12.082 / 50.4% |

Windows Server 2022, T4 15 360 MiB, драйвер 596.86, [llama.cpp b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368) CUDA 12.4. В [JSON](B/results/screen.json) сохранены команды, SHA-256 корпусов и логитов, ответы и ошибки. Размер каждой базы 126 150 660 байт. По 2 блока × 256 токенов, оцениваются последние 127 позиций каждого. WikiText-2 test, первые статьи Wikipedia RU и PL от 2023-11-01, MBPP sanitized test. KLD использует токены эталона. Для Windows скрипт передаёт вывод логитов через именованный канал в указанный временный файл блоками по 256 KiB и проверяет заголовок и длину перед заменой.

```powershell
python squeeze/B/quick_weights.py
python squeeze/B/quick_eval.py unsloth reference
foreach ($name in 'tenet-lab','tenet-q4','tmiland','macncrash') {
    python squeeze/B/quick_eval.py $name kl
    python squeeze/B/quick_eval.py $name tasks
}
python squeeze/B/tenet_mix.py corpus matrix
```

## Контроль разрядности банков REAP96

Для IQ2flat все 120 банков используют IQ2_XXS. От IQ2mix отличаются девять назначений типов, те же 96 экспертов и imatrix. Размер 4,28953 GiB. На коротком стенде T4 CUDA средний KLD 1,3386 против 1,3441 у смеси. Выигрыш 0,0055 мал на фоне разброса. PPL на PL снизилась с 24,04 до 21,98, на RU выросла с 7,91 до 8,21. Результаты MMLU 1/8, GSM8K 0/4 и HumanEval 1/3. Прошла задача HumanEval/2. [Метрики](B/results/reap96-iq2flat-kl.json), [ответы](B/results/reap96-iq2flat-tasks.json).

```powershell
python squeeze/C/quant.py iq2flat
$m = 'C:/squeeze/C/reap96-iq2flat-00001-of-00002.gguf'
python squeeze/B/quick_eval.py reap96-iq2flat kl --model $m
python squeeze/B/quick_eval.py reap96-iq2flat tasks --model $m
```

## Послойная дистилляция 40 MoE-блоков

На T4 с PyTorch 2.8.0+cu126 провёл один обратный проход от финальных логитов llama.cpp b13368. Учитель Q8_0, перенормированный top-64, у ученика softmax по всему словарю. 3840 обучающих и 1280 отложенных позиций A, поровну EN, RU, PL, код и математика. В каждом из 40 блоков обновлены роутер, норма hc_ffn и LoRA ранга 8 в выходной проекции shared-эксперта. Веса слиты и округлены в исходный тип. Шаг 0,00015 по RMS градиента, для нормы вчетверо больше. Пик аллокатора PyTorch 2 104 463 872 байта, отдельно память процесса llama.cpp.

Градиент приближённый. Из штатного прямого прохода взяты входы FFN и ID top-8, сохранены исходные вклады внимания, DeltaNet и PLE. При обратном проходе эти ветви передают градиент только по остаточному пути. Внутри MoE дифференцируется softmax выбранных экспертов. У REAP96 минимальный по 40 слоям средний косинус реконструкции выхода FFN на первом блоке EN составил 0,999795. Для KD64-K эта проверка добавлена после прогона. Повторное квантование также влияет на результат.

| База | KL top-64 на A до → после | Полный средний KLD B до → после | MMLU до → после |
|---|---:|---:|---:|
| KD64-K | 0,9489 → 0,9772 | 1,4485 → 1,4386 | 1/8 → 0/8 |
| REAP96-IQ2mix | 0,9250 → 0,9476 | 1,3441 → 1,3473 | 2/8 → 0/8 |

| После шага | EN PPL / KLD | RU | PL | Python |
|---|---:|---:|---:|---:|
| KD64-K | 26,54 / 1,996 | 8,21 / 0,899 | 16,89 / 1,407 | 13,74 / 1,452 |
| REAP96-IQ2mix | 18,10 / 1,570 | 8,67 / 0,940 | 22,95 / 1,763 | 8,84 / 1,117 |

В обоих случаях после шага GSM8K 0/4, HumanEval 0/3. По отложенному KL обе исходные модели предпочтительнее. Результат относится к одному шагу с приближённым градиентом. [KD64-K обучение](B/results/kd64-k-kd40.json), [KLD](B/results/kd64-k-kd40-kl.json), [ответы](B/results/kd64-k-kd40-tasks.json). [REAP96 обучение](B/results/reap96-iq2mix-kd40.json), [KLD](B/results/reap96-iq2mix-kd40-kl.json), [ответы](B/results/reap96-iq2mix-kd40-tasks.json).

```powershell
python squeeze/C/layer_kd.py --source kd64-k --imatrix kd64-imatrix.gguf
python squeeze/C/layer_kd.py --source kd64-k --imatrix kd64-imatrix.gguf --validate
python squeeze/C/layer_kd.py
python squeeze/C/layer_kd.py --validate
foreach ($n in 'kd64-k-kd40','reap96-iq2mix-kd40') {
    python squeeze/B/quick_eval.py $n kl --model "C:/squeeze/C/$n-00001-of-00002.gguf"
    python squeeze/B/quick_eval.py $n tasks --model "C:/squeeze/C/$n-00001-of-00002.gguf"
}
```

## Память и скорость KD64-K на T4

В Vulkan без FP16 сумма буферов при 128K составила 5943,17 MiB с Q8_0 KV и 5143,17 MiB с Q4_0 KV. PLE 20 752,42 MiB отображена на CPU с lazy read. На T4 llama-bench tg128 показал 43,03 ток/с Vulkan и 54,37 ток/с CUDA. При переносе KV в RAM даже короткий запрос при ёмкости 400K Q8_0 дал 0,86 ток/с. [Измерения и расчёт для RX 570](D/MEMORY.md).

## Бюджет REAP96, REAP112 и REAP128

Расчёт по размерам блоков ggml, заголовку GGUF и выравниванию 32 байта на CPU Windows через `python squeeze/C/budget.py`. Для 96 экспертов получается 12 079 595 520 routed-параметров. IQ2_XXS хранит 66 байт на 256 значений, то есть 2,0625 бита на вес или 3 114 270 720 байт (2,9004 GiB) на все активные блоки экспертов. Таблица даёт размер всего основного GGUF в GiB без MTP. Здесь совместимые Q8_0 матрицы вне экспертов переведены в Q4_K, исходные FP32 роутеры и нормы, BF16 индексатор сохранены. [Байты с MTP и без него](C/budget.json).

| Экспертов | IQ2_XXS | IQ2_XS | IQ2_S |
|---:|---:|---:|---:|
| 96 | 4,4323 | 4,7839 | 5,1354 |
| 112 | 4,9206 | 5,3307 | 5,7409 |
| 128 | 5,4089 | 5,8776 | 6,3464 |

Для REAP96-IQ2mix расчётный размер 4 608 990 144 байт (4,29246 GiB). Входной словарь Q3_K, матрицы hc_attn и hc_ffn IQ3_XXS, роутеры Q6_K. Внимание, DeltaNet, shared и выходная голова Q4_K для исходных Q8_0 матриц. Из GGUF убраны 30 тензоров блока 40, длина массивов метаданных приведена к 40, MTP отключён.

Отбор по оригиналу Q8_0 на первых 20 480 позициях расширенного пилота A, по 2048 для EN, RU, PL, кода, математики и чата, 8192 для длинной статьи. В каждом слое сумма норм взвешенных выходов нормирована внутри домена, затем усреднена с весом 2 для RU, PL, кода и чата, 1 для остальных. [Исходные ID, вклады, размер и SHA-256](C/reap96.json). Корпус Wikipedia может пересекаться с коротким тестом RU и PL.

У ggml один тип на трёхмерный тензор. Поэтому применил ранжирование по доле сохранённой значимости слоя. Для пяти наибольших долей повысил точность down, для четырёх наименьших снизил точность gate. Из 120 банков 111 имеют тип IQ2_XXS, 3 — IQ2_XS, 1 — IQ2_S, 1 — IQ3_XXS, 4 — IQ1_S. Выбор битов для отдельных экспертов внутри одного банка требует изменения представления или графа.

```powershell
# Снимок routes-quick.npz после строки «12 chat 20480», до следующего сохранения
Copy-Item C:/squeeze/A/routes-quick.npz C:/squeeze/A/routes-pilot96.npz
python squeeze/C/prune_gguf.py --keep 96 --routes C:/squeeze/A/routes-pilot96.npz
python squeeze/C/budget.py
$d = 'C:/squeeze/C'
C:/squeeze/B/cuda/llama-imatrix.exe -m "$d/reap96-Q8_0-00001-of-00002.gguf" -f "$d/tenet-calib.txt" -o "$d/reap96-imatrix.gguf" -ngl 30 --no-op-offload -ot per_layer_token_embd=CPU -t 12 -fa on -c 128 -b 128 -ub 128 --chunks 300 --no-ppl --output-frequency 50
python squeeze/C/quant.py iq2mix
```

При частичном переносе на T4 без `--no-op-offload` imatrix b13368 завершился ошибкой `inconsistent size for CUDA0 (196608 vs 49152)`. С этим флагом получены все 300 блоков. Значения 50 и 100 были промежуточными сохранениями. Каждый из 96 экспертов присутствует во всех 120 банках.

## REAP96-IQ2mix против KD64-K · Windows Tesla T4, b13368

Средний KLD по четырём равным фрагментам снизился на 7,2% (1,4485 → 1,3441). Основной выигрыш на английском и Python. Для польского предпочтителен KD64-K. На русском значения близки, по KLD немного лучше KD64-K. У REAP96 p99 выше на EN, RU и PL. Поменялись и отбор экспертов, и квантование, и наличие дистилляции. Самостоятельный эффект IQ2 из этой пары выделить нельзя.

| Домен | PPL Q8_0 | PPL K → 96 | KLD K → 96 | p99 K → 96 | Совпадение top-1 K → 96, % |
|---|---:|---:|---:|---:|---:|
| EN | 5,31 | 26,65 → 17,40 | 1,995 → 1,571 | 9,886 → 10,115 | 50,39 → 59,06 |
| RU | 4,53 | 7,96 → 7,91 | 0,892 → 0,907 | 5,420 → 6,186 | 67,32 → 66,54 |
| PL | 5,88 | 17,79 → 24,04 | 1,467 → 1,792 | 8,816 → 8,841 | 54,72 → 51,18 |
| Python | 4,36 | 13,61 → 8,74 | 1,440 → 1,106 | 7,189 → 5,505 | 56,69 → 66,93 |

На 254 позициях каждого домена проверены одинаковые SHA-256 входов и базы Q8_0. Короткие задачи с одинаковыми хешами промптов, temperature 0, seed 42. MMLU 1/8 → 2/8, GSM8K 0/4 → 0/4, HumanEval 0/3 → 0/3. Для HumanEval после просмотра продолжений выполнил prompt + output + test + check(entry_point) через Python 3.13 -I -S с таймаутом 5 с. У REAP96 два SyntaxError, один AssertionError. Выборки слишком малы для вывода о точности на полных наборах. [K](B/results/kd64-k-kl.json), [96](B/results/reap96-iq2mix-kl.json), [ответы](B/results/reap96-iq2mix-tasks.json).

| На T4 | KD64-K | REAP96-IQ2mix |
|---|---:|---:|
| Основной GGUF, GiB | 4,28065 | 4,29246 |
| Vulkan FP32 tg128, ток/с | 43,03 | 41,61 |
| CUDA tg128, ток/с | 54,37 | 45,66 |
| Буферы Vulkan 128K Q8_0 KV, MiB | 5943,17 | 6049,37 |
| Буферы Vulkan 128K Q4_0 KV, MiB | 5143,17 | 5249,37 |

[Измерения памяти](D/MEMORY.md) получены на коротком запросе при заданной ёмкости, без учёта накладных расходов драйвера. PLE на CPU через mmap. [Фактические размеры и SHA-256](C/VARIANTS.md). Замер RX 570 отсутствует.

```powershell
$m = 'C:/squeeze/C/reap96-iq2mix-00001-of-00002.gguf'
python squeeze/B/quick_eval.py reap96-iq2mix kl --model $m
python squeeze/B/quick_eval.py reap96-iq2mix tasks --model $m
```

## Контроль REAP96 до переквантования

Для тех же 96 экспертов на Xeon Platinum 8259CL и T4 CUDA b13368 с восемью слоями на GPU получен средний KLD 0,9914. После IQ2mix он вырос до 1,3441. Самая большая прибавка на PL (+0,5032) и RU (+0,4638). До переквантования REAP96 на PL опережал KD64-K и по PPL, и по KLD. В сравнении с IQ2mix меняется точность нескольких групп тензоров сразу. [Логи и команды](B/results/reap96-q8-kl.json).

| Домен | PPL REAP96 Q8_0 | KLD | p99 | Совпадение top-1 |
|---|---:|---:|---:|---:|
| EN | 14,07 | 1,346 | 11,641 | 63,78% |
| RU | 6,30 | 0,444 | 5,856 | 81,89% |
| PL | 16,18 | 1,289 | 9,033 | 61,02% |
| Python | 7,66 | 0,888 | 5,248 | 72,44% |

```powershell
python squeeze/B/quick_eval.py reap96-q8 kl --model C:/squeeze/C/reap96-Q8_0-00001-of-00002.gguf --gpu-layers 8
```

## KD64-IQ и задачи, Windows T4 CUDA b13368

Основной GGUF 4,296768 GiB. Команды как у K с заменой `kd64-k` на `kd64-iq`. [Замеры](B/results/kd64-iq-kl.json) и [SHA-256](C/VARIANTS.md).

| Домен | PPL | KLD | p99 KLD | Совпадение top-1 |
|---|---:|---:|---:|---:|
| EN | 25,91 | 1,979 | 9,511 | 51,18% |
| RU | 8,12 | 0,867 | 7,122 | 68,90% |
| PL | 20,50 | 1,573 | 8,676 | 55,51% |
| Python | 11,95 | 1,349 | 6,790 | 56,30% |

У IQ ниже KLD по EN, RU и коду, у K по PL. В коротких задачах оба варианта часто зацикливаются и теряют формат ответа. HumanEval/0–2 проверены после просмотра генераций запуском `prompt + output + test + check(entry_point)` через Python 3.13 `-I -S`, лимит 20 секунд на задачу. [Ответы MMLU, GSM8K и типы ошибок HumanEval](B/results/kd64-tasks.json).

| Модель | MMLU | GSM8K | HumanEval |
|---|---:|---:|---:|
| KD64 Q8_0 | 1/8 | 0/4 | 0/3 |
| KD64-K | 1/8 | 0/4 | 0/3 |
| KD64-IQ | 0/8 | 0/4 | 0/3 |

Падение качества видно уже до переквантования. Для следующей итерации меняю выборку отбора экспертов, добавляю диалоги и длинные статьи.

Температура 0, seed 42. MMLU по 2 первых вопроса из 4 предметов, первая буква ответа за 8 токенов. GSM8K требует точного числа за 32 токена. У tmiland и Nano ответы часто не укладывались в формат. HumanEval 0–2, одно продолжение до 180 токенов на задачу. После просмотра каждого продолжения проверял в Python 3.13 командой `python -I -S -c "<prompt + output + newline + test + newline + check(entry_point)>"`, без исправлений. В скрипте генерация и сохранение, проверка запускалась отдельно.

Для Tenet нашёл только GGUF через `curl -fsSL 'https://huggingface.co/api/models?author=tenet-lab&search=Qwen4&limit=100'`. На Q4_K_M собрал [imatrix](B/results/matrix.json) из 300 × 128 токенов EN/RU/PL/Python, 632 записи. [Состав и SHA](B/results/corpus.json). Для EN и Python использованы train, для Wikipedia смещение 100. Короткие источники повторяются. Этот imatrix привязан к экспертам Tenet.

## Пилот REAP64 из оригинала Q8_0, Windows T4 CUDA b13368

На подвыборке A из пяти доменов сняты 20 блоков × 256 позиций, для каждой сохранены 64 максимальных логита и их индексы. На тех же токенах проверено совпадение ID при захвате активаций ученика. Первые 3 блока каждого домена (3840 позиций) определяют выбор экспертов. Четвёртый блок каждого домена оставлен для подбора эпохи. Для EN/RU/PL это соседние отрывки, возможна общая статья. Это пилот на части A.

В каждом из 40 слоёв суммировал L2-нормы уже взвешенных выходов 8 активных экспертов, нормировал на сумму по экспертам внутри домена и слоя. Веса RU/PL/код по 2, EN и математика по 1. Сохранил 64 эксперта и соответствующие строки роутера в исходном порядке, top-8 и shared. Для отключённого MTP оставил первые 64. PLE Q8_0 читает CPU из второго шарда оригинала. [Индексы, SHA и замеры](B/results/reap64.json).

| Домен | PPL | KLD | p99 KLD | Совпадение top-1 |
|---|---:|---:|---:|---:|
| EN | 26,68 | 2,040 | 11,865 | 50,79% |
| RU | 8,63 | 0,836 | 8,520 | 71,26% |
| PL | 16,75 | 1,306 | 9,181 | 61,81% |
| Python | 10,56 | 1,253 | 6,177 | 64,17% |

На тех же фрагментах RU и PL существенно лучше Tenet, EN и Python хуже. MMLU 1/8, GSM8K 0/4, HumanEval 0/3 (NameError, два AssertionError). Основной шард 11 857 387 360 байт до повторного квантования.

```powershell
$src = 'C:/squeeze/B/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf'
$student = 'C:/squeeze/C/reap64-Q8_0-00001-of-00002.gguf'
python squeeze/A/capture.py teacher $src --blocks 4
python squeeze/C/prune_gguf.py --keep 64 --blocks 3
python squeeze/A/capture.py student $student --blocks 4
python squeeze/B/quick_eval.py reap64 kl --model $student
python squeeze/B/quick_eval.py reap64 tasks --model $student
```

## KD64, дистилляция последнего блока на T4

В PyTorch 2.8.0+cu126 воспроизведён блок 39 от входа в проекцию выхода внимания до головы. Вход внимания и остаточные потоки зафиксированы из llama.cpp. До обучения средний косинус с result_norm на первом блоке EN равен 0,999961. Обновлялись роутер, нормы hc_ffn и output_hc, LoRA ранга 8 для attn_output и ffn_down_exps этого блока. Остальные слои заморожены. Пиковая память аллокатора PyTorch 3 051 356 160 байт.

Forward KL при T=1 использует перенормированный top-64 учителя и softmax ученика по 248 320 токенам. На 1280 отложенных позициях среднее по доменам до обучения и после каждой из четырёх эпох составило 0,8391 → 0,8254 → 0,8678 → 0,8519 → 0,8877. Выбрана эпоха 1. После слияния LoRA матрицы заново округлены до Q8_0. [Лог оптимизации](B/results/distill.json).

| Домен | PPL после слияния | Полный KLD | p99 KLD | Совпадение top-1 |
|---|---:|---:|---:|---:|
| EN | 25,52 | 1,983 | 11,139 | 52,36% |
| RU | 8,26 | 0,819 | 8,442 | 71,65% |
| PL | 16,41 | 1,307 | 8,705 | 59,45% |
| Python | 10,35 | 1,246 | 6,179 | 65,35% |

Прирост на коротком стенде мал, на PL KLD чуть вырос и совпадение top-1 упало на 2,36 п.п. [Данные стенда](B/results/kd64-kl.json). Воспроизведение после захвата активаций REAP64:

```powershell
python squeeze/C/distill.py --epochs 4 --rank 8
$kd = 'C:/squeeze/C/kd64-Q8_0-00001-of-00002.gguf'
python squeeze/B/quick_eval.py kd64 kl --model $kd
```

## Vulkan BK32, Windows x64

[Пакет D и сборка](D/PACKAGE.md). В тестах b13368 на Tesla T4 с выключенным FP16 прошли 292 случая Lightning Indexer и 216 MUL_MAT_ID, включая Q2_K, Q3_K и IQ3_XXS. Пропущены 25 и 13 неподдерживаемых случаев соответственно. Вариант BK32 требует 21 088 байт общей памяти на рабочую группу в FP32. Физический лимит T4 — 49 152 байта. На RX 570 остаётся проверить совместимость, скорость и пиковую VRAM.

## Активации MoE блока 20 (индексация с нуля)

[acts_l20.npz](A/acts_l20.npz), 17 062 314 байт, SHA-256 `b6d74a90225f91cedfee38991007e26cc30415f6a03a0396a71446c2f4e6f6e0`. Воспроизведение командой `python squeeze/A/acts_l20.py` после захвата учителя. Оригинал Qwen4-35B-A3B Q8_0, CPU Windows, llama.cpp b13368. По 1024 токена EN, RU, PL и кода из пилота A, со сбросом состояния каждые 256 позиций.

- `x` — FP16 [4096,2048], выход второго hc_mixed-20 после RMSNorm и смешивания потоков, непосредственно перед роутером и экспертами.
- `expert_ids` — int32 [4096,8] с исходными индексами 0–255, `expert_weights` — FP32 [4096,8] с нормированными весами активных экспертов в том же порядке.
- `token_ids`, `domain_id`, `domains`, `block_size`, `layer`, `model` задают разметку. Чтение через `numpy.load(..., allow_pickle=False)`.

До округления входа в FP16 максимальное абсолютное отклонение произведения на транспонированную матрицу роутера от его логитов — 5.722e-6. На всех позициях сверены выбранные логиты с top-8, веса с softmax и суммы весов с единицей.

## KD64-K после калибровки 300 × 128, Windows T4 CUDA b13368

Основной GGUF 4,280655 GiB. [Состав, команды и SHA-256](C/VARIANTS.md). На коротком стенде до квантования KD64 Q8_0 получил 1/8 MMLU, 0/4 GSM8K и 0/3 HumanEval (NameError, два SyntaxError). После квантования вырос KLD во всех доменах, в том числе на RU при улучшении PPL. [Полные команды и числа](B/results/kd64-k-kl.json).

| Домен | PPL | KLD | p99 KLD | Совпадение top-1 |
|---|---:|---:|---:|---:|
| EN | 26,65 | 1,995 | 9,886 | 50,39% |
| RU | 7,96 | 0,892 | 5,420 | 67,32% |
| PL | 17,79 | 1,467 | 8,816 | 54,72% |
| Python | 13,61 | 1,440 | 7,189 | 56,69% |

```powershell
$k = 'C:/squeeze/C/kd64-k-00001-of-00002.gguf'
python squeeze/B/quick_eval.py kd64-k kl --model $k
python squeeze/B/quick_eval.py kd64-k tasks --model $k
```
