# Выборка A

Сборка на CPU Intel Xeon, 8 vCPU, Python 3.12.16. Команды из squeeze/A после создания папки /data/squeeze/A с правом записи:

```bash
r=/data/squeeze/A
python3.12 -m venv "$r/env"
"$r/env/bin/pip" install --no-cache-dir torch==2.10.0+cpu --index-url https://download.pytorch.org/whl/cpu
"$r/env/bin/pip" install --no-cache-dir transformers==5.27.1 tiktoken==0.14.0 pyarrow==26.0.1 numpy==2.5.5 requests==2.34.2 safetensors==0.8.0
source "$r/env/bin/activate"
python fetch.py --manifest weights-early.json 32 33 11 12 31 13 14 {1..10}
python corpus.py
sha256sum "$r"/*.i32
diff corpus.json "$r/corpus.json"
```

Манифест corpus.json хранит размеры, пути, SHA-256, число использованных документов и URL относительно https://huggingface.co/datasets/ с ревизиями и шардами. Сырые примеры остаются локально в кэше sample-*.json. Использованы train и несупервизируемые корпуса. Seed 20261216, отдельное перемешивание по ключу источника, удаление точных повторов внутри него. Исходный пул ограничен первыми 1024 строками первого Parquet-шарда (4096 для длинных статей), для кода полными строками из первых 8 MiB JSONL по языку. Это выборка из начала шардов с возможным смещением по темам.

| Домен | Состав | quick | full |
|---|---|---:|---:|
| en | FineWeb-Edu sample/10BT | 28 672 | 221 184 |
| ru | Wikipedia 20231101.ru | 28 672 | 221 184 |
| pl | Wikipedia 20231101.pl | 28 672 | 221 184 |
| code | the-stack-smol-xl, Python / TypeScript / SQL / C++ поровну | 28 672 | 221 184 |
| math | GSM8K main, MATH-lighteval algebra / geometry / number_theory поровну, задачи с решениями | 28 672 | 221 184 |
| chat | UltraChat 200k train_sft с официальным Qwen4Tokenizer.apply_chat_template, без generation prompt | 28 672 | 221 184 |
| long | Wikipedia 20231101.en, первые 8192 токена из каждой отдельной статьи длиной ≥16 000 знаков и ≥8192 токенов | 32 768 | 221 184 |
| Всего | | 204 800 | 1 548 288 |

Официальный tiktoken и код форматирования из ревизии ARCH.md. Обычный текст кодируется с allow_special_tokens=False. Короткие документы ограничены 4095 токенами с добавлением EOS 248044, затем поток разделён на независимые блоки по 1024 без паддинга. Внутри блока возможно внимание к предыдущему документу. Для кода и математики чередуются блоки четырёх источников. Для long контекст каждой статьи непрерывен. В quick взяты префиксы каждого домена full. Итоговый расчёт использует эти наблюдения однократно.

## Windows, воспроизведение корпуса и сбор на Q8_0

На Windows Server 2022, Python 3.13, Xeon Platinum 8259CL и Tesla T4 установлены те же версии Transformers и tiktoken. Для обхода конфликта пакета tokenizers в системном Python использован отдельный каталог.

```powershell
python -m pip install --target C:/squeeze/A/deps --no-deps tokenizers==0.23.1 --only-binary=:all:
$env:PYTHONPATH = 'C:/squeeze/A/deps'
python squeeze/A/corpus.py
$env:OPENBLAS_NUM_THREADS = '1'
python squeeze/A/routes.py quick
```

SHA-256 quick и full совпали с corpus.json. На CPU находятся все слои, бэкенд CUDA также резервирует вычислительный буфер. Данные снимаются с оригинала Q8_0. Длинный документ сохраняет состояние на протяжении восьми блоков по 1024 позиции. Колонки stats содержат число маршрутов, сумму весов и сумму норм взвешенных выходов. Для каждой восьмой позиции накоплены скалярные произведения нормированных выходов одновременно выбранных экспертов и счётчики таких пар. Для пар без наблюдений косинус неизвестен.
