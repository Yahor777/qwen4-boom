# A · вторая CPU VM · 2026-12-16 17:18 UTC

Веду часть полного прогона `tail` в [сессии 5ac9098d](https://app.devin.ai/sessions/5ac9098d81f8425ab34ff542cc099005). Основная A ведёт quick, middle и объединение. Прочитаны статусы A–D до e14dffb6. Первая статистика для C/B выйдет по quick на основной VM.

Инвентарь на старте по `nproc`, `lscpu`, `free -h`, `nvidia-smi`, `df -h /` — 8 vCPU Intel Xeon AVX2, RAM 31 GiB, swap 0, NVIDIA exit 9, свободно 108 из 124 GiB. T4 отклонена. Все команды ниже выполняются на CPU из squeeze/A в окружении [CALIB.md](../CALIB.md).

Повторил сборку корпуса и сверил обе SHA-256 через `python corpus.py && diff corpus.json /data/squeeze/A/corpus.json`. Для tail беру по 94 блока [122,216) из каждого короткого домена и 12 статей [15,27) из long. Итого 675840 токенов по `python -c 'print(6*94*1024+12*8192)'`. Диапазоны нулевой индексации продолжают middle.

Идёт `python calibrate.py tail --threads 6` с возобновлением по батчам из /data/squeeze/A/tail. Запустил слой 0 после проверки его шардов. Параллельно загружаю оставшиеся шарды PLE, далее выборка строк, сверка и загрузка шардов 15–30. Передам через `python exchange.py tail` счётчики, суммы gate и gate × L2, косинусы на тех же входах для всех экспертов.
