# Рантайм D для Windows x64

Вариант с аргументом кэша Q8_0 или Q4_0 — `C:/squeeze/D/rx570-kv-b13368.zip`, 29 764 410 байт, SHA-256 `ec795b602ad60d2db8f992318e0c7946f6c4377f01d0288625244fe3c366dacb`. При упаковке замените имя выходного архива в команде ниже. Проверены контрольные суммы ZIP и вывод устройств сервера на Tesla T4.

Архив `C:/squeeze/D/rx570-b13368.zip`, 29 764 111 байт. SHA-256 `43cd1b46f95e7bc8d09ce78020112ce819d84ff5abb0c1d42088aaefacf6f9f5`. Передан вложением к сессии. Включены сервер, CLI, llama-bench, DLL MinGW, лицензии, [инструкция](README.md) и [запуск](run-rx570.cmd). Сервер из распакованного архива обнаружил Vulkan0 Tesla T4.

Использованы исходники [llama.cpp b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368), Vulkan SDK 1.4.341.1, LLVM-MinGW 20260602 UCRT x86_64 (Clang 22.1.7), Ninja и CMake 4.5. GGML_NATIVE=OFF, SSE4.2, F16C, FMA, BMI2, AVX и AVX2. Локальный патч меняет размер тайла FP32 в шейдере, проверке общей памяти и расчёте числа рабочих групп. Для FP16 оставлен BK64. Общая память FP32 равна (32 × 132 + 8 × 128 + 8 + 16) × 4 = 21 088 байт.

Воспроизведение из корня репозитория в PowerShell после распаковки исходников, компилятора и установки SDK:

```powershell
$d = 'C:/squeeze/D'
$cc = 'C:/squeeze/llvm-mingw-20260602-ucrt-x86_64'
$src = "$d/llama.cpp-b13368"
python squeeze/D/build.py $src $cc "$d/Vulkan" --cmake-bin 'C:/Program Files/Python313/Lib/site-packages/cmake/data/bin'
python squeeze/D/package.py "$d/bk32/bin" $src $cc "$d/rx570-b13368.zip"
$env:PATH = "$cc/bin;$env:PATH"
$env:GGML_VK_DISABLE_F16 = '1'
& "$d/bk32/bin/test-backend-ops.exe" test -b Vulkan0 -o LIGHTNING_INDEXER
& "$d/bk32/bin/test-backend-ops.exe" test -b Vulkan0 -o LIGHTNING_INDEXER,MUL_MAT_ID -p 'q2_K|q3_K|q4_K|q5_K|iq3_xxs|iq2_xs|k_type=f16'
```

## Проверка на T4 Vulkan

В логе fp16=0, shared memory=49152, warp size=32, int dot=1. Полный прогон LIGHTNING_INDEXER дал 292/292, ещё 25 пропущено. Фильтр во второй команде выбрал MUL_MAT_ID. Прошли 14 Q2_K, 35 Q3_K, 143 Q4_K, 5 Q5_K, 15 IQ2_XS, 4 IQ3_XXS. Ещё 13 конфигураций Q4_K пропущены. Проверялась численная корректность относительно CPU. Лимит 32 KiB проверен расчётом, скорость Polaris требует измерения на RX 570.
