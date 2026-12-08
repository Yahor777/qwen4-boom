# Agent 3: synthetic positive/negative controls

## Назначение

Synthetic tests нужны только для проверки методики: алгоритм обязан находить общую структуру там, где она действительно встроена, и **не находить** её в независимых случайных матрицах. Эти результаты не являются evidence о Qwen4.

Seed: `20261208`. Скрипт: `run_agent3_experiments.py`. Raw values: `agent3_measurements.json`, ключ `synthetic`.

## 1. Shared input basis

### Конструкция

- positive: \(W_i=A_iB_{\rm true}+0.01\epsilon\), \(E=12,m=96,n=64,r=8\);
- negative control: независимые Gaussian \(W_i\);
- fit: общий top-\(r\) input subspace;
- measured metric: relative Frobenius error.

### Результат

| case | rank | error | storage ratio formula result | control |
|---|---:|---:|---:|---|
| positive built-in shared basis | 8 | **0.00347** | 0.132 | структура найдена |
| negative independent random | 8 | **0.91140** | тот же rank | ложной общей basis нет |

Вывод: closed-form/shared-basis test математически работает. Следовательно, высокая ошибка на реальных весах — не просто artefact неправильной формулы.

## 2. Matrix-space shared dictionary

### Конструкция

- positive: 12 experts являются линейными комбинациями двух matrix atoms плюс noise 0.005;
- negative: независимые random expert matrices;
- fit: PCA/SVD в пространстве flattened experts, mean-centered.

### Результат

| case | q=2 error | первые значения normalized centered spectrum | control |
|---|---:|---|---|
| positive dictionary | **0.00298** | `[0.892,0.108,~0,~0]` | две dominant atoms найдены |
| negative random | **0.85977** | `[0.098,0.095,0.094,0.092]` | spectrum flat, compact dictionary нет |

Вывод: метод правильно различает peaked и flat expert-space spectra. На реальных весах spectrum тоже близок к flat, а heldout dictionary не generalize.

## 3. Delta clustering + scalar quantization

### Конструкция

- positive: два cluster centers, каждый expert — center плюс noise с amplitude 0.02;
- negative: independent random matrices, fictitious two-cluster centers;
- comparison at identical scalar bit budget: direct quantization против cluster-center + quantized delta.

### Результат

| case | bits | direct error | cluster-delta error | interpretation |
|---|---:|---:|---:|---|
| positive clustered experts | 4 | 0.10794 | **0.00215** | структура найдена |
| positive clustered experts | 2 | 0.71886 | **0.01434** | структура найдена даже при 2 bits |
| negative random | 4 | 0.10703 | 0.09796 | лишь небольшой scale effect, не transformative structure |

Negative control проходит: небольшое случайное улучшение не похоже на порядки величины выигрыша positive case. На реальных weights residual после centering сохраняет 0.85–0.97 исходной нормы, то есть поведение ближе к negative control.

## 4. Product/residual quantization physical-bits control

### Конструкция

- positive: 4096 блоков dimension 4 вокруг 8 prototypes с noise 0.01;
- negative: iid Gaussian blocks;
- KMeans codebook, 8 clusters per stage;
- second stage кодирует residual первой ступени.

### Результат

| case | one-stage error | two-stage error |
|---|---:|---:|
| positive clustered blocks | **0.01083** | **0.00731** |
| negative random blocks | **0.67457** | **0.45354** |

Physical storage formula проверена явно:

\[
S_{\rm idx}=\left\lceil\frac{N_{\rm blocks}\lceil\log_2K\rceil}{8}\right\rceil.
\]

При \(K=8,d=4\) one-stage rate — 0.75 physical bits/weight до codebook/metadata. Это означает 21.3× nominal reduction от BF16 по payload bits, но negative control показывает, что такая rate не означает приемлемое качество для random-like blocks.

Важно: уменьшение entropy distribution of indices **не уменьшает physical bytes**, если indices хранятся fixed-rate. Entropy coding — отдельная система с дополнительными length/offset tables и худшим random access.

## 5. Function-space control

### Конструкция

Построены две матрицы \(W_0,W_1\), у которых различие лежит в null-space low-rank input samples. То есть веса отличаются существенно, но линейная функция на используемом input subspace совпадает.

### Результат

- weight cosine \(W_0,W_1\): **0.33053**;
- relative output difference on low-rank inputs: **\(5.53\times10^{-7}\)**.

Вывод: cosine similarity весов не является критерием взаимозаменяемости функций. Это methodological control, а не evidence о Qwen4.

## Общий verdict synthetic suite

| метод | positive control | negative control | методика принята |
|---|---|---|---|
| shared input basis | найдена, error 0.0035 | error 0.911 | да |
| matrix dictionary | найдена, error 0.0030 | error 0.860 | да |
| delta clustering | сильный выигрыш | нет transformative выигрыша | да |
| product/residual quantization | сильный выигрыш | error 0.675/0.454 | да |
| function-space distinction | показан | N/A | да |

Synthetic suite подтверждает корректность экспериментальной логики. Он не повышает вероятность успеха на реальных весах: реальные measurements нужно оценивать отдельно.
