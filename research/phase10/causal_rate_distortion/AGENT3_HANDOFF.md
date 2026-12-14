# AGENT3 handoff — PLE Value compression target

## Главный numeric target

В controlled surrogate measured oracle curve даёт:

- alpha `0.875`: mean-domain KLD `0.027631` passes mean gate, но worst-domain English `0.051644` fails `<=0.05`;
- alpha `0.9375`: mean-domain KLD `0.021608`, worst-domain `0.031862`, both gates pass;
- alpha `1`: mean-domain KLD `0.018554`, worst-domain `0.034756`, но response не строго monotone по English.

Консервативная цель для нового Value codec: **remove approximately 94% of the Scalar1 Value residual error along the actual error direction**, equivalently оставить не более примерно **6% residual error в oracle-alpha sense**. Это не bits и не fraction of weights. Нельзя напрямую конвертировать alpha в physical bytes.

## Необходимые условия для GPU handoff

Новый candidate должен иметь:

1. exact physical bytes including selector/codebooks/scales/metadata;
2. reproducible encoded and decoded/projected outputs;
3. heldout CPU functional error measured on independently reset documents;
4. exact row/position alignment;
5. runtime intervention semantics, которые можно реализовать без requantization ambiguity;
6. separate calibration/validation/test; нельзя подбирать row precision или codewords по validation/test.

## Direction constraint

Top32 uniform-table calibration directions в PLE embedding-input space объясняют только ~39.7% Scalar1 residual variance. Norm-matched dominant-only intervention mean KLD `0.368122`, remaining96 complement `0.147287`, actual full residual `0.018554`. Защита только dominant low-dimensional subspace недостаточна. Codeword design должен уменьшать high-dimensional residual broadly, а не только несколько PCA-like directions.

## Negative benchmark

PR35 compact mixed6: exact `2894923104` bytes, validation local mean output relL2 `0.370924` vs Scalar1 `0.426284`, то есть только ~13% error reduction. По Phase10 curve это качественно недостаточно; GPU repeat не оправдан.

## Что было бы сильным следующим результатом

Не aggregate local error alone, а byte-exact codec плюс heldout evidence, что residual functional error близок к нулю по норме и direction. Если codec достигает только 20–80% reduction, Phase10 curve предсказывает, что downstream gates скорее всего останутся failed.
