# Phase11 — DECISION: working model RC1 / PLE functional compression

## Вердикт

**ENGINEERING FORMAT GO для bounded packed component; QUALITY NO-GO для RC1 candidate; end-to-end quality INCONCLUSIVE/BLOCKED.**

Лучший кандидат в бюджете около2.72GB — `uniform_pvq17`, не adaptive mixed-rate. Его measured validation output error: mean **0.373953**, majority-unseen **0.398287**, worst-domain Russian **0.408345**, max **0.615148**. Это далеко от near-complete Value residual removal, которое PR37 oracle curve показывает необходимым для quality gates. Поэтому кандидат нельзя передавать как quality-approved compressed model.

При этом deterministic format/decoder/artifact реально работают на bounded slice: 43,024 row-head entries, independent decode mismatches **0**, exact test vectors exported. Это действующий компонент формата, но не полная production memory и не доказательство качества модели.

## Что измерено causal analysis

Все 16 heads измерены exact bounded forward replacement, включая bigram/trigram groups, key/value/gate/convolution components и все120 pairwise interactions. Bigram heads важнее trigram в mean-ablation: validation group output effect **0.626105 vs 0.408473**. Но это не frequency-only proxy: использован exact causal operator; всё же importance коррелирует с magnitude/usage и не должно интерпретироваться как независимое доказательство частотной неважности.

Компонентные ablations требуют осторожной интерпретации:

- `value_zero`: output rel **1.0** by construction;
- `key_zero`: **12.201895**;
- `gate_constant_half`: также **12.201895**, потому что zero key после clamp/signed sqrt практически совпадает с constant positive gate около0.5; это не независимое доказательство эквивалентности key и gate;
- `conv_none`: **0.817992**, поэтому convolution contribution существенен и не может отбрасываться.

Pairwise interactions ненулевые, но малые относительно joint ablation: максимальный validation mean interaction около **0.0136** для пар с head0 при joint output около0.265. Полная таблица — `HEAD_CAUSAL.csv`.

## Adaptive mixed-rate результат

Causal ordering информативен, но не делает equal-2.72GB allocation лучше uniform:

| candidate | exact/logical layout | validation mean | majority-unseen | вывод |
|---|---:|---:|---:|---|
| uniform PVQ17 | 2,721,198,080 B | **0.373953** | **0.398287** | лучший в бюджете |
| causal eq17 h2 | 2,720,813,056 B | 0.380310 | — | хуже uniform на1.70% |
| reverse causal eq17 | — | 0.415917 | — | сильно хуже, causal ordering не случаен |
| uniform control C17 | — | 0.399590 | — | хуже PVQ17 |
| causal small13 p8 | 2,080,702,464 B | 0.440712 | 0.461230 | лучший small13, но не quality candidate |
| uniform PVQ13 | 2,080,407,552 B | 0.454993 | — | хуже causal small13 p8 |
| reverse small13 | — | 0.465560 | — | хуже uniform small13 |
| uniform H33 diagnostic | 5,281,255,424 B exact direct | 0.203177 | — | вне бюджета и всё равно ошибка20% |

Интерпретация: upgrade M17→H33 уменьшает calibration value error примерно на0.198 за +16 bytes/row, а downgrade M17→L13 увеличивает error примерно на0.158 всего за −4 bytes/row. Для компенсации такой асимметрии importance ratio должен быть намного больше наблюдаемого bigram/trigram ratio (~1.35). Поэтому uniform PVQ17 побеждает при равных bytes. В small13 режиме upgrade/downgrade symmetric 4 bytes, и causal allocation действительно улучшает uniform13: **0.454993 → 0.440712** mean и unseen до **0.461230**, но абсолютная ошибка остаётся неприемлемо высокой.

## Functional adapter screen

Реализован bounded контекстно-зависимый ridge adapter с deterministic hidden/embedding projections и token-context features. Model selection и ridge lambda выбирались только calibration leave-one-domain-out CV. Лучший calibration-CV variant `uniform_pvq17/e16` имеет **278,660 parameter bytes** и около **172,032 MAC/token** по approx accounting.

Линейный контекстный вариант даёт только малое local улучшение: validation mean **0.373953 → 0.368659** (**1.42%**), majority-unseen **0.398287 → 0.393600** (**1.18%**). Для `causal_small13_p8/e16`: validation **0.440712 → 0.428730**. Все семь доменов улучшаются незначительно, но этого совершенно недостаточно для near-exact target. Более богатый nonlinear current-token interaction variant overfits: uniform validation mean **0.373953 → 0.387406** и unseen **0.398287 → 0.417659** ухудшаются при **1,917,460** parameter bytes.

Adapter не включён в candidate: gain слишком мал, downstream logits/KLD/generation не измерены, а PR27 уже показал, что local rank16 correction может ухудшать downstream KLD. Совместная адаптация с MoE/backbone не выполнена: full backbone/MoE и controlled downstream objective отсутствуют на CPU VM. Это точный blocker, а не скрытое улучшение.

## Byte budget

Использован формальный `RC1_CONTRACT` Agent1 из [PR #41](https://github.com/Yahor777/qwen4-boom/pull/41), pinned SHA256 `8ab3c1b9bc5f29bc48f61fad5be006ae4c32053325d6447bd1037701fff9fec5`. Его configuration `base17_fixedrow_minimal_qmoe_experts_bf16_gguf_dflash2` имеет total **9,944,700,816 bytes** и numerically совпадает с ранее использованным PR38 ledger; replacing its base17 PLE bytes **2,720,069,184** with exact Phase11 direct layout.

- uniform PVQ17 direct PLE: **2,721,198,080 bytes**; complete projection **9,945,829,712 bytes**, margin **54,170,288**;
- causal small13 p8 direct PLE: **2,080,702,464 bytes**; complete projection **9,305,334,096 bytes**, margin **694,665,904**.

Оба fit decimal10GB analytically, но оба **NOT_QUALITY_APPROVED**. Full direct file не существует на этой VM; существует только bounded sparse artifact плюс streaming builder.

## Внешняя Agent4/RC1 граница доказательства

Agent1 contract фиксирует measured parallel PR40 surrogate: compressed-PLE-only mean KLD **0.081654718**, compressed-MoE-only **0.063303020**, joint **0.118875629**, worst-domain joint **0.289450966** против gates **0.03/0.05**. Это **не измерение exact uniform PVQ17 candidate из этого PR** и не может заменить его controlled evaluation. Но это независимое подтверждение, что byte feasibility без quality-passed components недостаточна и что joint interaction может ухудшать, а не спасать compressed components.

## Практический вывод

1. PVQ17 — лучший measured local candidate в бюджете, но quality NO-GO.
2. Adaptive causal allocation полезен только в smaller-rate regime; при 2.72GB он проигрывает uniform.
3. Functional adapter даёт лишь 1–3% local improvement; nonlinear interaction overfits, downstream risk не оправдан, поэтому adapter не одобрен.
4. H33 за5.28GB всё ещё имеет output mean около0.203, поэтому простое увеличение scalar/PVQ rate вряд ли достигнет near-exact quality в пределах бюджета.
5. Streaming encoding exactness подтверждена на1024 real rows (mismatches0). Measured best throughput 5145.3 rows/s; linear projection full-table encode около8.64ч на этом CPU VM, но full raw PLE отсутствует, поэтому production build не выполнен.
6. Следующий полезный шаг — не ещё один local tweak, а controlled Agent4 falsification лучшего candidate/baseline и/или принципиально другая representation с byte-exact downstream objective.
