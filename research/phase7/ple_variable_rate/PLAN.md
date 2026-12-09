# Phase 7 — PLE Variable-Rate Coding: bounded plan

## Заранее фиксируемые правила

- CPU-only; полный checkpoint не скачивается; validation не используется для обучения selector или выбора threshold.
- Deployable selectors калибруются только по calibration usage и split-independent random rows. Encoding собственных original row values разрешён.
- Oracle показывается только как diagnostic upper bound и не считается deployable. Истинный validation-frequency oracle запрещён протоколом; используемый oracle — encoding/projection oracle без validation usage.
- Rate fractions: 0%, 5%, 7%, 10%, 20%, 30%, 42%, diagnostic 100%.
- Малый binary assignment diagnostic закрывается как несущественный, если improvement weighted objective или unweighted L2 после 5 sweeps <5% от baseline.
- End-to-end KLD/PPL не заявляются: это bounded local functional screen для Agent4.

## Physical protocol

Scalar1 payload = 18 bytes/row. Scalar2 payload = 34 bytes/row. Added cost =16 bytes/row.
Index = 1-bit bitmap + uint32 prefix rank counters every 512 rows, including initial and final counter entries: exactly 21,250,480 bytes. Format header =64 bytes.
