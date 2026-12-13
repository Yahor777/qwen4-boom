# Next executable step — final overnight state

Немедленный executable next step для владельца:

1. На Windows/RX570 пересобрать runtime через `.\build.ps1`, затем запустить fallback через `.\start.ps1`. Скрипт теперь использует `-ctk q8_0 -ctv f16` по умолчанию. Это лучший проверенный fallback diagnostic, **не RELEASE_GO**.
2. Если нужна только практическая локальная модель, использовать release `boom-final-20261212-c` и не ждать strict-gate PASS: measured quality/speed/SSD/context gaps подтверждены.
3. Если продолжать research после overnight, не повторять закрытые lanes: representation-only expert compression, static frequency-pruned experts/PLE, zero-training depth truncation, posthoc lowrank/affine stitching, packed-QSA-as-memory-solution, simple dense replacement MoE.
4. Единственный новый research lead с measured positive signal: dynamic temporal expert locality + radically retrained top1/small-expert architecture. Следующий honest experiment — end-to-end teacher-logit distillation small multi-layer student с student-state inputs, а не teacher-forced single-layer operator fit; до этого нужен compressed long-context state design, иначе memory wall остаётся даже при идеальных experts.
5. Любой следующий кандидат обязан начинаться с joint ledger на одной конфигурации: accepted tokens only, physical SSD counters, attributable RAM/VRAM incl file-backed/cache/driver, prefill/decode separately, 1x128K and 10x128K state, vision bytes.

Не тратьте время на масштабирование static width256/top8 subset-MoE: layer30 oracle/downstream screen закрывает эту family как quality-preserving route.
