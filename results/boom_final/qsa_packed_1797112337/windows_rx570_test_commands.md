# Windows/RX570 validation commands (owner-runtime lane, PR67)

Short reproducible commands for target hardware. NOT run by Devin; owner/ChatGPT lease only.
Guard: windows_resource_guard.py caps apply (SSD physical <=1.4e9 B/s, VRAM <=6GiB, RAM <=2GiB attributable, 2 physical cores).

## 1. Fail-closed memory budget accounting (new env gate, default off)
set LLAMA_BOOM_CTX_BUDGET_BYTES=2000000000
llama-completion.exe -m qwen4exp-model.gguf -c 32768 -n 32 -f prompt.txt -t 2
# expect log line: "boom memory accounting: total=... budget=2000000000"; init must FAIL CLOSED if total>budget.
# negative control: set LLAMA_BOOM_CTX_BUDGET_BYTES=1000000 -> context creation must fail with budget-exceeded error.

## 2. Ten independent slots / no cross-request state leak (llama-server or sequential cli)
# run 10 sequential generations same prompt seed 1; outputs must be bitwise identical to single-request reference.
llama-completion.exe -m qwen4exp-model.gguf -c 32768 -n 64 --seed 1 -f prompt.txt -t 2

## 3. cache1024/c512 paced generation reproduction (owner config reference)
# owner validated config per PR65 comment 7671091583: -LoadMode dio -MoeCacheMiB 1024 -c 512 paced chat generation.
# measure: accepted tok/s, physical SSD bytes/token (target <=14MB), RSS, VRAM.

## 4. rollback behavior note
# decode-time partial rollback is architecturally unavailable in hybrid memory (seq_rollback_max=0, fails closed).
# do not depend on rollback-based speculative flows until coverage mechanics are revisited.
