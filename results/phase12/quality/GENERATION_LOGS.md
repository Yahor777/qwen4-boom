# Phase 12 — actual generation logs

Классификация: MEASURED diagnostic generation on NVIDIA T4 controlled surrogate. Не RX570 evidence, не packed compressed model, не quality parity.

## Exact control, reasoning off, 96 tokens

Prompt: `Write a Python function that returns the nth Fibonacci number, then explain it briefly.`

~~~text
# Fibonacci Function

Here are two clean approaches: an **iterative** version (recommended) and a **recursive** version.

## Iterative (Preferred)

```python
def fibonacci(n):
    """Return the nth Fibonacci number (0-indexed)."""
    if n < 0:
        raise ValueError("n must be a non-negative integer")
    if n <= 1:
        return n

    a, b = 0
~~~

Prompt speed `20.1 t/s`, generation `11.9 t/s` on T4.

## Joint residual-replay diagnostic, reasoning off, 96 tokens

~~~text
# Nth Fibonacci Number

```python
def fibonacci(n):
    """Return the nth Fibonacci number (0-indexed)."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if n <= 1:
        return n

    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
~~~

Prompt speed `20.8 t/s`, generation `12.0 t/s` on T4.

## Interpretation

Generation works and remains superficially coherent on this short prompt, including in the joint residual-replay diagnostic. Это не доказывает parity: sample слишком мал, output truncated, downstream paired KLD catastrophic, residual replay is corpus-position-specific rather than a packed compressed model, а physical storage controlled surrogate около 56.5GB. Полные logs находятся вне git в `/home/ubuntu/data/phase12_quality/generation_*_code/run.log`.
