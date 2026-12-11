"""CC-JEPA — единый измерительный харнесс (CPU).

Одна функция измерения для всех этапов (v15/v16/v17) и бейзлайнов:
латентность (мс) и пиковая память (МБ) на CPU. Без этого результаты
несопоставимы между этапами.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\bench_harness.py
"""

from __future__ import annotations

import gc
import sys
import time
import tracemalloc


def measure(fn, *args, n_repeat=1, warmup=0, _name="call", **kwargs):
    """Измерить среднюю латентность (мс) и пиковую память (МБ) вызова fn.

    fn вызывается warmup раз для прогрева (не замеряется), затем n_repeat раз
    с tracemalloc для пиковой памяти. Возвращает dict(latency_ms, peak_mb, n).
    """
    for _ in range(warmup):
        fn(*args, **kwargs)

    lat = []
    peak = 0.0
    for _ in range(max(n_repeat, 1)):
        gc.collect()
        tracemalloc.start()
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        lat.append((time.perf_counter() - t0) * 1e3)
        _, pk = tracemalloc.get_traced_memory()
        peak = max(peak, pk)
        tracemalloc.stop()

    return {
        "name": _name,
        "latency_ms": sum(lat) / len(lat),
        "peak_mb": peak / 1e6,
        "n": len(lat),
    }


def report(m):
    print(f"[{m['name']:24s}] latency={m['latency_ms']:8.2f} мс  "
          f"peak={m['peak_mb']:8.2f} МБ  (n={m['n']})")
    return m


def main():
    # самотест: измеряем тривиальный вызов
    report(measure(lambda: sum(range(100000)), _name="sum(100k)"))
    import numpy as np
    report(measure(lambda: (np.random.rand(1000, 1000) @ np.random.rand(1000, 1000)),
                   _name="matmul 1k"))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
