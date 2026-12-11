"""Смоук/стресс-тест v32.2 — масштаб: быстрая центральность на 1M+ узлов.

Приёмка:
  1) быстрая центральность коррелирует с точным O(N^3) расчётом (Spearman >= 0.9,
     top-5 overlap >= 0.8) на малых графах;
  2) на 1 000 000 узлов расчёт центральности линеен (нет комбинаторного взрыва)
     и укладывается в RAM < 500 МБ;
  3) волна λ и ThinkingLoop на локальном подграфе < 20 мс;
  4) деградация Extractor-F1 = 0 (F1 остаётся >= 0.65, Fabrication-Rate = 0).

Запуск:  .venv\\Scripts\\python.exe tests\\test_v32_2_scale.py
"""

from __future__ import annotations

import os
import sys
import time
import gc
import tracemalloc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from collections import defaultdict

from cc_jepa_bench.v32_2_centrality import (
    CAUSAL_CHANNELS, fast_centrality, fast_centrality_deps,
    causal_centrality_exact, spearman, top_overlap,
)
from cc_jepa_bench.v22_advisor import DEPENDENCIES
from cc_jepa_bench.v23_2_wave import SURVIVAL_EDGES, lambda_backpropagate
from cc_jepa_bench.v23_3_integration import CognitiveCortex
from cc_jepa_bench.v32_1_thinking_loop import ThinkingLoop
from cc_jepa_bench.v32_0_eval import evaluate

SCALE_N = int(os.environ.get("CCJEPA_SCALE_N", "1000000"))
SCALE_K = 10
WAVE_TARGET = 0.02        # 20 мс
CENTRALITY_TARGET = 120.0  # щедрый потолок (фактич. ~4 с)
RAM_TARGET_MB = 500.0

RESULTS: list[tuple[str, bool, str]] = []
METRICS: dict[str, str] = {}


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def _survival_exact():
    ed = defaultdict(set)
    for x, c, y in SURVIVAL_EDGES:
        if c in CAUSAL_CHANNELS:
            ed[x].add(y)
    return causal_centrality_exact({k: list(v) for k, v in ed.items()})


def main() -> None:
    def test_correlation():
        exact = causal_centrality_exact(DEPENDENCIES)
        fast = fast_centrality_deps(DEPENDENCIES)
        assert spearman(exact, fast) >= 0.9, spearman(exact, fast)
        assert top_overlap(exact, fast, 5) >= 0.8
        exact2 = _survival_exact()
        fast2 = fast_centrality(SURVIVAL_EDGES)
        assert spearman(exact2, fast2) >= 0.9, spearman(exact2, fast2)
        assert top_overlap(exact2, fast2, 5) >= 0.8

    def test_tiny_exact():
        deps = {"a": ["b"], "b": ["c"]}
        assert spearman(causal_centrality_exact(deps), fast_centrality_deps(deps)) >= 0.999

    def test_scale_1m():
        n = SCALE_N
        edges = [(i, "requires", i + 1) for i in range(n - 1)]
        t0 = time.perf_counter()
        cent = fast_centrality(edges, k=SCALE_K)
        t_cent = time.perf_counter() - t0
        assert len(cent) == n, f"узлов {len(cent)} != {n}"
        assert t_cent < CENTRALITY_TARGET, f"центральность {t_cent:.1f}с"
        del cent

        tracemalloc.start()
        _ = fast_centrality(edges, k=SCALE_K)
        _cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mb = peak / (1024 * 1024)
        assert peak_mb < RAM_TARGET_MB, f"RAM {peak_mb:.0f}МБ >= {RAM_TARGET_MB}"
        METRICS["centrality"] = f"{t_cent:.1f}с"
        METRICS["ram"] = f"{peak_mb:.0f}МБ"
        METRICS["scale"] = f"{n:,} узлов"
        del edges
        gc.collect()

    def test_wave_fast():
        gc.collect()
        n = 2000
        edges = [(f"n{i}", "requires", f"n{i + 1}") for i in range(n - 1)]
        lam = {}
        best = float("inf")
        for _ in range(10):
            t0 = time.perf_counter()
            lam = lambda_backpropagate(edges, {f"n{n - 1}": 1.0}, iters=8)
            best = min(best, time.perf_counter() - t0)
        assert lam, "λ-поле пусто"
        assert best < WAVE_TARGET, f"волна {best * 1000:.1f}мс >= {WAVE_TARGET * 1000}мс"
        METRICS["wave"] = f"{best * 1000:.1f}мс"

    def test_thinking_fast():
        gc.collect()
        ctx = CognitiveCortex()
        ctx.add_world("фермент", "triggers", "воспаление")
        ctx.add_world("воспаление", "triggers", "боль")
        ctx.add_ontology_edge("фермент", "is_a", "белок")
        ctx.consolidate()
        loop = ThinkingLoop(ctx)
        for _ in range(3):
            loop.think("фермент")  # прогрев (одноразовая загрузка pymorphy3)
        best = float("inf")
        for _ in range(10):
            t0 = time.perf_counter()
            res = loop.think("фермент")
            loop.verbalize(res)
            best = min(best, time.perf_counter() - t0)
        assert best < WAVE_TARGET, f"ThinkingLoop {best * 1000:.1f}мс >= {WAVE_TARGET * 1000}мс"
        METRICS["thinking"] = f"{best * 1000:.1f}мс"

    def test_f1_no_degradation():
        m = evaluate()
        assert m["f1"] >= 0.65, f"F1 = {m['f1']}"
        assert m["fabrication_rate"] == 0.0
        METRICS["f1"] = str(m["f1"])

    check("Корреляция с точным O(N^3)", test_correlation)
    check("Точное совпадение на крошечном графе", test_tiny_exact)
    check("Масштаб 1M: время + RAM", test_scale_1m)
    check("Волна λ < 20 мс", test_wave_fast)
    check("ThinkingLoop < 20 мс", test_thinking_fast)
    check("Деградация Extractor-F1 = 0", test_f1_no_degradation)

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print("=" * 64)
    for name, ok, msg in RESULTS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -> {msg}" if not ok else ""))
    if METRICS:
        print("-" * 64)
        print("Замеры: "
              f"scale={METRICS.get('scale')}, centrality={METRICS.get('centrality')}, "
              f"RAM={METRICS.get('ram')}, wave={METRICS.get('wave')}, "
              f"ThinkingLoop={METRICS.get('thinking')}, F1={METRICS.get('f1')}")
    print("=" * 64)
    print(f"ИТОГО: {passed}/{len(RESULTS)} пройдено")
    if passed != len(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
