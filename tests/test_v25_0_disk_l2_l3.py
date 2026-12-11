"""Смоук-тест v25.0 (Итерация 11) — Disk-Backed L2/L3 (sqlite3 WAL + LRU).

Приёмка (стресс ~1000 книг: 10^5 узлов, ~3·10^5 рёбер, CPU):
  * RAM минимальна (LRU-лимит + потоковая запись);
  * волновой поиск / rollout по диску < 10–15 мс;
  * no-forgetting: 100% знаний сохранны после перезапуска процесса (чтение с SSD).

Запуск:  .venv\\Scripts\\python.exe tests\\test_v25_0_disk_l2_l3.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
import tracemalloc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v25_0_disk_l2_l3 import DiskBackedHierarchy, make_corpus

RESULTS: list[tuple[str, bool, str]] = []
N_BOOKS = 1024  # 1024×100 узлов = 102 400 узлов, ~301k рёбер


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    d = tempfile.mkdtemp(prefix="ccjepa_v250_")
    path = os.path.join(d, "stress.db")

    tracemalloc.start()
    h = DiskBackedHierarchy(path)
    n_nodes, edges = make_corpus(n_books=N_BOOKS)
    h.bulk_load(n_nodes, edges)
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # --- 1. объём корпуса ---
    def test_corpus_size():
        assert h.node_count() == n_nodes, h.node_count()
        assert h.edge_count() == len(edges), h.edge_count()
        assert n_nodes >= 100_000 and len(edges) >= 300_000, (n_nodes, len(edges))

    # --- 2. RAM ограничена (LRU-лимит + потоковая запись) ---
    def test_ram_bounded():
        # LRU не растёт пропорционально графу
        for _ in range(50):
            h.reachable("n0", "n50", max_depth=50)
        assert len(h.lru) <= h.lru_max, f"LRU={len(h.lru)} > {h.lru_max}"
        # Python-куча не равна размеру корпуса (вершины/рёбра на SSD)
        assert peak < 120 * 1024 * 1024, f"пик RAM {peak/1e6:.0f} МБ"

    # --- 3. задержка поиска/rollout < 15 мс ---
    def test_latency():
        ts = []
        for _ in range(20):
            t0 = time.perf_counter()
            h.reachable("n0", "n50", max_depth=50)
            ts.append((time.perf_counter() - t0) * 1000)
        assert max(ts) < 15.0, f"reachable max {max(ts):.1f} мс"
        ts = []
        for _ in range(20):
            t0 = time.perf_counter()
            h.rollout("n90", {"n91", "n92", "n93"})
            ts.append((time.perf_counter() - t0) * 1000)
        assert max(ts) < 15.0, f"rollout max {max(ts):.1f} мс"

    # --- 4. no-forgetting после перезапуска (чтение с SSD) ---
    def test_no_forgetting():
        h.close()
        h2 = DiskBackedHierarchy(path)
        assert h2.node_count() == n_nodes, f"узлов {h2.node_count()}"
        assert h2.edge_count() == len(edges), f"рёбер {h2.edge_count()}"
        assert h2.reachable("n0", "n50", max_depth=50) is True
        h2.close()

    # --- 5. интеграция: кортекс -> диск ---
    def test_flush_cortex_to_disk():
        from cc_jepa_bench.v23_3_integration import CognitiveCortex
        cx = CognitiveCortex()
        cx.add_world("survive", "requires", "water")
        cx.add_world("fire", "requires", "wood")
        cx.ground_visual("water", 1)
        disk = cx.flush_to_disk(os.path.join(d, "cortex.db"))
        assert disk.node_count() == 4, disk.node_count()
        assert disk.edge_count() == 2, disk.edge_count()
        assert disk.reachable("survive", "water", max_depth=1) is True
        disk.close()

    for name, fn in [
        ("Корпус >=10^5 узлов, >=3·10^5 рёбер", test_corpus_size),
        ("RAM минимальна (LRU-лимит)", test_ram_bounded),
        ("Поиск/rollout < 15 мс", test_latency),
        ("no-forgetting после перезапуска", test_no_forgetting),
        ("Интеграция: кортекс -> диск", test_flush_cortex_to_disk),
    ]:
        check(name, fn)

    print(f"  [info] пик Python-RAM: {peak/1e6:.1f} МБ, БД на SSD: {h.db_size()/1e6:.1f} МБ")
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print("=" * 60)
    for name, ok, msg in RESULTS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -> {msg}" if not ok else ""))
    print("=" * 60)
    print(f"ИТОГО: {passed}/{len(RESULTS)} пройдено")
    if passed != len(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
