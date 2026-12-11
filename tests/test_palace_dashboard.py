"""Смоук-тест — дашборд «Чертогов разума» (эндпоинты).

Запускает сервер в потоке, бьёт /api/status, /api/graph, /api/ask, проверяет JSON.

Запуск:  .venv\\Scripts\\python.exe tests\\test_palace_dashboard.py
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from http.server import HTTPServer

from cc_jepa_bench.palace_dashboard import Handler, PORT

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    srv = HTTPServer(("localhost", PORT), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    time.sleep(0.5)

    def hit(p):
        return json.load(urllib.request.urlopen(
            f"http://localhost:{PORT}{p}", timeout=10))

    st = hit("/api/status")
    gr = hit("/api/graph")
    q = urllib.parse.quote("cat eats fish")
    an = hit(f"/api/ask?q={q}")

    def test_status():
        assert "nodes" in st and "stage" in st

    def test_graph():
        assert "nodes" in gr and "edges" in gr

    def test_ask():
        assert "answer" in an and "path" in an

    def test_html():
        r = urllib.request.urlopen(f"http://localhost:{PORT}/", timeout=10)
        assert "<canvas" in r.read().decode("utf-8")

    for name, fn in [
        ("/api/status возвращает JSON", test_status),
        ("/api/graph возвращает узлы/рёбра", test_graph),
        ("/api/ask возвращает ответ+волну", test_ask),
        ("HTML содержит Canvas", test_html),
    ]:
        check(name, fn)

    srv.shutdown()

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
