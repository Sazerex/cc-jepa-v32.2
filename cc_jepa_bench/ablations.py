"""CC-JEPA — контролируемые абляции по механизмам (без MiniGrid).

Изолированные абляции: каждый механизм вкл/выкл, измеряем эффект. Воспроизводит
механику v7/v10 на синтетических структурах (D₄-симметрия, хэш-якорь, запросный
индекс). Цель — показать, что именно даёт прирост, отдельно по каждому механизму.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\ablations.py
"""

from __future__ import annotations

import os
import sys
import time
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ---------------------------------------------------------------- 1) D₄-слайсинг
def _rot(dx, dy, r):
    for _ in range(r % 4):
        dx, dy = -dy, dx
    return dx, dy


def rotate(cells, r):
    return {_rot(dx, dy, r) for dx, dy in cells}


def make_room():
    """L-образная комната (несимметрична при повороте на 90°)."""
    cells = set()
    for x in range(9):
        cells.add((x, 0))
    for y in range(1, 6):
        cells.add((0, y))
    return cells


def match_prototype(M, protos, use_d4, ratio=0.8):
    M = set(M)
    for pid, P in protos.items():
        best = (0.0, None)
        for r in (range(4) if use_d4 else (0,)):
            Mr = rotate(M, r)
            ax, ay = min(Mr)
            for p in P:
                tx, ty = p[0] - ax, p[1] - ay
                Mt = {(x + tx, y + ty) for x, y in Mr}
                ov = len(Mt & P) / len(M)
                if ov > best[0]:
                    best = (ov, Mt)
        if best[0] >= ratio:
            protos[pid] = P | best[1]
            return pid
    pid = len(protos)
    protos[pid] = set(M)
    return pid


def d4_ablation():
    room = make_room()
    rooms = [rotate(room, r) for r in range(4)]
    print("[D4-slicing] 4 симметричные (D4) комнаты, L-образ:")
    for use_d4 in (True, False):
        protos = {}
        for R in rooms:
            match_prototype(R, protos, use_d4)
        n_cells = sum(len(p) for p in protos.values())
        print(f"  {'on ' if use_d4 else 'off'}: прототипов={len(protos)}  "
              f"L1-ячеек={n_cells}  сжатие={4 / len(protos):.1f}x")


# ----------------------------------------------------------- 2) Corner Hashing
def match_time(protos, M, use_anchor, n_rot=4):
    t0 = time.perf_counter()
    for _ in range(50):
        for pid, P in protos.items():
            for r in range(n_rot):
                Mr = rotate(M, r)
                if use_anchor:
                    ax, ay = min(Mr)
                    for p in P:
                        tx, ty = p[0] - ax, p[1] - ay
                        Mt = {(x + tx, y + ty) for x, y in Mr}
                        _ = Mt & P
                else:
                    # брутфорс: перебор всех пар (a, b) как сдвига
                    for a in Mr:
                        for b in P:
                            tx, ty = b[0] - a[0], b[1] - a[1]
                            Mt = {(x + tx, y + ty) for x, y in Mr}
                            _ = Mt & P
    return (time.perf_counter() - t0) / 50 * 1e3  # мс


def hashing_ablation():
    room = make_room()
    protos = {0: rotate(room, 0)}
    M = rotate(room, 1)
    t_anchor = match_time(protos, M, True)
    t_brute = match_time(protos, M, False)
    print(f"[Corner/Anchor Hashing] match: якорь={t_anchor:.3f} мс  "
          f"брутфорс={t_brute:.3f} мс  ускорение={t_brute / max(t_anchor, 1e-9):.1f}x")


# ---------------------------------------------------------- 3) Query-Index
def query_index_ablation(n=500, depth=6):
    g = {i: {i + 1} for i in range(n - 1)}
    g[n - 1] = set()

    def cold_bfs(start, target):
        steps = 0
        q = deque([start])
        seen = {start}
        while q:
            cur = q.popleft()
            if cur == target:
                return steps
            for nxt in g.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
            steps += 1
        return steps

    # холодный поиск
    t0 = time.perf_counter()
    cold_steps = cold_bfs(0, n - 1)
    cold_t = (time.perf_counter() - t0) * 1e6

    # консолидация -> прямой recall O(1)
    index = {q: n - 1 for q in range(100)}
    t0 = time.perf_counter()
    for q in range(100):
        _ = index[q]
    direct_t = (time.perf_counter() - t0) / 100 * 1e6

    print(f"[Query-Index] холодный BFS={cold_steps} шагов ({cold_t:.1f} мкс), "
          f"indexed recall={direct_t:.3f} мкс/запрос "
          f"({cold_t / max(direct_t, 1e-9):.0f}x)")


def main():
    print("CC-JEPA — абляции по механизмам\n")
    d4_ablation()
    hashing_ablation()
    query_index_ablation()


if __name__ == "__main__":
    main()
