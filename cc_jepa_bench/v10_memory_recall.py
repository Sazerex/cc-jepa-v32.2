"""CC-JEPA v10.0 — Query-Indexed Wave Recall (поверх канона v9.7).

Ключевая идея: знание/навык не телепортируется случайно. Карта L1/L2 остаётся
нейтральной; для каждого query_key хранится ассоциация
`memory_index[query_key] -> target_signature` (целевая ячейка в L1). При повторном
запросе волна «зажигается» точечно от цели и гаснет после ответа — без вклеивания
аттракторов в карту (Working Memory Ignition).

Режимы: Cold Search (запрос не в индексе) -> Consolidation (запись ассоциации) ->
Direct Wave Recall (мгновенное вспоминание). Опровержение — Goal Invalidation on Visit.
"""

from __future__ import annotations

import sys
import os
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cc_jepa_bench.v9_7 import V9Agent
from cc_jepa_bench.bench_minigrid import NA


class V10Agent(V9Agent):
    name = "CC-JEPA-v10.1"

    def __init__(self):
        super().__init__()
        # Долговременный индекс резонанса: query_key -> target_signature (goal_cell)
        self.memory_index = {}
        self.query_key = None

    def reset(self, query_key=None):
        super().reset()
        self.query_key = query_key
        # загрузить ассоциацию для текущего запроса (если есть) — Direct Wave Recall
        if query_key is not None and query_key in self.memory_index:
            self.goal_cell = self.memory_index[query_key]
        elif query_key is not None:
            self.goal_cell = None  # холодный старт для нового запроса

    def step_update(self, obs, action, obs_next, reward, moved):
        super().step_update(obs, action, obs_next, reward, moved)
        # Consolidation: записать ассоциацию запрос -> цель при нахождении ответа
        if reward > 0 and self.query_key is not None and self.goal_cell is not None:
            self.memory_index[self.query_key] = self.goal_cell

    # --- v10.1: волново-графовая навигация к цели (BFS вместо greedy) ---
    def _goal_recall_action(self):
        if self.goal_cell is None or self._loc is None:
            return -1
        pid, drot, tx, ty = self._loc
        if self.goal_cell[0] != pid:
            return -1
        gx, gy = self.goal_cell[1], self.goal_cell[2]
        px = gx - tx
        py = gy - ty
        idx, idy = self._rot(px, py, (-drot) % 4)
        target = (idx, idy)
        adj = self._island_adj
        if target not in adj:
            if not self._known_free:
                return -1
            target = min(self._known_free,
                         key=lambda c: abs(c[0] - idx) + abs(c[1] - idy))
        start = (self._dx, self._dy)
        if start not in adj or target not in adj:
            return -1
        if start == target:
            return 2
        dist = {start: 0.0}
        prev = {start: None}
        q = deque([start])
        while q:
            cur = q.popleft()
            for nb in adj[cur]:
                if nb not in dist:
                    dist[nb] = dist[cur] + 1.0
                    prev[nb] = cur
                    q.append(nb)
        if target not in dist:
            return -1
        path = []
        cur = target
        while cur is not None and cur != start:
            path.append(cur)
            cur = prev[cur]
        if not path:
            return -1
        return self._action_to(path[-1])

    def act(self, obs, epsilon):
        self._last_obs = obs
        if self._u is None:
            self._u = self._inode((0, 0, 0))
            for a in range(NA):
                self._iuntried.add((self._u, a))
        u = self._u

        a = self._seek_goal(obs)
        if a >= 0:
            return a

        # Bridge Traversal Lock (наследуется логикой: если на перешейке — сойти)
        if (self._dx, self._dy) in self._portal_cells:
            for a_dir in range(4):
                ndx = self._dx + [1, 0, -1, 0][a_dir]
                ndy = self._dy + [0, 1, 0, -1][a_dir]
                if (ndx, ndy) not in self._known_walls:
                    rel = (a_dir - self._dir) % 4
                    if rel == 0:
                        return 2
                    if rel == 1:
                        return 1
                    if rel == 3:
                        return 0
                    return 1
            return 2

        # v10.1: BFS-навигация к запомненной цели (не greedy)
        a = self._goal_recall_action()
        if a >= 0:
            return a

        a = self._scan_turn_action()
        if a >= 0:
            return a

        if self._path and not self._dirty:
            while self._path and self._path[0] == (self._dx, self._dy):
                self._path.pop(0)
            if self._path:
                a = self._action_to(self._path[0])
                if a >= 0:
                    return a
            else:
                self._dirty = True

        if self._dirty:
            a = self._frontier_action()
            self._dirty = False
            if a >= 0:
                return a

        a = self._plan_island(u, None)
        if a >= 0:
            return a

        import torch
        if torch.rand(1).item() < epsilon:
            return int(torch.randint(0, NA, (1,)).item())
        return int(torch.randint(0, NA, (1,)).item())

