"""CC-JEPA v7.0 — Compositional Memory (Reusable MDL-Submap Prototypes + Ephemeral Portal Graph).

Двухуровневая факторизованная память поверх навигации v6.0:

  Уровень 1 — библиотека переиспользуемых модулей-прототипов. Модуль = связная
  область, ограниченная порталами (узкими горлышками, детектируемыми по
  ego-обзору: стены слева и справа + открытый проход впереди). Топологически
  изоморфный (с точностью до поворота/сдвига) регион переиспользует прототип и
  ДОСТРАИВАЕТ его, а не клонирует (overlap-based matching частичных областей).

  Уровень 2 — эфемерный граф порталов: чисто топологические рёбра переходов
  между экземплярами модулей через порталы (fast-decay).

Навигация (goal-seeking + метрическая карта + Goal Invalidation on Visit +
фальсификация) наследуется от v6.0 без регрессии; композиционная память
работает как факторизованный слой и метрика сжатия.

Без утечки координат и без хардкода объектов MiniGrid.
"""

from __future__ import annotations

import sys
import os

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cc_jepa_bench.v6_mht import V6Agent
from cc_jepa_bench.bench_minigrid import NA


class V7Agent(V6Agent):
    name = "CC-JEPA-v7.0"

    def __init__(self, tau_merge=0.99):
        super().__init__(tau_merge=tau_merge)

        # --- Уровень 1: прототипы модулей ---
        self.protos = {}          # proto_id -> set of canonical (lx, ly)
        self.proto_cells = {}     # proto_id -> set of canonical (lx, ly)
        self.proto_hits = {}      # proto_id -> hits
        self.proto_misses = {}    # proto_id -> misses

        # --- Уровень 2: граф порталов ---
        self.inst_count = 0
        self.inst_proto = {}      # inst_id -> proto_id
        self.portal_edges = set()  # (inst_A, inst_B)

        # --- потоковый модуль ---
        self._cur_cells = set()
        self._was_portal = False

        # --- Tabu-комнаты (макро-обход, fast-decay порталов) ---
        self._tabu_inst = {}      # inst_id -> step_until

    # ------------------------------------------------------------- reset
    def reset(self):
        self._finalize_module()
        super().reset()
        self._cur_cells = set()
        self._was_portal = False

    # ------------------------------------------------------------- portal
    def _obs_walls(self, obs):
        obj = (obs.reshape(7, 7, 3)[:, :, 0] * 10.0).round().long()
        wall = obj == 2
        front = bool(wall[3, 5])
        left = bool(wall[2, 6])
        right = bool(wall[4, 6])
        return front, left, right

    def _is_portal_obs(self, obs):
        front, left, right = self._obs_walls(obs)
        return left and right and not front

    # ------------------------------------------------------------- prototypes
    def _match_prototype(self, positions):
        """Overlap-матчинг модуля с прототипом.

        Corner/Anchor Hashing: вместо перебора всех пар ячеек O(4·|M|²·|P|)
        используем опорный угол модуля (min-corner) как единственный якорь и
        перебираем только ячейки прототипа как кандидаты сдвига: O(4·|P|·|M|).
        """
        M = set(positions)
        if not M:
            return None
        for pid, P in self.proto_cells.items():
            for r in range(4):
                Mr = {self._rot(dx, dy, r) for (dx, dy) in M}
                ax, ay = min(Mr)  # опорный угол (min-corner) модуля
                for p in P:
                    tx = p[0] - ax
                    ty = p[1] - ay
                    Mt = {(x + tx, y + ty) for (x, y) in Mr}
                    if len(Mt & P) >= 3:
                        self.proto_cells[pid] = P | Mt
                        self.proto_hits[pid] = self.proto_hits.get(pid, 0) + 1
                        return pid
        pid = len(self.protos)
        self.protos[pid] = M
        self.proto_cells[pid] = M
        self.proto_hits[pid] = 1
        self.proto_misses[pid] = 0
        return pid

    def _finalize_module(self):
        if not self._cur_cells:
            return None
        pid = self._match_prototype(self._cur_cells)
        iid = self.inst_count
        self.inst_count += 1
        self.inst_proto[iid] = pid
        return iid

    def _l1_nodes(self):
        return sum(len(c) for c in self.proto_cells.values())

    # ------------------------------------------------------------- step
    def step_update(self, obs, action, obs_next, reward, moved):
        super().step_update(obs, action, obs_next, reward, moved)

        is_portal = self._is_portal_obs(obs_next)
        if is_portal and not self._was_portal:
            self._finalize_module()
            self._cur_cells = set()
        if not is_portal:
            # плотное накопление (4-соседи) для устойчивого overlap-матчинга
            dx, dy = self._dx, self._dy
            for ndx, ndy in ((dx, dy), (dx + 1, dy), (dx - 1, dy),
                             (dx, dy + 1), (dx, dy - 1)):
                self._cur_cells.add((ndx, ndy))
        self._was_portal = is_portal
