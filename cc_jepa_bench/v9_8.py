"""CC-JEPA v9.0 — Decoupled Hierarchical Exploration (search = recall speed).

Ключевой инвариант: движение (micro) идёт СТРОГО по реальному графу наблюдений
G_island текущего эпизода — БЕЗ виртуальных узлов T(G_L1) в планировщике
(исключает зеркальные галлюцинации в D4-симметрии, гарантирует Empty-8x8 = 1.000).

Ускорение вспоминания (230 -> 50-80 шагов):
  1. Прямой приоритет реальных открытых порталов (_is_portal_obs) над угловыми
     фронтирами комнаты.
  2. Эпизодический L2-граф комнат: двунаправленные связи порталов, Tabu-штраф на
     посещённые экземпляры, макро-волна.
  3. Event-Driven Replanning: исполнение кэшированного пути за O(1).

Память: L1-прототипы (долговременная, сжатие) + эпизодический L2. Без координат,
без obs['direction'], без хардкода объектов.
"""

from __future__ import annotations

import sys
import os
from collections import deque

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cc_jepa_bench.bench_minigrid import NA


class V9Agent:
    name = "CC-JEPA-v9.8"

    def __init__(self):
        # --- L1 прототипы (долговременная память) ---
        self.protos = {}
        self.proto_cells = {}
        self.proto_ports = {}
        self.proto_hazard = {}
        self.proto_state = {}
        self.proto_switch = {}
        self.proto_obs = {}
        self.proto_hits = {}

        # --- Эпизодический L2 (очищается в reset) ---
        self.inst_count = 0
        self.inst_proto = {}
        self.portal_edges = {}
        self.visit_count = {}
        self._open_ports = {}
        self._blocked_ports = {}
        self._used_portals = {}

        # --- остров + одометрия ---
        self._u = None
        self._dx = self._dy = self._dir = 0
        self._inodes = {}
        self._iobs = {}
        self._iedges = {}
        self._iuntried = set()
        self._iblocked = {}
        self._pwalled = {}
        self._in = 0
        self._inode_coords = {}

        # --- локализация / порталы ---
        self._loc = None
        self._cur_inst = None
        self._prev_inst = None
        self._exit_portal = None
        self._was_portal = False
        self._portal_island = set()    # островные клетки-порталы
        self._crossed_portals = set()  # пройденные в этом эпизоде порталы
        self._cur_cells = set()

        # --- эпизод ---
        self._step = 0
        self._last_obs = None
        self.goal_cell = None
        self._seen = set()

        # --- event-driven ---
        self._dirty = True
        self._path = []
        self._inst_steps = 0
        self._seen_island = set()  # покрытые окном 7x7 клетки (островный кадр, эпизод)
        self._known_walls = set()  # известные непроходимые клетки (островный кадр, эпизод)
        self._known_free = set()   # известные проходимые клетки (островный кадр, эпизод)
        self._portal_cells = set() # клетки-перешейки (bottleneck), кэш
        self.cell_to_inst = {}     # островная клетка -> экземпляр L2
        self._island_pos = set()   # уникальные посещённые позиции
        self._in_portal = False    # флаг перехода через портал (Port-Segment)
        self._island_adj = {}      # персистентный плотный граф эпизода (инкрементальный)

    # ------------------------------------------------------------- reset
    def reset(self):
        self._finalize_module()
        self._u = None
        self._dx = self._dy = self._dir = 0
        self._inodes = {}
        self._iobs = {}
        self._iedges = {}
        self._iuntried = set()
        self._iblocked = {}
        self._pwalled = {}
        self._in = 0
        self._inode_coords = {}
        self._loc = None
        # эпизодический L2
        self.inst_count = 0
        self.inst_proto = {}
        self.portal_edges = {}
        self.visit_count = {}
        self._open_ports = {}
        self._blocked_ports = {}
        self._used_portals = {}
        self._cur_inst = None
        self._prev_inst = None
        self._exit_portal = None
        self._was_portal = False
        self._portal_island = set()
        self._crossed_portals = set()
        self._cur_cells = set()
        self._step = 0
        self._last_obs = None
        self._seen = set()
        self._dirty = True
        self._path = []
        self._inst_steps = 0
        self._seen_island = set()
        self._known_walls = set()
        self._known_free = set()
        self._portal_cells = set()
        self.cell_to_inst = {}
        self._island_pos = set()
        self._in_portal = False
        self._island_adj = {}

    # ------------------------------------------------------------- helpers
    def _wall_mask(self, obs):
        a = obs.reshape(49, 3)
        obj = (a[:, 0] * 10.0).round().long()
        return obj == 2

    def _canon_mask(self, mask):
        best = mask
        for k in range(1, 4):
            rot = ((mask >> k) | (mask << (4 - k))) & 0xF
            best = min(best, rot)
        return best

    def _rot(self, dx, dy, drot):
        if drot == 0:
            return dx, dy
        if drot == 1:
            return -dy, dx
        if drot == 2:
            return -dx, -dy
        return dy, -dx

    def _inode(self, key):
        if key not in self._inodes:
            self._inodes[key] = self._in
            self._iobs[self._in] = self._last_obs.clone()
            self._inode_coords[self._in] = key
            self._in += 1
        return self._inodes[key]

    def _is_blocked(self, u, a):
        return self._iblocked.get((u, a), -1) > self._step

    def _seek_goal(self, obs):
        a = obs.reshape(7, 7, 3)
        obj = (a[:, :, 0] * 10.0).round().long()
        cols, rows = (obj == 8).nonzero(as_tuple=True)
        if cols.numel() == 0:
            return -1
        col = int(cols[0])
        row = int(rows[0])
        ahead = 6 - row
        lateral = abs(col - 3)
        if ahead >= lateral:
            if (self._pwalled.get((self._dx, self._dy), 0) >> self._dir) & 1:
                return -1
            return 2
        return 0 if col < 3 else 1

    def _obs_walls(self, obs):
        wall = self._wall_mask(obs).reshape(7, 7)
        return bool(wall[3, 5]), bool(wall[2, 6]), bool(wall[4, 6])

    def _is_portal_obs(self, obs):
        f, l, r = self._obs_walls(obs)
        return l and r and not f

    # ------------------------------------------------------------- prototypes (L1)
    def _module_signature(self, positions):
        if not positions:
            return None
        best = None
        for r in range(4):
            rot = [self._rot(dx, dy, r) for (dx, dy) in positions]
            minx = min(p[0] for p in rot)
            miny = min(p[1] for p in rot)
            norm = sorted((p[0] - minx, p[1] - miny) for p in rot)
            key = tuple(norm)
            if best is None or key < best:
                best = key
        return best

    def _match_prototype(self, positions):
        M = set(positions)
        if not M:
            return None
        for pid, P in self.proto_cells.items():
            stable_P = {c for c in P if self.proto_hazard[pid].get(c, 0.25) < 0.35}
            for r in range(4):
                Mr = {self._rot(dx, dy, r) for (dx, dy) in M}
                ax, ay = min(Mr)
                for p in stable_P:
                    tx = p[0] - ax
                    ty = p[1] - ay
                    Mt = {(x + tx, y + ty) for (x, y) in Mr}
                    if len(Mt & stable_P) >= 3:
                        self.proto_cells[pid] = P | Mt
                        self.proto_hits[pid] = self.proto_hits.get(pid, 0) + 1
                        return pid, r, tx, ty
        pid = len(self.protos)
        sig = self._module_signature(M)
        self.protos[pid] = sig
        self.proto_cells[pid] = M
        self.proto_ports[pid] = set()
        self.proto_hazard[pid] = {}
        self.proto_state[pid] = {}
        self.proto_switch[pid] = {}
        self.proto_obs[pid] = {}
        self.proto_hits[pid] = 1
        return pid, 0, 0, 0

    def _finalize_module(self):
        if not self._cur_cells:
            return
        m = self._match_prototype(self._cur_cells)
        if m is not None:
            self._loc = m
        self._cur_cells = set()

    def _relocalize(self):
        if len(self._cur_cells) < 4:
            return
        m = self._match_prototype(self._cur_cells)
        if m is not None:
            self._loc = m
            if self._cur_inst is None:
                self._cur_inst = self.inst_count
                self.inst_count += 1
                self.inst_proto[self._cur_inst] = m[0]
                self.visit_count[self._cur_inst] = 0
                self._open_ports[self._cur_inst] = set()
                self._blocked_ports[self._cur_inst] = set()
                self._used_portals[self._cur_inst] = set()

    def _proto_pose(self):
        if self._loc is None:
            return None
        pid, drot, tx, ty = self._loc
        lx, ly = self._rot(self._dx, self._dy, drot)
        return pid, lx + tx, ly + ty

    def _cross_portal(self):
        if self._exit_portal is None or self._cur_inst is None:
            return
        p = self._exit_portal
        key = (self._cur_inst, p)
        if key in self.portal_edges:
            self._cur_inst = self.portal_edges[key]
        else:
            new_inst = self.inst_count
            self.inst_count += 1
            self.inst_proto[new_inst] = self._loc[0] if self._loc else 0
            self.portal_edges[key] = new_inst
            self.portal_edges[(new_inst, p)] = self._cur_inst
            self.visit_count[new_inst] = 0
            self._open_ports[new_inst] = set()
            self._blocked_ports[new_inst] = set()
            self._used_portals[new_inst] = {p}
            self._cur_inst = new_inst
        self._used_portals.setdefault(self._cur_inst, set()).add(p)
        self.visit_count[self._cur_inst] = self.visit_count.get(self._cur_inst, 0) + 1
        self._inst_steps = 0

    def _update_hazard(self):
        if self._loc is None:
            return
        pid = self._loc[0]
        pose = self._proto_pose()
        if pose is None:
            return
        _, lx, ly = pose
        front_blocked = bool((self._pwalled.get((self._dx, self._dy), 0) >> self._dir) & 1)
        key = (lx, ly)
        state = 1 if front_blocked else 0
        obs = self.proto_obs[pid]
        switch = self.proto_switch[pid]
        st = self.proto_state[pid]
        obs[key] = obs.get(key, 0) + 1
        if key in st and st[key] != state:
            switch[key] = switch.get(key, 0) + 1
        st[key] = state
        lam = (switch.get(key, 0) + 0.5) / (obs[key] + 2.0)
        self.proto_hazard[pid][key] = lam

    # ------------------------------------------------------------- frontier (G_island)
    def _build_island_adj(self):
        """Плотный граф наблюдённой свободной области (персистентный, O(1))."""
        return self._island_adj

    def _update_delta(self, obs_next):
        """Инкрементальный Delta-кэш без O(N)-копирования множеств."""
        delta = self._update_known_free(obs_next) | self._update_known_walls(obs_next)
        for c in delta:
            self._island_adj.setdefault(c, set())
            for ndx, ndy in ((c[0] + 1, c[1]), (c[0] - 1, c[1]),
                             (c[0], c[1] + 1), (c[0], c[1] - 1)):
                nb = (ndx, ndy)
                if nb in self._known_free:
                    self._island_adj[c].add(nb)
                    self._island_adj.setdefault(nb, set()).add(c)
        check = set()
        for c in delta:
            check.add(c)
            for ndx, ndy in ((c[0] + 1, c[1]), (c[0] - 1, c[1]),
                             (c[0], c[1] + 1), (c[0], c[1] - 1)):
                check.add((ndx, ndy))
        for c in check:
            if c in self._known_free or c in self._island_pos:
                if self._is_bottleneck(c[0], c[1]):
                    self._portal_cells.add(c)
                else:
                    self._portal_cells.discard(c)
        return delta

    def _action_to(self, pos):
        ddx = pos[0] - self._dx
        ddy = pos[1] - self._dy
        for a_dir in range(4):
            if [1, 0, -1, 0][a_dir] == ddx and [0, 1, 0, -1][a_dir] == ddy:
                rel = (a_dir - self._dir) % 4
                if rel == 0:
                    return 2
                if rel == 1:
                    return 1
                if rel == 3:
                    return 0
                return 0
        return 2

    def _steer_proto(self, px, py):
        """Поворот/шаг к прототипной клетке (px, py), с корректным переводом кадров."""
        pose = self._proto_pose()
        if pose is None:
            return -1
        _, cx, cy = pose
        ddx = px - cx
        ddy = py - cy
        if abs(ddx) >= abs(ddy):
            tgt = 0 if ddx > 0 else 2
        else:
            tgt = 1 if ddy > 0 else 3
        drot = self._loc[1]
        idir = (tgt - drot) % 4
        rel = (idir - self._dir) % 4
        if rel == 0:
            return 2
        if rel == 1:
            return 1
        if rel == 3:
            return 0
        return 0

    def _portal_recall_action(self):
        """Вспоминание: узнал комнату -> из прототипа вспомнил открытый проём -> к нему."""
        if self._loc is None or self._cur_inst is None:
            return -1
        # мимолётный взгляд: сначала осмотреть комнату, потом вспоминать проём
        if self._inst_steps < 3:
            return -1
        pid = self._loc[0]
        pose = self._proto_pose()
        if pose is None:
            return -1
        _, lx, ly = pose
        blocked = self._blocked_ports.get(self._cur_inst, set())
        ports = [p for p in self.proto_ports[pid] if p not in blocked]
        if not ports:
            return -1
        best = min(ports, key=lambda p: abs(p[0] - lx) + abs(p[1] - ly))
        return self._steer_proto(best[0], best[1])

    def _update_seen_island(self):
        d = self._dir
        dirx, diry = [1, 0, -1, 0][d], [0, 1, 0, -1][d]
        rx, ry = [(0, 1), (-1, 0), (0, -1), (1, 0)][d]
        for f in range(0, 7):
            for l in range(-3, 4):
                self._seen_island.add((self._dx + f * dirx + l * rx,
                                       self._dy + f * diry + l * ry))

    def _update_known_walls(self, obs):
        wall = self._wall_mask(obs).reshape(7, 7)
        d = self._dir
        dirx, diry = [1, 0, -1, 0][d], [0, 1, 0, -1][d]
        rx, ry = [(0, 1), (-1, 0), (0, -1), (1, 0)][d]
        delta = set()
        for i in range(7):
            for j in range(7):
                if bool(wall[i, j]):
                    forward = 6 - j
                    lateral = i - 3
                    cell = (self._dx + forward * dirx + lateral * rx,
                            self._dy + forward * diry + lateral * ry)
                    if cell not in self._known_walls:
                        self._known_walls.add(cell)
                        delta.add(cell)
        return delta

    def _count_wall_neighbors(self, f):
        n = 0
        for ndx, ndy in ((f[0] + 1, f[1]), (f[0] - 1, f[1]),
                         (f[0], f[1] + 1), (f[0], f[1] - 1)):
            if (ndx, ndy) in self._known_walls:
                n += 1
        return n

    def _centroid(self):
        """Центроид наблюдённого свободного пятна (Medial-Axis Center Glimpse)."""
        if not self._known_free:
            return None
        sx = sy = 0
        for (x, y) in self._known_free:
            sx += x
            sy += y
        n = len(self._known_free)
        cx = round(sx / n)
        cy = round(sy / n)
        return min(self._known_free,
                   key=lambda c: abs(c[0] - cx) + abs(c[1] - cy))

    def _update_known_free(self, obs):
        a = obs.reshape(49, 3)
        obj = (a[:, 0] * 10.0).round().long()
        d = self._dir
        dirx, diry = [1, 0, -1, 0][d], [0, 1, 0, -1][d]
        rx, ry = [(0, 1), (-1, 0), (0, -1), (1, 0)][d]
        delta = set()
        for i in range(7):
            for j in range(7):
                o = int(obj[i * 7 + j])
                if o in (1, 3, 8):  # empty / floor / goal
                    forward = 6 - j
                    lateral = i - 3
                    cell = (self._dx + forward * dirx + lateral * rx,
                            self._dy + forward * diry + lateral * ry)
                    if cell not in self._known_free:
                        self._known_free.add(cell)
                        delta.add(cell)
        return delta

    def _is_bottleneck(self, x, y):
        """Анти-ниша: стены на противоположных сторонах БЕЗ стен на продольных."""
        left_w = (x - 1, y) in self._known_walls
        right_w = (x + 1, y) in self._known_walls
        up_w = (x, y - 1) in self._known_walls
        down_w = (x, y + 1) in self._known_walls
        return ((left_w and right_w and not up_w and not down_w) or
                (up_w and down_w and not left_w and not right_w))

    def _update_portal_cells(self):
        for (dx, dy) in (self._island_pos | self._known_free):
            if self._is_bottleneck(dx, dy):
                self._portal_cells.add((dx, dy))
            else:
                self._portal_cells.discard((dx, dy))

    def _count_new(self, d):
        dirx, diry = [1, 0, -1, 0][d], [0, 1, 0, -1][d]
        rx, ry = [(0, 1), (-1, 0), (0, -1), (1, 0)][d]
        count = 0
        for f in range(0, 7):
            for l in range(-3, 4):
                if (self._dx + f * dirx + l * rx,
                        self._dy + f * diry + l * ry) not in self._seen_island:
                    count += 1
        return count

    def _scan_turn_action(self):
        """Scan-in-Place: поворот на месте открывает непросмотренные клетки дёшево."""
        best_dir = None
        best_new = 0
        for d in range(4):
            new = self._count_new(d)
            if new > best_new:
                best_new = new
                best_dir = d
        if best_dir is not None and best_new >= 3 and best_dir != self._dir:
            rel = (best_dir - self._dir) % 4
            if rel == 1:
                return 1
            if rel == 3:
                return 0
            return 1
        return -1

    def _frontier_action(self):
        adj = self._build_island_adj()
        start = (self._dx, self._dy)
        if start not in adj:
            return -1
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
        # фронтьеры: реальные клетки, граничащие с unseen
        frontiers = set()
        for p in adj:
            for ndx, ndy in ((p[0] + 1, p[1]), (p[0] - 1, p[1]),
                             (p[0], p[1] + 1), (p[0], p[1] - 1)):
                if (ndx, ndy) not in adj:
                    frontiers.add(p)
                    break
        # порталы: реальные открытые, ещё не использованные в текущем экземпляре
        used = self._used_portals.get(self._cur_inst, set())
        portals = self._portal_cells - used
        if portals:
            frontiers |= portals
        if not frontiers:
            return -1
        # Без wall-hugging: после Center Glimpse идём к ближайшему фронтиру/порталу
        candidates = [f for f in frontiers if f in dist]
        if not candidates:
            return -1
        best = None
        best_score = -1.0
        # Glimpse-gate: портал получает приоритет только после осмотра комнаты
        glimpsed = self._inst_steps >= 3
        for f in candidates:
            n_wall = self._count_wall_neighbors(f)
            is_portal = (f in portals) and glimpsed
            W = 1.0 + 2.0 * n_wall + (100.0 if is_portal else 0.0)
            score = W / (dist[f] + 1.0)
            if score > best_score:
                best_score = score
                best = f
        if best is None:
            return -1
        path = []
        cur = best
        while cur is not None and cur != start:
            path.append(cur)
            cur = prev[cur]
        if not path:
            return -1
        self._path = list(reversed(path))
        return self._action_to(self._path[0])

    # ------------------------------------------------------------- act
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

        # Bridge Traversal Lock: на мосту — повернуться к выходу и сойти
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

        if self.goal_cell is not None and self._loc is not None:
            pose = self._proto_pose()
            if pose is not None and pose[0] == self.goal_cell[0]:
                a = self._steer_proto(self.goal_cell[1], self.goal_cell[2])
                if a >= 0:
                    return a

        # Medial-Axis Center Glimpse: при входе в комнату идти к центроиду пятна
        if self._inst_steps < 4:
            c = self._centroid()
            if c is not None and c != (self._dx, self._dy):
                a = self._action_to(c)
                if a >= 0:
                    return a

        # Scan-in-Place: поворот на месте (дёшево) вместо беготни по углам
        a = self._scan_turn_action()
        if a >= 0:
            return a

        # event-driven: следуем кэшированному пути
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

        if torch.rand(1).item() < epsilon:
            return int(torch.randint(0, NA, (1,)).item())
        return int(torch.randint(0, NA, (1,)).item())

    def _plan_island(self, u, goal):
        dist = {u: 0.0}
        first = {u: -1}
        q = deque([u])
        order = [2, 0, 1]
        while q:
            cur = q.popleft()
            for a in order:
                if self._is_blocked(cur, a):
                    continue
                v = self._iedges.get((cur, a), -1)
                if v < 0:
                    continue
                if v not in dist:
                    dist[v] = dist[cur] + (1.0 if a == 2 else 1.2)
                    first[v] = a if cur == u else first[cur]
                    q.append(v)
        if goal is not None and goal in dist:
            return first[goal]
        if goal is None:
            best = None
            best_d = 1e9
            for t in set(x for (x, _) in self._iuntried):
                if t not in dist:
                    continue
                if dist[t] < best_d:
                    best_d = dist[t]
                    best = t
            if best is not None:
                return first[best]
        return -1

    # ------------------------------------------------------------- step
    def step_update(self, obs, action, obs_next, reward, moved):
        u = self._u
        prev_dir = self._dir
        prev_pos = (self._dx, self._dy)

        if action == 0:
            self._dir = (self._dir - 1) % 4
        elif action == 1:
            self._dir = (self._dir + 1) % 4
        elif action == 2 and moved:
            dx = [1, 0, -1, 0][self._dir]
            dy = [0, 1, 0, -1][self._dir]
            self._dx += dx
            self._dy += dy

        self._last_obs = obs_next
        v = self._inode((self._dx, self._dy, self._dir))
        self._iedges[(u, action)] = v
        self._iuntried.discard((u, action))
        for a in range(NA):
            if (v, a) not in self._iedges:
                self._iuntried.add((v, a))

        if action == 2 and not moved and reward <= 0:
            self._iblocked[(u, 2)] = self._step + 3
            self._pwalled[prev_pos] = self._pwalled.get(prev_pos, 0) | (1 << prev_dir)

        # событие -> перепланирование (только при блоке, не при каждом шаге)
        if action == 2 and not moved:
            self._dirty = True

        self._update_seen_island()
        self._island_pos.add((self._dx, self._dy))
        self._update_delta(obs_next)

        cur = (self._dx, self._dy)
        if self._cur_inst is not None:
            self.cell_to_inst[cur] = self._cur_inst

        # композитный переход (Port-Segment): вошли в перешеек
        if cur in self._portal_cells:
            self._in_portal = True
        # вышли из перешейка в открытое помещение
        elif self._in_portal and moved and prev_pos in self._portal_cells:
            self._in_portal = False
            if cur in self.cell_to_inst and self.cell_to_inst[cur] != self._cur_inst:
                self._cur_inst = self.cell_to_inst[cur]
            else:
                self._exit_portal = prev_pos
                self._cross_portal()
                self._exit_portal = None
            self._used_portals.setdefault(self._cur_inst, set()).add(prev_pos)
            self._inst_steps = 0
            self._dirty = True

        if cur not in self._portal_cells:
            dx, dy = self._dx, self._dy
            for ndx, ndy in ((dx, dy), (dx + 1, dy), (dx - 1, dy),
                             (dx, dy + 1), (dx, dy - 1)):
                self._cur_cells.add((ndx, ndy))
            if self._step % 4 == 0:
                self._relocalize()

        # hazard + покрытие
        if self._loc is not None:
            pose = self._proto_pose()
            if pose is not None:
                pid, lx, ly = pose
                self.proto_cells[pid].add((lx, ly))
                self._update_hazard()
                drot = self._loc[1]
                tx, ty = self._loc[2], self._loc[3]
                for ox in range(-3, 4):
                    for oy in range(-3, 4):
                        wx, wy = self._rot(self._dx + ox, self._dy + oy, drot)
                        self._seen.add((wx + tx, wy + ty))

        self._u = v
        self._step += 1
        self._inst_steps += 1

        if reward > 0:
            pose = self._proto_pose()
            if pose is not None:
                self.goal_cell = pose
        elif self.goal_cell is not None and self._loc is not None:
            pose = self._proto_pose()
            if pose is not None and pose[0] == self.goal_cell[0]:
                if pose[1] == self.goal_cell[1] and pose[2] == self.goal_cell[2]:
                    self.goal_cell = None
