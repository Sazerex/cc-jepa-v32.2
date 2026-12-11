"""CC-JEPA v8.0 — Hierarchical Submap SLAM (без плоской метрической карты v6).

Память — два уровня, без единой глобальной сетки (x, y):

  Уровень 1 — прототипы модулей (комнат) в канонической системе отсчёта:
    клетки, связность, порталы, эмпирический hazard rate λ (Persistence Filter),
    матрица кратчайших путей D_L1 между порталами.

  Уровень 2 — эфемерный граф порталов между экземплярами модулей.

Навигация: goal-seeking (ego-обзор) → Prior-Guided NBV по λ → микро-волна в
прототипе → островной фронт. Локализация детерминированная (4 поворота,
отсечение по противоречию). Без координат, без obs['direction'], без хардкода.
"""

from __future__ import annotations

import sys
import os
from collections import deque

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cc_jepa_bench.bench_minigrid import NA


class V8Agent:
    name = "CC-JEPA-v8.1"

    def __init__(self):
        # --- Уровень 1: прототипы ---
        self.protos = {}          # proto_id -> canonical signature
        self.proto_cells = {}     # proto_id -> set of (lx, ly)
        self.proto_edges = {}     # proto_id -> {(lx,ly) -> set((lx,ly))}
        self.proto_ports = {}     # proto_id -> set of (lx, ly)
        self.proto_hazard = {}    # proto_id -> {(lx,ly) -> lambda}
        self.proto_free = {}      # proto_id -> {(lx,ly) -> free_count}
        self.proto_blocked = {}   # proto_id -> {(lx,ly) -> blocked_count}
        self.proto_state = {}     # proto_id -> {(lx,ly) -> last_state}
        self.proto_switch = {}    # proto_id -> {(lx,ly) -> switch_count}
        self.proto_obs = {}       # proto_id -> {(lx,ly) -> obs_count}
        self.proto_hits = {}      # proto_id -> hits

        # --- Уровень 2: граф порталов (ЭПИЗОДИЧЕСКИЙ — очищается в reset) ---
        self.inst_count = 0
        self.inst_proto = {}      # inst_id -> proto_id
        self.portal_edges = {}    # (inst_id, (lx,ly)) -> other_inst_id (двунаправленно)
        self.visit_count = {}     # inst_id -> счётчик визитов (Tabu)
        self._inst_entry = {}     # inst_id -> (lx, ly) входной портал
        self._open_ports = {}     # inst_id -> set порталов (открыты в эпизоде)
        self._blocked_ports = {}  # inst_id -> set порталов (закрыты в эпизоде)

        # --- остров + одометрия ---
        self._u = None
        self._dx = 0
        self._dy = 0
        self._dir = 0
        self._inodes = {}
        self._iobs = {}
        self._iedges = {}
        self._iuntried = set()
        self._iblocked = {}
        self._pwalled = {}        # (dx,dy) -> 4-битная маска стен
        self._in = 0
        self._inode_coords = {}

        # --- потоковый модуль + локализация ---
        self._cur_cells = set()
        self._was_portal = False
        self._loc = None          # (pid, drot, tx, ty) лучший трансформ
        self._hyps = []           # пул гипотез [(pid, drot, tx, ty)] (MHT)
        self._cur_inst = None
        self._prev_inst = None
        self._episode_visits = set()
        self._blocked_ports = set()  # слоты порталов, закрытые в этом эпизоде
        self._exit_portal = None
        self._dirty = True        # событие -> перепланировать
        self._path = []           # кэш плана (список позиций)

        # --- эпизод ---
        self._step = 0
        self._last_obs = None
        self._goal_island = None
        self._seen = set()        # покрытые окном 7x7 позиции (в кадре прототипа)
        self.goal_cell = None     # (pid, lx, ly) цель в кадре прототипа (персистентна)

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
        self._cur_cells = set()
        self._was_portal = False
        self._loc = None
        self._hyps = []
        # ЭПИЗОДИЧЕСКИЙ L2 — очищается (конфигурация порталов уникальна на эпизод)
        self.inst_count = 0
        self.inst_proto = {}
        self.portal_edges = {}
        self.visit_count = {}
        self._inst_entry = {}
        self._open_ports = {}
        self._blocked_ports = {}
        self._cur_inst = None
        self._prev_inst = None
        self._episode_visits = set()
        self._exit_portal = None
        self._dirty = True
        self._path = []
        self._step = 0
        self._last_obs = None
        self._goal_island = None
        self._seen = set()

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

    # ------------------------------------------------------------- prototypes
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
        """Overlap-матчинг (Corner/Anchor Hashing) по СТАБИЛЬНЫМ ячейкам (λ<0.35).
        Возвращает (pid, drot, tx, ty)."""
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
        self.proto_edges[pid] = {}
        self.proto_ports[pid] = set()
        self.proto_hazard[pid] = {}
        self.proto_free[pid] = {}
        self.proto_blocked[pid] = {}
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

    def _match_all(self, positions):
        """Пул гипотез MHT: по одной на (pid, drot), отсортированы по overlap."""
        M = set(positions)
        if not M:
            return []
        best_per_rot = {}
        for pid, P in self.proto_cells.items():
            stable_P = {c for c in P if self.proto_hazard[pid].get(c, 0.25) < 0.35}
            for r in range(4):
                Mr = {self._rot(dx, dy, r) for (dx, dy) in M}
                ax, ay = min(Mr)
                best_ov = 0
                best_xy = (0, 0)
                for p in stable_P:
                    tx = p[0] - ax
                    ty = p[1] - ay
                    Mt = {(x + tx, y + ty) for (x, y) in Mr}
                    ov = len(Mt & stable_P)
                    if ov > best_ov:
                        best_ov = ov
                        best_xy = (tx, ty)
                if best_ov >= 3:
                    key = (pid, r)
                    if key not in best_per_rot or best_per_rot[key][4] < best_ov:
                        best_per_rot[key] = (pid, r, best_xy[0], best_xy[1], best_ov)
        return sorted(best_per_rot.values(), key=lambda h: -h[4])

    def _falsify(self):
        """Falsification Gate: удалить гипотезы, противоречащие стабильным ячейкам."""
        if len(self._hyps) <= 1:
            return
        new_hyps = []
        for h in self._hyps:
            pid, drot, tx, ty = h
            ok = True
            for (dx, dy), w in self._pwalled.items():
                lx, ly = self._rot(dx, dy, drot)
                lx, ly = lx + tx, ly + ty
                st = self.proto_state[pid].get((lx, ly), 0)
                lam = self.proto_hazard[pid].get((lx, ly), 0.25)
                if lam < 0.35 and st == 0 and w != 0:
                    ok = False
                    break
            if ok:
                new_hyps.append(h)
        self._hyps = new_hyps

    def _relocalize(self):
        """Стартовый матчинг: построить пул гипотез MHT."""
        if len(self._cur_cells) < 4:
            return
        hs = self._match_all(self._cur_cells)
        if hs:
            self._hyps = [h[:4] for h in hs]
            self._loc = hs[0][:4]
            if self._cur_inst is None:
                self._cur_inst = self.inst_count
                self.inst_count += 1
                self.inst_proto[self._cur_inst] = hs[0][0]
                self.visit_count[self._cur_inst] = 0
                self._open_ports[self._cur_inst] = set()
                self._blocked_ports[self._cur_inst] = set()

    def _cross_portal(self):
        """Замкнуть/создать экземпляр L2 при выходе из портала (L2 loop closure)."""
        if self._exit_portal is None or self._cur_inst is None:
            return
        key = (self._cur_inst, self._exit_portal)
        if key in self.portal_edges:
            self._cur_inst = self.portal_edges[key]  # замыкание цикла
        else:
            new_inst = self.inst_count
            self.inst_count += 1
            self.inst_proto[new_inst] = self._loc[0] if self._loc else 0
            self.portal_edges[key] = new_inst
            self.portal_edges[(new_inst, self._exit_portal)] = self._cur_inst
            self.visit_count[new_inst] = 0
            self._open_ports[new_inst] = set()
            self._blocked_ports[new_inst] = set()
            self._cur_inst = new_inst
        self.visit_count[self._cur_inst] = self.visit_count.get(self._cur_inst, 0) + 1

    def _prune_portals(self, obs):
        """Zero-Step Portal Pruning: спроецировать окно 7x7 в L1, пометить порталы."""
        if self._loc is None or self._cur_inst is None:
            return
        pid, drot, tx, ty = self._loc
        pose = self._proto_pose()
        if pose is None:
            return
        _, lx, ly = pose
        ldir = (self._dir + drot) % 4
        wall = self._wall_mask(obs).reshape(7, 7)
        open_p = self._open_ports.setdefault(self._cur_inst, set())
        blocked_p = self._blocked_ports.setdefault(self._cur_inst, set())
        fdx, fdy = [(1, 0), (0, 1), (-1, 0), (0, -1)][ldir]
        rdx, rdy = [(0, 1), (-1, 0), (0, -1), (1, 0)][ldir]
        for p in self.proto_ports[pid]:
            px, py = p
            odx = px - lx
            ody = py - ly
            forward = odx * fdx + ody * fdy
            lateral = odx * rdx + ody * rdy
            j = 6 - forward
            i = 3 + lateral
            if 0 <= i < 7 and 0 <= j < 7:
                if bool(wall[i, j]):
                    blocked_p.add(p)
                    open_p.discard(p)
                else:
                    open_p.add(p)
                    blocked_p.discard(p)

    def _proto_pose(self):
        if self._loc is None:
            return None
        pid, drot, tx, ty = self._loc
        lx, ly = self._rot(self._dx, self._dy, drot)
        lx, ly = lx + tx, ly + ty
        return pid, lx, ly

    # ------------------------------------------------------------- hazard / D_L1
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

    def _compute_D(self, pid):
        ports = list(self.proto_ports[pid])
        edges = self.proto_edges[pid]
        D = {}
        for pa in ports:
            dist = {pa: 0.0}
            q = deque([pa])
            while q:
                cur = q.popleft()
                for nb in edges.get(cur, ()):
                    if nb not in dist:
                        dist[nb] = dist[cur] + 1.0
                        q.append(nb)
            for pb in ports:
                if pb in dist:
                    D[(pa, pb)] = dist[pb]
        return D

    # ------------------------------------------------------------- NBV (Frontier-Seeded Wave)
    def _build_plan_graph(self):
        """G_plan = G_island ∪ T(G_L1) в кадре острова."""
        adj = {}
        for (dx, dy, d), iid in self._inodes.items():
            adj.setdefault((dx, dy), set())
            for a in range(NA):
                v = self._iedges.get((iid, a), -1)
                if v >= 0 and a == 2:
                    vc = self._inode_coords.get(v)
                    if vc is not None:
                        adj[(dx, dy)].add((vc[0], vc[1]))
                        adj.setdefault((vc[0], vc[1]), set()).add((dx, dy))
        if self._loc is not None and len(self._hyps) == 1:
            # Model-Based Rollout разрешён только при уникальной локализации (|H|==1)
            pid, drot, tx, ty = self._loc
            virtual = []
            for (lx, ly) in self.proto_cells[pid]:
                if self.proto_state[pid].get((lx, ly), 0) == 1:
                    continue
                px = lx - tx
                py = ly - ty
                dx, dy = self._rot(px, py, (-drot) % 4)
                if (dx, dy) not in adj:
                    virtual.append((dx, dy))
            for key in virtual:
                adj[key] = set()
            for key in virtual:
                for ndx, ndy in ((key[0] + 1, key[1]), (key[0] - 1, key[1]),
                                 (key[0], key[1] + 1), (key[0], key[1] - 1)):
                    if (ndx, ndy) in adj:
                        adj[key].add((ndx, ndy))
                        adj[(ndx, ndy)].add(key)
        return adj

    def _saturated(self):
        if self._loc is None:
            return False
        pid = self._loc[0]
        total = len(self.proto_cells[pid])
        if total == 0:
            return False
        seen = sum(1 for c in self.proto_cells[pid] if c in self._seen)
        return seen / total >= 0.75

    def _frontier_weight(self, f, adj):
        unseen_neighbors = 0
        for ndx, ndy in ((f[0] + 1, f[1]), (f[0] - 1, f[1]),
                         (f[0], f[1] + 1), (f[0], f[1] - 1)):
            if (ndx, ndy) not in adj:
                unseen_neighbors += 1
        lam = 0.25
        is_portal = False
        if self._loc is not None:
            pid = self._loc[0]
            lam = self.proto_hazard[pid].get(f, 0.25)
            is_portal = f in self.proto_ports[pid]
        if self._saturated():
            unseen_neighbors = 0.0
        return unseen_neighbors + 3.0 * lam + (100.0 if is_portal else 0.0)

    def _nbv_action(self):
        adj = self._build_plan_graph()
        if self._u is None:
            return -1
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
        frontiers = set()
        for p in adj:
            for ndx, ndy in ((p[0] + 1, p[1]), (p[0] - 1, p[1]),
                             (p[0], p[1] + 1), (p[0], p[1] - 1)):
                if (ndx, ndy) not in adj:
                    frontiers.add(p)
                    break
            if self._loc is not None:
                pid = self._loc[0]
                if p in self.proto_ports[pid] and self.proto_hazard[pid].get(p, 0.25) > 0.35:
                    if p not in self._blocked_ports.get(self._cur_inst, set()):
                        frontiers.add(p)
        if not frontiers:
            return self._portal_action(self._loc[0]) if self._loc else -1
        best = None
        best_score = -1.0
        for f in frontiers:
            if f not in dist:
                continue
            W = self._frontier_weight(f, adj)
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

    def _portal_action(self, pid):
        """Макро-волна по L2: к открытому порталу, ведущему к наименее посещённому."""
        pose = self._proto_pose()
        if pose is None or self._cur_inst is None:
            return -1
        _, lx, ly = pose
        blocked = self._blocked_ports.get(self._cur_inst, set())
        open_p = self._open_ports.get(self._cur_inst, set()) - blocked
        if not open_p:
            open_p = {p for p in self.proto_ports[pid] if p not in blocked}
        if not open_p:
            return -1
        best_p = None
        best_visits = 1e9
        for p in open_p:
            nxt = self.portal_edges.get((self._cur_inst, p))
            v = self.visit_count.get(nxt, 0) if nxt is not None else 0
            if v < best_visits:
                best_visits = v
                best_p = p
        if best_p is None:
            best_p = min(open_p, key=lambda p: abs(p[0] - lx) + abs(p[1] - ly))
        return self._steer_toward(best_p)

    def _steer_toward(self, cell):
        pose = self._proto_pose()
        if pose is None:
            return -1
        _, lx, ly = pose
        ddx = cell[0] - lx
        ddy = cell[1] - ly
        if abs(ddx) >= abs(ddy):
            tgt = 0 if ddx > 0 else 2
        else:
            tgt = 1 if ddy > 0 else 3
        rel = (tgt - self._dir) % 4
        if rel == 0:
            return 2
        if rel == 1:
            return 1
        if rel == 3:
            return 0
        return 0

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

        if self.goal_cell is not None:
            pose = self._proto_pose()
            if pose is not None and pose[0] == self.goal_cell[0]:
                a = self._steer_toward(self.goal_cell[1:])
                if a >= 0:
                    return a

        # event-driven: следуем кэшированному плану, перепланируем только по событию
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
            a = self._nbv_action()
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

        # события -> перепланирование
        if moved or (action == 2 and not moved):
            self._dirty = True

        # детекция портала (геометрическая) + потоковая сегментация модуля
        is_portal = self._is_portal_obs(obs_next)
        if is_portal:
            if self._loc is not None:
                pose = self._proto_pose()
                if pose is not None:
                    self.proto_ports[pose[0]].add((pose[1], pose[2]))
            if not self._was_portal:
                self._finalize_module()
                pose = self._proto_pose()
                if pose is not None and self._cur_inst is not None:
                    self._exit_portal = (pose[1], pose[2])
        elif self._was_portal and self._exit_portal is not None:
            self._cross_portal()
            self._exit_portal = None
        if not is_portal:
            dx, dy = self._dx, self._dy
            for ndx, ndy in ((dx, dy), (dx + 1, dy), (dx - 1, dy),
                             (dx, dy + 1), (dx, dy - 1)):
                self._cur_cells.add((ndx, ndy))
            if self._step % 4 == 0:
                self._relocalize()
                self._falsify()
        self._was_portal = is_portal

        # Zero-Step Portal Pruning: спроецировать окно 7x7 в L1 и пометить порталы
        if self._loc is not None and self._cur_inst is not None:
            self._prune_portals(obs_next)

        # hazard + покрытие (если локализованы)
        if self._loc is not None:
            pose = self._proto_pose()
            if pose is not None:
                pid, lx, ly = pose
                self.proto_cells[pid].add((lx, ly))
                self._update_hazard()
                # покрытие окном 7x7 в кадре прототипа
                drot = self._loc[1]
                tx, ty = self._loc[2], self._loc[3]
                for ox in range(-3, 4):
                    for oy in range(-3, 4):
                        wx, wy = self._rot(self._dx + ox, self._dy + oy, drot)
                        self._seen.add((wx + tx, wy + ty))

        self._u = v
        self._step += 1

        if reward > 0:
            self._goal_island = v
            pose = self._proto_pose()
            if pose is not None:
                self.goal_cell = pose
        elif self.goal_cell is not None:
            # Goal Invalidation on Visit: встали на запомненную цель без награды
            pose = self._proto_pose()
            if pose is not None and pose[0] == self.goal_cell[0]:
                if pose[1] == self.goal_cell[1] and pose[2] == self.goal_cell[2]:
                    self.goal_cell = None
