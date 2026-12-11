"""CC-JEPA v6.0 — MHT + Falsification + Active Disambiguation.

Исправления относительно v5.1 / v6.0_canonical (bench_minigrid.MiniGridNotch):

1. Разделены ОСТРОВНАЯ цель `_goal_island` (эпизодная, чистится в reset) и
   ГЛОБАЛЬНАЯ цель `goal_gid` / `_canonical_goal` (персистентная). Устранён
   баг «висячего id»: раньше step_update писал островной id в goal_gid, и после
   reset() этот id указывал на чужой узел следующего эпизода (осцилляция).

2. Инкрементальный мердж: после локализации новые островные узлы до-писываются
   в глобальную карту (_sync_global), глобальная волна остаётся валидной.

3. MHT вместо read-only паузы: список взвешенных гипотез _hyps, фальсификация
   по расхождению маски стен (_falsify), активная дисамбигуация
   (_pick_discriminating) — идти туда, где предсказания гипотез расходятся.

4. Двухуровневая сигнатура: узел-цель кодируется полным obs (зелёная клетка —
   уникальный якорь, ломает D4-симметрию пустой комнаты), прочие узлы — маской
   стен + канонической закрытой маской (робастно к сдвигу дверей/цели в
   FourRooms).

5. Детекция нестационарности: если агент пришёл в «запомненную» цель и не
   получил награду, память о цели сбрасывается.
"""

from __future__ import annotations

import sys
import os
from collections import deque

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cc_jepa_bench.bench_minigrid import DEV, NA


class V6Agent:
    name = "CC-JEPA-v6.0-MHT"

    def __init__(self, tau_merge=0.99):
        # --- глобальный граф (персистентный) ---
        self.gnodes = {}          # (gx,gy,gdir) -> gid
        self.gobs = {}            # gid -> obs
        self.gedges = {}          # (gid,a) -> gid
        self.guntried = set()     # (gid,a)
        self.gn = 0
        self.gidx = {}            # key -> [gid]
        self.gidx_count = {}      # key -> count
        self.gcoord = {}          # gid -> (gx,gy,gdir)
        self.gkey = {}            # gid -> node key
        self.ghits = {}           # gid -> подтверждения (hits)
        self.gmisses = {}         # gid -> противоречия (misses)
        self.goal_gid = None      # ГЛОБАЛЬНАЯ цель (персистентная)
        self._canonical_goal = None

        # --- остров + одометрия (эпизодные) ---
        self._u = None
        self._dx = 0
        self._dy = 0
        self._dir = 0
        self._inodes = {}         # (dx,dy,dir) -> iid
        self._iobs = {}           # iid -> obs
        self._iedges = {}         # (iid,a) -> iid
        self._iuntried = set()    # (iid,a)
        self._iblocked = {}       # (iid,a) -> step_until
        self._pwalled = {}        # (dx,dy) -> 4-битная маска стен
        self._in = 0
        self._inode_coords = {}   # iid -> (dx,dy,dir)

        # --- локализация / MHT ---
        self._localized = False
        self._loc = (0, 0, 0)     # (drot, ox, oy)
        self._hyps = []           # [(drot,ox,oy,score)]

        self._step = 0
        self._last_obs = None
        self._goal_island = None  # ОСТРОВНАЯ цель текущего эпизода

    # ------------------------------------------------------------------ reset
    def reset(self):
        self._u = None
        self._dx = 0
        self._dy = 0
        self._dir = 0
        self._inodes = {}
        self._iobs = {}
        self._iedges = {}
        self._iuntried = set()
        self._iblocked = {}
        self._pwalled = {}
        self._in = 0
        self._inode_coords = {}
        self._localized = False
        self._loc = (0, 0, 0)
        self._hyps = []
        self._step = 0
        self._last_obs = None
        self._goal_island = None

    # -------------------------------------------------------------- helpers
    def _hash_obs(self, obs):
        return obs.cpu().numpy().tobytes()

    def _wall_mask(self, obs):
        a = obs.reshape(49, 3)
        obj = (a[:, 0] * 10.0).round().long()
        return obj == 2

    def _wall_bytes(self, obs):
        return self._wall_mask(obs).cpu().numpy().tobytes()

    def _wall_diff(self, obs_a, obs_b):
        return int((self._wall_mask(obs_a) != self._wall_mask(obs_b)).sum().item())

    def _canon_mask(self, mask):
        best = mask
        for k in range(1, 4):
            rot = ((mask >> k) | (mask << (4 - k))) & 0xF
            best = min(best, rot)
        return best

    def _pos_walls(self, iid):
        dx, dy, _ = self._inode_coords.get(iid, (None, None, None))
        if dx is None:
            return 0
        return self._pwalled.get((dx, dy), 0)

    def _node_key(self, iid):
        # узел-цель — уникальный полный obs; прочие — маска стен + канон. маска
        if iid == self._goal_island:
            return ("g", self._hash_obs(self._iobs[iid]))
        return ("w", self._wall_bytes(self._iobs[iid]),
                self._canon_mask(self._pos_walls(iid)))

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

    def _rot(self, dx, dy, drot):
        if drot == 0:
            return dx, dy
        if drot == 1:
            return -dy, dx
        if drot == 2:
            return -dx, -dy
        return dy, -dx

    def _map(self, dx, dy, rel_dir, h):
        drot, ox, oy = h[0], h[1], h[2]
        gx, gy = self._rot(dx, dy, drot)
        gx, gy = gx + ox, gy + oy
        return gx, gy, (rel_dir + drot) % 4

    def _cur_gid(self):
        if self._u is None:
            return None
        c = self._inode_coords.get(self._u)
        if c is None:
            return None
        gx, gy, gdir = self._map(c[0], c[1], c[2], self._loc)
        return self.gnodes.get((gx, gy, gdir))

    # ------------------------------------------------------------- indexing
    def _add_global(self, iid, drot, ox, oy):
        """Спроецировать островной узел в глобальную ячейку.

        Правило Spatial Overwrite: если ячейка (gx,gy,gdir) уже занята — не
        создавать дубликат, а обновить существующий узел. При совпадении ключа
        начисляем hits, при расхождении — misses; при misses > hits узел
        считается динамическим и перезаписывается новым наблюдением.
        """
        dx, dy, rel_dir = self._inode_coords[iid]
        gx, gy = self._rot(dx, dy, drot)
        gx, gy = gx + ox, gy + oy
        gdir = (rel_dir + drot) % 4
        key = (gx, gy, gdir)
        nk = self._node_key(iid)
        if key in self.gnodes:
            gid = self.gnodes[key]
            if self.gkey.get(gid) == nk:
                self.ghits[gid] = self.ghits.get(gid, 0) + 1
            else:
                self.gmisses[gid] = self.gmisses.get(gid, 0) + 1
                if self.gmisses[gid] > self.ghits.get(gid, 0):
                    self._overwrite_node(gid, iid, nk)
            return gid
        gid = self.gn
        self.gn += 1
        self.gnodes[key] = gid
        self.gobs[gid] = self._iobs[iid].clone()
        self.gcoord[gid] = key
        self.gkey[gid] = nk
        self.gidx.setdefault(nk, []).append(gid)
        self.gidx_count[nk] = self.gidx_count.get(nk, 0) + 1
        self.ghits[gid] = 1
        self.gmisses[gid] = 0
        return gid

    def _overwrite_node(self, gid, iid, nk):
        """Локально перезаписать динамический узел новым наблюдением."""
        old_nk = self.gkey.get(gid)
        if old_nk is not None:
            lst = self.gidx.get(old_nk)
            if lst and gid in lst:
                lst.remove(gid)
        self.gobs[gid] = self._iobs[iid].clone()
        self.gkey[gid] = nk
        self.gidx.setdefault(nk, []).append(gid)
        self.gidx_count[nk] = self.gidx_count.get(nk, 0) + 1
        self.ghits[gid] = 1
        self.gmisses[gid] = 0

    def merge(self, drot, ox, oy):
        goal_island = None
        for (dx, dy, rel_dir), iid in self._inodes.items():
            gid = self._add_global(iid, drot, ox, oy)
            if iid == self._goal_island:
                goal_island = gid
            for a in range(NA):
                v = self._iedges.get((iid, a), -1)
                if v >= 0:
                    for (vx, vy, vd), vid in self._inodes.items():
                        if vid == v:
                            gv = self._add_global(vid, drot, ox, oy)
                            self.gedges[(gid, a)] = gv
                            self.guntried.discard((gid, a))
                            break
                else:
                    self.guntried.add((gid, a))
        if goal_island is not None:
            self.goal_gid = goal_island
            if self._canonical_goal is None:
                self._canonical_goal = goal_island

    def _commit(self, h):
        drot, ox, oy = h[0], h[1], h[2]
        self.merge(drot, ox, oy)
        self._localized = True
        self._loc = (drot, ox, oy)
        self._hyps = []

    def _reset_map(self):
        self.gnodes = {}
        self.gobs = {}
        self.gedges = {}
        self.guntried = set()
        self.gn = 0
        self.gidx = {}
        self.gidx_count = {}
        self.gcoord = {}
        self.gkey = {}
        self.ghits = {}
        self.gmisses = {}
        self.goal_gid = None
        self._canonical_goal = None
        self._localized = False
        self._loc = (0, 0, 0)
        self._hyps = []

    def _sync_global(self, u, action, v):
        drot, ox, oy = self._loc
        gu = self._add_global(u, drot, ox, oy)
        gv = self._add_global(v, drot, ox, oy)
        self.gedges[(gu, action)] = gv
        self.guntried.discard((gu, action))
        for a in range(NA):
            if (gv, a) not in self.gedges:
                self.guntried.add((gv, a))

    # ------------------------------------------------------------- stitching
    INLIER_RATIO = 0.80
    MIN_INLIERS = 4

    def _stitch_scored(self):
        if not self.gnodes:
            return [(0, 0, 0, 1e9)]
        nodes = list(self._inodes.items())
        # кэш ключей и поворотов (избегаем O(N*K) GPU->CPU синхронизаций)
        nk_cache = {}
        rot_cache = {}
        for (dx, dy, rel_dir), iid in nodes:
            nk_cache[iid] = self._node_key(iid)
            for drot in range(4):
                rot_cache[(drot, iid)] = self._rot(dx, dy, drot)
        # 1) перечислить кандидатов (drot, ox, oy) по совпадающим WL-ключам
        cand = {}
        for (dx, dy, rel_dir), iid in nodes:
            nk = nk_cache[iid]
            if self.gidx_count.get(nk, 0) > 10:
                continue
            for gid in self.gidx.get(nk, []):
                ggx, ggy, gd = self.gcoord[gid]
                for drot in range(4):
                    gx0, gy0 = rot_cache[(drot, iid)]
                    gdir = (rel_dir + drot) % 4
                    if gd == gdir:
                        ox, oy = ggx - gx0, ggy - gy0
                        cand[(drot, ox, oy)] = cand.get((drot, ox, oy), 0) + 1
        if not cand:
            return []
        # 2) мягкий консенсус: Inlier Ratio = inliers / overlap >= 0.80
        #    локализация опирается только на СТАТИЧЕСКИЙ каркас (hits >= misses);
        #    динамические узлы (двери) исключаются из якоря.
        scored = []
        for (drot, ox, oy) in cand:
            overlap = 0
            inliers = 0
            for (dx, dy, rel_dir), iid in nodes:
                gx0, gy0 = rot_cache[(drot, iid)]
                gx, gy = gx0 + ox, gy0 + oy
                gdir = (rel_dir + drot) % 4
                gid = self.gnodes.get((gx, gy, gdir))
                if gid is None:
                    continue
                if self.ghits.get(gid, 0) < self.gmisses.get(gid, 0):
                    continue
                overlap += 1
                if nk_cache[iid] == self.gkey.get(gid):
                    inliers += 1
            if overlap >= self.MIN_INLIERS and inliers >= self.MIN_INLIERS:
                ratio = inliers / overlap
                if ratio >= self.INLIER_RATIO:
                    scored.append((drot, ox, oy, inliers, ratio, overlap))
        if not scored:
            return []
        # предпочитать гипотезу с максимальным перекрытием (reuse существующей
        # карты) — это фиксирует канонический фрейм и не даёт дрейфовать смещению
        scored.sort(key=lambda h: (-h[5], -h[4], -h[3]))
        return [(h[0], h[1], h[2], h[3]) for h in scored]

    def stitch(self):
        return [h[:3] for h in self._stitch_scored()]

    # ------------------------------------------------------------- falsify
    def _falsify(self):
        u = self._u
        if u is None or not self._hyps:
            return
        c = self._inode_coords.get(u)
        if c is None:
            return
        dx, dy, rel_dir = c
        alive = []
        for h in self._hyps:
            gx, gy, gdir = self._map(dx, dy, rel_dir, h)
            gid = self.gnodes.get((gx, gy, gdir))
            if gid is None:
                alive.append(h)
                continue
            if self._wall_diff(self._iobs[u], self.gobs[gid]) > 2:
                continue
            alive.append(h)
        self._hyps = alive

    # ------------------------------------------------- active disambiguation
    def _divergence(self, iid, a):
        c = self._inode_coords.get(iid)
        if c is None:
            return 0
        dx, dy, rel_dir = c
        ndx, ndy, ndir = dx, dy, rel_dir
        if a == 0:
            ndir = (ndir - 1) % 4
        elif a == 1:
            ndir = (ndir + 1) % 4
        else:
            ndx += [1, 0, -1, 0][ndir]
            ndy += [0, 1, 0, -1][ndir]
        preds = set()
        for h in self._hyps:
            gx, gy, gdir = self._map(ndx, ndy, ndir, h)
            gid = self.gnodes.get((gx, gy, gdir))
            if gid is None:
                preds.add(("?", h[0], h[1], h[2]))
            else:
                preds.add(("k", self._wall_bytes(self.gobs[gid])))
        return len(preds)

    def _pick_discriminating(self):
        u = self._u
        if u is None:
            return -1
        dist = {u: 0.0}
        first = {u: -1}
        q = deque([u])
        order = [2, 0, 1]
        visited = {u}
        best_a = -1
        best_div = -1
        best_dist = 1e9
        while q:
            cur = q.popleft()
            for a in order:
                if self._is_blocked(cur, a):
                    continue
                v = self._iedges.get((cur, a), -1)
                if v < 0:
                    if (cur, a) in self._iuntried:
                        div = self._divergence(cur, a)
                        if div > best_div or (div == best_div and dist[cur] < best_dist):
                            best_div = div
                            best_dist = dist[cur]
                            best_a = a if cur == u else first[cur]
                    continue
                if v not in visited:
                    visited.add(v)
                    dist[v] = dist[cur] + (1.0 if a == 2 else 1.2)
                    first[v] = a if cur == u else first[cur]
                    q.append(v)
        return best_a

    # ------------------------------------------------------------- planning
    def _plan_global(self, gid, goal):
        dist = {gid: 0.0}
        first = {gid: -1}
        q = deque([gid])
        order = [2, 0, 1]
        while q:
            cur = q.popleft()
            for a in order:
                v = self.gedges.get((cur, a), -1)
                if v < 0:
                    continue
                if v not in dist:
                    dist[v] = dist[cur] + (1.0 if a == 2 else 1.2)
                    first[v] = a if cur == gid else first[cur]
                    q.append(v)
        if goal is not None and goal in dist:
            return first[goal]
        if goal is None:
            best = None
            best_d = 1e9
            for t in set(x for (x, _) in self.guntried):
                if t in dist and dist[t] < best_d:
                    best_d = dist[t]
                    best = t
            if best is not None:
                return first[best]
        return -1

    def _plan(self, u, goal):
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

    # ---------------------------------------------------------------- loop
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

        if not self._localized and self._step > 0 and self._step % 8 == 0:
            self._hyps = self._stitch_scored()
            if len(self._hyps) == 1:
                self._commit(self._hyps[0])

        if self._localized:
            gid = self._cur_gid()
            if gid is None:
                gid = self._add_global(u, self._loc[0], self._loc[1], self._loc[2])
            ggoal = self._canonical_goal if self._canonical_goal is not None else self.goal_gid
            if ggoal is not None:
                a = self._plan_global(gid, ggoal)
                if a >= 0:
                    return a
            a = self._plan_global(gid, None)
            if a >= 0:
                return a
        elif self._hyps:
            a = self._pick_discriminating()
            if a >= 0:
                return a
            a = self._plan(u, None)
            if a >= 0:
                return a
        else:
            a = self._plan(u, None)
            if a >= 0:
                return a

        if torch.rand(1).item() < epsilon:
            return int(torch.randint(0, NA, (1,)).item())
        return int(torch.randint(0, NA, (1,)).item())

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

        self._u = v
        self._step += 1

        if self._localized:
            self._sync_global(u, action, v)

        if self._hyps:
            self._falsify()
            if len(self._hyps) == 1:
                self._commit(self._hyps[0])
            elif len(self._hyps) == 0:
                self._hyps = self._stitch_scored()

        if reward > 0:
            self._goal_island = v
            if self._localized:
                gid = self._cur_gid()
                if gid is not None:
                    self.goal_gid = gid
                    if self._canonical_goal is None:
                        self._canonical_goal = gid

        # Goal Invalidation on Visit (единый механизм, без привязки к карте):
        # запомненная цель — это гипотеза. Как только агент физически встал на
        # глобальную позицию этой цели и не получил награду — гипотеза
        # опровергнута: метка сбрасывается немедленно, волна переключается на
        # систематический обход неисследованных областей текущего эпизода.
        if self._localized and self.goal_gid in self.gcoord and reward <= 0:
            gid = self._cur_gid()
            if gid is not None and gid in self.gcoord:
                gx, gy, _ = self.gcoord[self.goal_gid]
                cx, cy, _ = self.gcoord[gid]
                if cx == gx and cy == gy:
                    self.goal_gid = None
                    self._canonical_goal = None

    def on_shift(self):
        self.gedges = {}
        self.guntried = set()
        self.goal_gid = None
        self._canonical_goal = None
        self._u = None
