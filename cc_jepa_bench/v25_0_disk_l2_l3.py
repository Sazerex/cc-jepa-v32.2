"""CC-JEPA v25.0 — Disk-Backed L2/L3: дисковое масштабирование фрактальной иерархии.

Хранение макроузлов L1/L2/L3, 3-канальных рёбер (requires/triggers/blocks),
L3-принципов, Belief-проекций и мультимодальных прототипов в встроенном sqlite3
(WAL + B-tree индексы) — строго без внешних БД и без загрузки всего графа в RAM.

LRU-кэш горячих подграфов (ограниченный) + on-demand paging редких окрестностей.
Волна (lambda_backpropagate), reachable и WaveAdvisor.rollout работают поверх
дискового графа с max_depth и выборкой только релевантных окрестностей (нет
`SELECT *`).

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v25_0_disk_l2_l3.py
"""

from __future__ import annotations

import os
import sqlite3
import sys
import time
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v19_1_self_learning_parser import stem_word

CAUSAL_CHANNELS = ("requires", "triggers", "blocks")


class DiskBackedHierarchy:
    """Персистентная иерархия L1/L2/L3 на sqlite3 (WAL) с LRU-кэшем."""

    def __init__(self, path, lru_max=20000):
        self.path = path
        self.lru_max = lru_max
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA cache_size=-16000")   # 16 МБ page-cache
        self._create_tables()
        self.lru = OrderedDict()
        self.stats = {"reads": 0, "cache_hits": 0}

    def _create_tables(self):
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS nodes(
            id INTEGER PRIMARY KEY, name TEXT UNIQUE, stem TEXT, level INTEGER DEFAULT 1);
        CREATE INDEX IF NOT EXISTS idx_nodes_name ON nodes(name);
        CREATE INDEX IF NOT EXISTS idx_nodes_stem ON nodes(stem);
        CREATE TABLE IF NOT EXISTS edges(
            src INTEGER, channel TEXT, dst INTEGER);
        CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src);
        CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst);
        CREATE INDEX IF NOT EXISTS idx_edges_ch ON edges(channel);
        CREATE TABLE IF NOT EXISTS beliefs(
            agent TEXT, epi TEXT, x TEXT, channel TEXT, y TEXT);
        CREATE TABLE IF NOT EXISTS prototypes(
            node INTEGER, modality TEXT, proto_key TEXT);
        """)
        self.conn.commit()

    # ---------------------------------------------------------------- запись
    def _node_id(self, name):
        stem = stem_word(name) or name
        row = self.conn.execute("SELECT id FROM nodes WHERE name=?", (name,)).fetchone()
        if row:
            return row[0]
        cur = self.conn.execute(
            "INSERT INTO nodes(name, stem, level) VALUES(?,?,1)", (name, stem))
        self.conn.commit()
        return cur.lastrowid

    def add_edge(self, x, c, y):
        sx = self._node_id(x)
        sy = self._node_id(y)
        self.conn.execute("INSERT INTO edges VALUES(?,?,?)", (sx, c, sy))
        self.lru.pop(("out", sx), None)
        self.lru.pop(("in", sy), None)

    def add_belief(self, agent, epi, x, c, y):
        self.conn.execute("INSERT INTO beliefs VALUES(?,?,?,?,?)", (agent, epi, x, c, y))

    def add_prototype(self, node, modality, proto_key):
        self.conn.execute("INSERT INTO prototypes VALUES(?,?,?)",
                          (self._node_id(node), modality, proto_key))

    def bulk_load(self, n_nodes, edges, batch=20000):
        """Потоковая массовая загрузка (стресс-тест): явные id 0..n_nodes-1."""
        for i in range(0, n_nodes, batch):
            rows = [(j, f"n{j}", f"n{j}", 1) for j in range(i, min(i + batch, n_nodes))]
            self.conn.executemany(
                "INSERT OR IGNORE INTO nodes(id, name, stem, level) VALUES(?,?,?,?)", rows)
            self.conn.commit()
        for i in range(0, len(edges), batch):
            self.conn.executemany("INSERT INTO edges VALUES(?,?,?)", edges[i:i + batch])
            self.conn.commit()

    def commit(self):
        self.conn.commit()

    # ---------------------------------------------------------------- чтение (LRU)
    def out_neighbors(self, node_id):
        key = ("out", node_id)
        if key in self.lru:
            self.lru.move_to_end(key)
            self.stats["cache_hits"] += 1
            return self.lru[key]
        self.stats["reads"] += 1
        rows = self.conn.execute(
            "SELECT channel, dst FROM edges WHERE src=?", (node_id,)).fetchall()
        self._lru_put(key, rows)
        return rows

    def in_neighbors(self, node_id):
        key = ("in", node_id)
        if key in self.lru:
            self.lru.move_to_end(key)
            self.stats["cache_hits"] += 1
            return self.lru[key]
        self.stats["reads"] += 1
        rows = self.conn.execute(
            "SELECT channel, src FROM edges WHERE dst=?", (node_id,)).fetchall()
        self._lru_put(key, rows)
        return rows

    def _lru_put(self, key, val):
        self.lru[key] = val
        self.lru.move_to_end(key)
        if len(self.lru) > self.lru_max:
            self.lru.popitem(last=False)

    # ---------------------------------------------------------------- волна поверх диска
    def reachable(self, src, dst, max_depth=3):
        """BFS по исходящим рёбрам с подгрузкой окрестностей с диска (no SELECT *)."""
        s = self._node_id(src)
        d = self._node_id(dst)
        frontier, seen = {s}, {s}
        for _ in range(max_depth):
            nxt = set()
            for u in frontier:
                for _ch, v in self.out_neighbors(u):
                    if v == d:
                        return True
                    if v not in seen:
                        seen.add(v)
                        nxt.add(v)
            frontier = nxt
            if not frontier:
                break
        return False

    def backward_neighbors(self, node_id):
        """Обратная каузальная смежность: triggers y->x, requires x->y."""
        res = [s for ch, s in self.in_neighbors(node_id) if ch == "triggers"]
        res += [d for ch, d in self.out_neighbors(node_id) if ch == "requires"]
        return res

    def lambda_backpropagate(self, sources, gamma=0.7, max_depth=40):
        lam = {self._node_id(k): float(v) for k, v in sources.items()}
        for _ in range(max_depth):
            new = dict(lam)
            changed = False
            for n, ln in lam.items():
                for m in self.backward_neighbors(n):
                    contrib = ln * gamma
                    if contrib > new.get(m, 0.0):
                        new[m] = contrib
                        changed = True
            lam = new
            if not changed:
                break
        return lam

    def transitive_prereqs(self, goal):
        g = self._node_id(goal)
        seen, stack = set(), [g]
        while stack:
            n = stack.pop()
            for ch, m in self.out_neighbors(n):
                if ch in ("requires", "triggers") and m not in seen:
                    seen.add(m)
                    stack.append(m)
        return seen

    def base_resources(self):
        """Узлы, требуемые (target requires), но сами ничего не требующие.
        (Полное сканирование — для статистики; в rollout используется _is_base.)"""
        required = set()
        requirers = set()
        for (src, ch, dst) in self.conn.execute("SELECT src, channel, dst FROM edges WHERE channel='requires'"):
            requirers.add(src)
            required.add(dst)
        return required - requirers

    def _is_base(self, node_id):
        """Point-запрос: базовый ли ресурс (нет исходящих requires)."""
        row = self.conn.execute(
            "SELECT 1 FROM edges WHERE src=? AND channel='requires' LIMIT 1",
            (node_id,)).fetchone()
        return row is None

    def rollout(self, goal, proposed, threshold=0.5, gamma=0.7):
        """WaveAdvisor.rollout поверх дискового графа (точечные запросы, no SELECT *)."""
        g = self._node_id(goal)
        proposed_ids = {self._node_id(p) for p in proposed}
        prereqs = self.transitive_prereqs(goal)
        lacking = [p for p in prereqs if p not in proposed_ids]
        if not lacking:
            return True, [], {}
        lam = self.lambda_backpropagate({goal: 1.0}, gamma=gamma)
        missing_base = [p for p in lacking if self._is_base(p)]
        missing_wave = [p for p in lacking if lam.get(p, 0.0) > threshold]
        critical = sorted(set(missing_base) | set(missing_wave),
                          key=lambda n: lam.get(n, 0.0), reverse=True)
        if critical:
            return False, critical, lam
        return True, [], lam

    # ---------------------------------------------------------------- статистика
    def node_count(self):
        return self.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]

    def edge_count(self):
        return self.conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]

    def all_edges(self):
        """Все 3-канальные рёбра (name, channel, name) — для холодного рестарта."""
        return [(n1, ch, n2) for (n1, ch, n2) in self.conn.execute(
            "SELECT a.name, e.channel, b.name FROM edges e "
            "JOIN nodes a ON e.src=a.id JOIN nodes b ON e.dst=b.id")]

    def all_beliefs(self):
        """Все belief-проекции (agent, epi, x, channel, y) — для холодного рестарта."""
        return [(a, e, x, c, y) for (a, e, x, c, y) in self.conn.execute(
            "SELECT agent, epi, x, channel, y FROM beliefs")]

    def db_size(self):
        base = self.path
        total = 0
        for suffix in ("", "-wal", "-shm"):
            p = base + suffix
            if os.path.exists(p):
                total += os.path.getsize(p)
        return total

    def close(self):
        self.conn.commit()
        self.conn.close()


def make_corpus(n_books=1000, nodes_per_book=100, edges_per_node=3):
    """Синтетический корпус ~n_books книг: каждая книга — цепочка кластера.

    Узел (c, j) -> (c, j+1), (c, j+2), (c, j+3) (в пределах книги). Достижимость
    ограничена кластером (~nodes_per_book узлов), что даёт миллисекундный поиск.
    Возвращает (n_nodes, edges, names) — список рёбер (src_id, channel, dst_id)
    и имён узлов n{c}_{j}.
    """
    chans = ("requires", "triggers", "blocks")
    n_nodes = n_books * nodes_per_book
    edges = []
    for c in range(n_books):
        base = c * nodes_per_book
        for j in range(nodes_per_book):
            for k in range(1, edges_per_node + 1):
                if j + k < nodes_per_book:
                    edges.append((base + j, chans[(j + k) % 3], base + j + k))
    return n_nodes, edges


def main():
    print("CC-JEPA v25.0 — Disk-Backed L2/L3 (sqlite3 WAL + LRU)\n")
    import tempfile
    path = os.path.join(tempfile.mkdtemp(), "stress.db")
    h = DiskBackedHierarchy(path)

    n, edges = make_corpus(n_books=1000)
    t0 = time.perf_counter()
    h.bulk_load(n, edges)
    dt = time.perf_counter() - t0
    print(f"  загружено {n} узлов + {len(edges)} рёбер за {dt:.2f} с")
    print(f"  БД на диске: {h.db_size()/1e6:.1f} МБ, LRU-кэш: {len(h.lru)} (лимит {h.lru_max})")

    t0 = time.perf_counter()
    r = h.reachable("n0", "n50", max_depth=50)
    print(f"  reachable(n0->n50, depth 50): {r} за {(time.perf_counter()-t0)*1000:.1f} мс")
    t0 = time.perf_counter()
    ok, crit, lam = h.rollout("n90", {"n91", "n92", "n93"})
    print(f"  rollout(n90): {'OK' if ok else 'ОТКАЗ '+str(crit[:3])} за {(time.perf_counter()-t0)*1000:.1f} мс")
    h.close()


if __name__ == "__main__":
    main()
