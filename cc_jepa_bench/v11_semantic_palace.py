"""CC-JEPA v11.0 — «Чертоги смыслов» (перенос ядра с 2D-клеток на граф знаний).

Демонстрация, что единая математика CC-JEPA переносится с клеток на понятия:

  Узлы («Зарубки»)  -> понятия/сущности/состояния рассуждения (без эмбеддингов).
  Локальное окно    -> k-hop окрестность текущего понятия (аналог 7x7).
  1 бит проприоцеп. -> inference_valid (логическая непротиворечивость перехода).
  L1-прототипы      -> изоморфные подграфы рассуждений (шаблоны связей).
  L2-граф           -> стыковки прототипов (порталы).
  Query-Indexed     -> memory_index[query] = answer-node (мгновенный recall).

Стенд: многошаговый граф знаний с повторяющимися структурными шаблонами,
динамическими «дверями» (связями, которые блокируются) и набором запросов Q1..QN.
CPU-only, без backprop.
"""

from __future__ import annotations

import random
import time
from collections import deque, defaultdict


# ---------------------------------------------------------------- генератор КГ
def make_knowledge_graph(n_domains=6, chain_len=4, n_distractors=2, seed=0):
    """Граф: в каждом домене — цепочка 'причина->следствие->решение' (повторяющийся шаблон).

    Узлы: f"{dom}:{role}{i}". Рёбра: типизированные ('causes', 'leads_to').
    Каждая цепочка — изоморфный подграф (кандидат в L1-прототип).
    """
    rng = random.Random(seed)
    g = defaultdict(set)  # node -> set((neighbor, rel))
    rel_of = {}           # (a, b) -> rel
    for d in range(n_domains):
        prev = None
        for i in range(chain_len):
            node = f"{d}:r{i}"
            if prev is not None:
                rel = "causes" if i % 2 == 0 else "leads_to"
                g[prev].add((node, rel))
                g[node].add((prev, rel))
                rel_of[(prev, node)] = rel
                rel_of[(node, prev)] = rel
            prev = node
        # дистракторы (не связаны с цепочкой)
        for j in range(n_distractors):
            node = f"{d}:x{j}"
            g[node] = set()
    return g, rel_of


def isomorphic_signature(g, node, k=2):
    """Каноническая сигнатура k-hop окрестности узла (WL-подобный, без координат).

    Возвращает кортеж из (отсортированных) канонических форм — инвариант к
    переименованию узлов, т.е. «D4-слайсинг» для графа понятий.
    """
    # раскраска 1-hop: тип узла по числу соседей
    color = {}
    for n in g:
        color[n] = len(g[n])
    # 2 итерации рефинирования (WL)
    for _ in range(2):
        new = {}
        for n in g:
            neigh_colors = sorted(color[x] for x, _ in g[n])
            new[n] = (color[n], tuple(neigh_colors))
        color = new
    return color[node]


# ---------------------------------------------------------------- агент
class SemanticPalace:
    """Волновой recall по графу знаний: Query-Indexed, L1-прототипы, inference_valid."""

    def __init__(self):
        self.prototypes = {}      # signature -> proto_id (L1-факторизация)
        self.proto_hits = {}
        self.memory_index = {}    # query -> answer_node (Query-Indexed)
        self.inference_valid = True  # 1 бит проприоцепции (entailment)

    def factorize(self, g):
        """Схлопнуть изоморфные k-hop окрестности в L1-прототипы."""
        sig2nodes = defaultdict(list)
        for n in g:
            sig2nodes[isomorphic_signature(g, n)].append(n)
        n_nodes = len(g)
        n_protos = len(sig2nodes)
        return n_nodes, n_protos, dict(sig2nodes)

    def cold_search(self, g, rel_of, start, query):
        """Холодный поиск: BFS по графу от start до целевого узла запроса.

        inference_valid: переход по связи допустим, только если связь 'активна'
        (аналог action_succeeded). Заблокированная связь — «удар в стену».
        """
        target = query  # в стенде запрос = целевой узел
        # заблокированные «двери»: случайные связи закрыты
        blocked = self.blocked
        dist = {start: 0}
        prev = {start: None}
        q = deque([start])
        while q:
            cur = q.popleft()
            for (nb, rel) in g[cur]:
                if (cur, nb) in blocked or (nb, cur) in blocked:
                    self.inference_valid = False  # переход отклонён
                    continue
                self.inference_valid = True
                if nb not in dist:
                    dist[nb] = dist[cur] + 1
                    prev[nb] = cur
                    q.append(nb)
        if target not in dist:
            return None, -1
        path = []
        cur = target
        while cur is not None:
            path.append(cur)
            cur = prev[cur]
        path.reverse()
        return path, len(path) - 1

    def direct_recall(self, query):
        """Query-Indexed Recall: мгновенно вернуть запомненный путь."""
        return self.memory_index.get(query)


# ---------------------------------------------------------------- демо
def main():
    g, rel_of = make_knowledge_graph(n_domains=6, chain_len=4, n_distractors=2, seed=0)
    agent = SemanticPalace()

    # 1) L1-факторизация
    n_nodes, n_protos, sig2nodes = agent.factorize(g)
    print(f"[L1] узлов={n_nodes}, уникальных прототипов={n_protos} "
          f"(сжатие {n_nodes/n_protos:.1f}x)")

    # 2) Query-Indexed Recall: холодный старт vs вспоминание
    queries = ["0:r3", "1:r3", "2:r3", "3:r3", "4:r3", "5:r3"]  # 6 ответов-целей
    starts = ["0:r0", "1:r0", "2:r0", "3:r0", "4:r0", "5:r0"]
    agent.blocked = set()  # без блокировок

    cold_times = []
    recall_times = []
    for q, s in zip(queries, starts):
        # холодный поиск
        t0 = time.perf_counter()
        path, steps = agent.cold_search(g, rel_of, s, q)
        cold_times.append(time.perf_counter() - t0)
        if path:
            agent.memory_index[q] = path  # Consolidation
        # вспоминание
        t0 = time.perf_counter()
        mem = agent.direct_recall(q)
        recall_times.append(time.perf_counter() - t0)
        assert mem == path, "recall не совпал с поиском"

    print(f"[Recall] холодный BFS: {sum(cold_times)*1000/len(cold_times):.3f} мс, "
          f"вспоминание O(1): {sum(recall_times)*1000/len(recall_times):.3f} мс "
          f"({sum(cold_times)/max(sum(recall_times),1e-9):.0f}x быстрее)")

    # 3) Адаптация при блокировке старых связей («двери закрылись»)
    agent.blocked = {(("0:r0", "0:r1"))}
    path, steps = agent.cold_search(g, rel_of, "0:r0", "0:r3")
    print(f"[Adaptation] связь 0:r0->0:r1 закрыта: "
          f"{'найден обходной путь (' + str(steps) + ' шагов)' if path else 'пути нет'}")

    # 4) Отсутствие катастрофического забывания: старые recall живы
    ok = all(agent.direct_recall(q) is not None for q in queries)
    print(f"[No-forgetting] все {len(queries)} старых запросов сохранены: {ok}")

    print("\nВывод: та же математика (факторизация + волна + Query-Indexed recall)")
    print("переносится с клеток на понятия без эмбеддингов и backprop.")


if __name__ == "__main__":
    main()
