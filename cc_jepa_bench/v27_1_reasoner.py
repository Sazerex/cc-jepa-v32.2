"""CC-JEPA v27.1 — 4-уровневый движок рассуждений (Multi-Level Reasoner, 0-LLM).

  L1 (фактический)      — хронологическая дуга событий (episode_id + step_id).
  L2 (механистический)  — цепочка «Проблема -> Ресурс -> Действие -> Итог» («как и зачем»).
  L3 (концептуальный)   — повторяющиеся подграфы-паттерны -> мета-узлы/закономерности.
  L4 (мета-когнитивный) — belief vs world_graph (ToM), пробелы графа, гипотезы.

Интегрируется с Query Intent Router: глубина ответа адаптируется под вопрос.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v27_1_reasoner.py
"""

from __future__ import annotations

import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v23_2_wave import lambda_backpropagate


class MultiLevelReasoner:
    def __init__(self, cortex, gamma=0.7):
        self.cortex = cortex
        self.gamma = gamma

    # --- L1: факты по хронологии ---
    def level1(self):
        events = getattr(self.cortex, "causal_edges", [])
        return [{"step": i, "x": x, "c": c, "y": y} for i, (x, c, y) in enumerate(events)]

    # --- L2: механистическая цепочка ---
    def level2(self):
        edges = self.cortex.causal_edges
        problems = [(x, y) for x, c, y in edges if c == "blocks"]
        resources = [(x, y) for x, c, y in edges if c == "requires"]
        actions = [(x, y) for x, c, y in edges if c == "triggers"]
        chain = []
        for p_x, p_y in problems:
            rel_res = [x for x, y in resources if y == p_y]
            rel_act = [(a_x, a_y) for a_x, a_y in actions if a_y in rel_res or a_y == p_y]
            chain.append({"problem": p_y, "by": p_x, "resources": rel_res,
                          "actions": rel_act})
        return chain

    def level2_full(self):
        """Полные механизмы (два универсальных паттерна, без жанрового хардкода):

        (а) проблемно-защитный: blocks -> requires -> triggers
            (угроза -> нужный ресурс -> действие, снимающее угрозу);
        (б) процессно-каузальный: транзитивные цепочки triggers/requires
            от первопричины через промежуточные звенья к следствию.
        """
        edges = self.cortex.causal_edges
        blocks = [(x, y) for x, c, y in edges if c == "blocks"]
        triggers = [(x, y) for x, c, y in edges if c == "triggers"]
        chains = []

        # (а) проблемно-защитный
        for cause, problem in blocks:
            for res_x, res_y in blocks:
                if res_y != cause:
                    continue
                for act_x, act_y in triggers:
                    if act_y == res_x:
                        chains.append({"type": "protective", "cause": cause,
                                       "problem": problem, "action": act_x,
                                       "resource": res_x})
                        break

        # (б) процессно-каузальный
        chains.extend(self._process_chains(edges))
        return chains

    def _process_chains(self, edges):
        fwd = defaultdict(list)
        indeg = defaultdict(int)
        for x, c, y in edges:
            if c in ("triggers", "requires"):
                fwd[x].append((c, y))
                indeg[y] += 1
        roots = [n for n in fwd if indeg[n] == 0]
        chains = []
        for root in roots:
            if self._is_pronoun(root):
                continue  # «он/что/который» — не первопричина
            path = self._longest_path(root, fwd)
            if len(path) >= 3:  # осмысленная цепочка: первопричина -> звено -> следствие
                chains.append({"type": "process", "root": root,
                               "path": path, "edges": self._path_edges(path, edges)})
        return chains

    @staticmethod
    def _is_pronoun(word):
        if word in ("что", "который", "которая", "которое", "которые", "кто", "это",
                    "он", "она", "оно", "они", "его", "её", "их", "то", "те"):
            return True
        try:
            import pymorphy3
            return str(pymorphy3.MorphAnalyzer().parse(word)[0].tag.POS) in ("PRON", "CONJ")
        except Exception:
            return False

    def _longest_path(self, node, fwd, depth=0, max_depth=8):
        if depth > max_depth or node not in fwd:
            return [node]
        longest = [node]
        for _c, m in fwd[node]:
            sub = self._longest_path(m, fwd, depth + 1, max_depth)
            if len(sub) + 1 > len(longest):
                longest = [node] + sub
        return longest

    @staticmethod
    def _path_edges(path, edges):
        edge_map = {(x, c): y for x, c, y in edges}
        out = []
        for i in range(len(path) - 1):
            a, b = path[i], path[i + 1]
            c = next((c for (x, c, y) in edges if x == a and y == b), "triggers")
            out.append((a, c, b))
        return out

    # --- L3: повторяющиеся паттерны (серия однотипных действий) ---
    def level3(self):
        edges = self.cortex.causal_edges
        pat = Counter((x, c) for x, c, y in edges)
        meta = [(k, n) for k, n in pat.items() if n >= 3]
        return meta

    # --- L4: belief vs world + пробелы + гипотезы ---
    def level4(self):
        tom = getattr(self.cortex, "tom", None)
        delusions, blind = [], []
        if tom is not None:
            for a in tom.agents():
                d, b = tom.divergence(a)
                delusions.extend(d)
                blind.extend(b)
        gaps = [f"{x} → {y}" for x, c, y in blind[:3]]
        hypotheses = [f"если бы учесть {x} → {y}, исход мог быть иным" for x, c, y in blind[:2]]
        return {"delusions": len(delusions), "blind_spots": gaps, "hypotheses": hypotheses}

    def reason(self, query="", level=2):
        """Диспетчер по уровню (глубина ответа)."""
        if level == 1:
            return self.level1()
        if level == 3:
            return self.level3()
        if level == 4:
            return self.level4()
        return self.level2()


def main():
    from cc_jepa_bench.v23_3_integration import CognitiveCortex
    ctx = CognitiveCortex()
    for x, c, y in [("холод", "blocks", "выживание"),
                    ("выживание", "requires", "огонь"),
                    ("выживание", "requires", "вода"),
                    ("инженер", "triggers", "огонь"),
                    ("огонь", "blocks", "холод")]:
        ctx.add_world(x, c, y)
    ctx.consolidate()
    r = MultiLevelReasoner(ctx)
    print("L1 (факты):", r.level1())
    print("L2 (механизм):", r.level2())
    print("L3 (паттерны):", r.level3())
    print("L4 (мета):", r.level4())


if __name__ == "__main__":
    main()
