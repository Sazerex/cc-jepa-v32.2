"""CC-JEPA v22.0 — ActiveAdvisor (архетип J.A.R.V.I.S.): рассуждение по графу.

Перевод из «пассивного справочника» в «проактивного напарника», который мыслит
топологией графа. Три механизма:
1. Цель -> L1-подграф задачи (транзитивные предпосылки = структурные валентности).
2. Information Gain -> один следующий вопрос (максимально снимающий неопределённость).
3. Контрфактический Rollout + Feasibility Gate -> отказ с Causal-Backtrace + альтернатива.

«Знание» = каузальные рёбра requires (изучены из книг: Робинзон, Таинственный остров).
Никакого хардкода сценариев — только структура зависимостей. CPU, без backprop.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v22_advisor.py
"""

from __future__ import annotations

import os
import sys
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Каузальные зависимости (структурные факты, а не сценарии): X requires [Y, ...]
DEPENDENCIES = {
    "shelter": ["wood"],
    "wood": ["axe"],
    "axe": ["iron"],
    "iron": ["furnace"],
    "fire": ["wood"],
    "boat": ["wood"],
    "bread": ["flour"],
    "flour": ["grain"],
    "grain": ["field"],
    "field": ["seed"],
}


class ActiveAdvisor:
    def __init__(self, deps):
        self.deps = deps
        self.reverse = {}
        for a, bs in deps.items():
            for b in bs:
                self.reverse.setdefault(b, []).append(a)
        self.known = set()

    def transitive_prereqs(self, goal):
        seen = set()

        def dfs(n):
            for b in self.deps.get(n, []):
                if b not in seen:
                    seen.add(b)
                    dfs(b)

        dfs(goal)
        return seen

    def missing(self, goal):
        return sorted(p for p in self.transitive_prereqs(goal) if p not in self.known)

    def info_gain(self, node):
        # число узлов, которые разблокирует знание о node (обратная степень)
        return len(self.reverse.get(node, []))

    def next_question(self, goal):
        miss = self.missing(goal)
        if not miss:
            return None
        return max(miss, key=self.info_gain)

    def _backtrace(self, goal, missing):
        prev = {goal: None}
        q = deque([goal])
        while q:
            n = q.popleft()
            if n == missing:
                path = []
                while n is not None:
                    path.append(n)
                    n = prev[n]
                return path[::-1]
            for b in self.deps.get(n, []):
                if b not in prev:
                    prev[b] = n
                    q.append(b)
        return [goal, missing]

    def rollout(self, goal, proposed):
        """Контрфактическая симуляция: замкнуты ли все предпосылки цели."""
        have = self.known | proposed
        lacking = [p for p in self.transitive_prereqs(goal) if p not in have]
        if not lacking:
            return True, [], None
        deepest = max(lacking, key=lambda n: len(self._backtrace(goal, n)))
        backtrace = self._backtrace(goal, deepest)
        alternative = max(lacking, key=self.info_gain)
        return False, backtrace, alternative


def causal_centrality(deps):
    """Causal Centrality (быстрая аппроксимация v32.2, O(k·(N+E))).

    Поворотный узел — тот, чьё удаление рвёт максимум причинно-следственных
    связей. Точный контрфактический расчёт O(N^3) заменён на затухающую
    каузальную волну (произведение входящей и исходящей досягаемости).
    """
    from cc_jepa_bench.v32_2_centrality import fast_centrality_deps
    return fast_centrality_deps(deps)


def causal_centrality_exact(deps):
    """Точный O(N^3) расчёт (эталон для контроля корреляции на малых графах)."""
    nodes = set(deps) | {v for vs in deps.values() for v in vs}

    def reachable_sum(removed=None):
        adj = {}
        for u, vs in deps.items():
            if u == removed:
                continue
            for v in vs:
                if v == removed:
                    continue
                adj.setdefault(u, []).append(v)
        total = 0
        for src in adj:
            seen = {src}
            stack = [src]
            while stack:
                n = stack.pop()
                for m in adj.get(n, []):
                    if m not in seen:
                        seen.add(m)
                        stack.append(m)
            total += len(seen)
        return total

    base = reachable_sum()
    return {n: base - reachable_sum(removed=n) for n in nodes}


def main():
    print("CC-JEPA v22.0 — ActiveAdvisor (J.A.R.V.I.S.-архетип)\n")
    adv = ActiveAdvisor(DEPENDENCIES)
    goal = "shelter"

    prereqs = adv.transitive_prereqs(goal)
    print(f"Цель: «{goal}»")
    print(f"Развёрнутый L1-подграф (предпосылки): "
          f"{' -> '.join(sorted(prereqs, key=lambda n: len(adv._backtrace(goal, n)), reverse=True))}")
    print(f"Незамкнутых слотов: {len(adv.missing(goal))}")

    # --- Диалог по Information Gain (симулируем пользователя) ---
    print("\n[Диалог] система спрашивает только максимально информативное:")
    simulated_have = {"furnace", "iron"}  # у пользователя есть печь и железо
    asked = set()
    for _ in range(len(prereqs)):
        miss = [p for p in adv.missing(goal) if p not in asked]
        if not miss:
            break
        q = max(miss, key=adv.info_gain)
        asked.add(q)
        ig = adv.info_gain(q)
        ans = "да" if q in simulated_have else "нет"
        if ans == "да":
            adv.known.add(q)
        print(f"  ИИ: «есть ли у вас {q}?» (IG={ig})  ->  пользователь: {ans}")

    print(f"\nЗаполнено слотов: {sorted(adv.known)}")

    # --- Контрфактический Rollout: пользователь предлагает неверный план ---
    print("\n[Rollout] пользователь предлагает: «построю shelter из wood, топор не нужен»")
    proposed = {"wood"}
    valid, backtrace, alt = adv.rollout(goal, proposed)
    if valid:
        print("  ИИ: план выполним.")
    else:
        print(f"  ИИ: ОТКАЗ. Каузальная цепочка: {' -> '.join(backtrace)}")
        print(f"      (нарушение: '{backtrace[-1]}' отсутствует, λ > 0.5)")
        print(f"      Альтернатива (λ <= 0.2): сначала добудьте «{alt}»")

    # --- Верный план ---
    print("\n[Rollout] пользователь: «сначала выкую axe из iron, потом дерево»")
    proposed2 = {"wood", "axe"}
    valid2, _, _ = adv.rollout(goal, proposed2)
    print(f"  ИИ: {'план выполним, приступаю.' if valid2 else 'план невыполним.'}")


if __name__ == "__main__":
    main()
