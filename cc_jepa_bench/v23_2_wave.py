"""CC-JEPA v23.2 — Волновая λ-пропагация (шкала выживаемости без оценочных словарей).

Итерация 4 (часть 1): сигнал критического провала/блокировки (λ > 0.5) распро-
страняется НАЗАД по каузальным рёбрам `triggers` / `requires` с коэффициентом
затухания γ. Система сама присваивает высокий риск ранним шагам цепочки
(«нет воды» в выживании, «встреча с лисой» в Колобке) и передаёт этот градиент
в `ActiveAdvisor` для блокировки опасных веток.

Никаких оценочных словарей: только структура 3-канального графа
(requires / triggers / blocks) и контрфактическая centrality. CPU, без backprop.

Направление «назад» = от позднего узла к раннему:
  * triggers: A --triggers--> B   (A раньше, B позже)         -> назад: B -> A
  * requires: A --requires--> B   (A позже, B раньше-ресурс)  -> назад: A -> B

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v23_2_wave.py
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict, deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

CAUSAL_CHANNELS = ("requires", "triggers", "blocks")
GAMMA = 0.7
LAMBDA_THRESHOLD = 0.5

# Демо-граф «выживание»: вода — базовый ресурс (неоткуда взять), всё остальное
# добывается по цепочке furnace -> iron -> axe -> wood -> shelter / fire -> food.
SURVIVAL_EDGES = [
    ("survive", "requires", "water"),
    ("survive", "requires", "food"),
    ("survive", "requires", "shelter"),
    ("shelter", "requires", "wood"),
    ("wood", "requires", "axe"),
    ("axe", "requires", "iron"),
    ("iron", "requires", "furnace"),
    ("food", "requires", "fire"),
    ("fire", "requires", "wood"),
    ("water", "blocks", "dehydration"),
    ("fire", "blocks", "freezing"),
]


def backward_adjacency(edges):
    """Обратная каузальная смежность: поздний узел -> ранние узлы."""
    back = defaultdict(list)
    for x, c, y in edges:
        if c == "triggers":
            back[y].append(x)
        elif c == "requires":
            back[x].append(y)
    return back


def lambda_backpropagate(edges, sources, gamma=GAMMA, iters=64, trends=None):
    """Распространить λ от источников назад по triggers/requires с затуханием.

    sources: dict узел -> начальный λ. trends: {(x, c, y): ±1} — качественный тренд
    (QPT): trend +1 усиливает вклад ребра, -1 ослабляет (для «снижает/ослабляет»).
    Возвращает dict узел -> накопленный λ (максимум по путям).
    """
    back = backward_adjacency(edges)
    trend_map = trends or {}

    def _t(m, n):
        for (x, c, y), t in trend_map.items():
            if x == m and y == n:
                return t
        return 0

    lam = {k: float(v) for k, v in sources.items()}
    for _ in range(iters):
        new = dict(lam)
        changed = False
        for n, ln in lam.items():
            for m in back.get(n, []):
                w = 1.0 + 0.5 * _t(m, n)
                contrib = ln * gamma * w
                if contrib > new.get(m, 0.0):
                    new[m] = contrib
                    changed = True
        lam = new
        if not changed:
            break
    return lam


def base_resources(edges):
    """Базовые ресурсы: те, что нужны (target `requires`), но ничего не требуют
    сами (не являются source ни одного `requires`) — их неоткуда добыть."""
    requirers = {x for x, c, y in edges if c == "requires"}
    required = {y for x, c, y in edges if c == "requires"}
    return required - requirers


def causal_centrality_edges(edges):
    """Узловая Causal Centrality по 3-канальному списку рёбер (быстрая, v32.2)."""
    from cc_jepa_bench.v32_2_centrality import fast_centrality
    return fast_centrality(edges)


def wave_risk(edges, gamma=GAMMA, cent=None):
    """Полный волновой градиент: источники λ — поворотные узлы (центральность выше
    среднего) и цели `blocks`-рёбер на поворотных узлах; затем back-пропагация.

    cent — опционально предвычисленная Causal Centrality (экономит O(N^3) повтор)."""
    if cent is None:
        cent = causal_centrality_edges(edges)
    if not cent:
        return {}
    thr = sum(cent.values()) / len(cent)
    sources = {n: 1.0 for n, c in cent.items() if c > thr}
    for x, c, y in edges:
        if c == "blocks" and cent.get(y, 0.0) > thr:
            sources[y] = 1.0
    return lambda_backpropagate(edges, sources, gamma)


class WaveAdvisor:
    """Активный советник, принимающий решение по волновому градиенту λ.

    Объединяет структурную проверку предпосылок (наследие v22) с волновым
    риском: базовые ресурсы критичны всегда (неоткуда взять), прочие предпосылки
    критичны, если их λ превышает порог (волновой градиент от цели).
    """

    def __init__(self, edges, gamma=GAMMA):
        self.edges = list(edges)
        self.gamma = gamma
        self.base = base_resources(self.edges)
        self.down = defaultdict(list)
        for x, c, y in self.edges:
            if c in ("requires", "triggers"):
                self.down[x].append(y)

    def transitive_prereqs(self, goal):
        seen = set()
        stack = [goal]
        while stack:
            n = stack.pop()
            for m in self.down.get(n, []):
                if m not in seen:
                    seen.add(m)
                    stack.append(m)
        return seen

    def risk_field(self, goal):
        return lambda_backpropagate(self.edges, {goal: 1.0}, self.gamma)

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
            for m in self.down.get(n, []):
                if m not in prev:
                    prev[m] = n
                    q.append(m)
        return [goal, missing]

    def rollout(self, goal, proposed, threshold=LAMBDA_THRESHOLD):
        """Контрфактический прогон: (valid, backtrace, lam).

        Базовые ресурсы всегда критичны; прочие недостающие предпосылки критичны
        при λ > threshold (волновой градиент). Отказ — с каузальным backtrace.
        """
        lam = self.risk_field(goal)
        lacking = [p for p in self.transitive_prereqs(goal) if p not in proposed]
        if not lacking:
            return True, [], lam
        missing_base = [p for p in lacking if p in self.base]
        missing_wave = [p for p in lacking if lam.get(p, 0.0) > threshold]
        critical = sorted(set(missing_base) | set(missing_wave),
                          key=lambda n: lam.get(n, 0.0), reverse=True)
        if critical:
            worst = critical[0]
            return False, self._backtrace(goal, worst), lam
        return True, [], lam


def find_goal(edges, goal, nlp=None):
    """Найти узел-цель по точному имени или мягкому стем/префиксу.

    Позволяет `plan survive` находить `survival`, `plan live` — `lives` и т.п.
    из прочитанной книги.
    """
    from cc_jepa_bench.v19_1_self_learning_parser import stem_match
    nodes = {x for x, _, _ in edges} | {y for _, _, y in edges}
    if goal in nodes:
        return goal
    for n in sorted(nodes, key=len, reverse=True):
        if stem_match(n, goal, nlp):
            return n
    return None


def main():
    print("CC-JEPA v23.2 — волновая λ-пропагация (шкала выживаемости)\n")

    adv = WaveAdvisor(SURVIVAL_EDGES)
    print(f"Граф выживания: {len(SURVIVAL_EDGES)} рёбер, "
          f"базовые ресурсы = {sorted(adv.base)}")

    lam = adv.risk_field("survive")
    print("\nВолновой градиент от цели «survive» (назад к предпосылкам):")
    for n in sorted(lam, key=lambda k: -lam[k]):
        if lam[n] > 1e-9:
            print(f"  {n:14s} λ={lam[n]:.3f}")

    print("\n[Rollout] план БЕЗ воды:")
    plan_no_water = {"wood", "axe", "iron", "furnace", "fire", "food", "shelter"}
    valid, backtrace, _ = adv.rollout("survive", plan_no_water)
    if valid:
        print("  ИИ: план выполним.")
    else:
        print(f"  ИИ: ОТКАЗ. Каузальная цепочка: {' -> '.join(backtrace)}")
        print(f"      (базовый ресурс «{backtrace[-1]}» отсутствует)")

    print("\n[Rollout] план С водой:")
    plan_full = plan_no_water | {"water"}
    valid2, _, _ = adv.rollout("survive", plan_full)
    print(f"  ИИ: {'план выполним, приступаю.' if valid2 else 'план невыполним.'}")


if __name__ == "__main__":
    main()
