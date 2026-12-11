"""CC-JEPA v12.0 — Skill Ensemble Resonance (запрос собирает ответ из набора навыков).

Ядро «понимания»: частичный сигнал запроса резонирует не с одним прототипом,
а с НАБОРОМ L1-навыков; волны всех совпавших навыков зажигаются параллельно и
суперпозируются; ответ — места конструктивной интерференции (связанный план).

Механизм (по мастер-плану):
  1. Декомпозиция запроса  -> частичный сигнал совпадает с набором навыков
  2. Параллельное зажигание -> суперпозиция волн (все навыки читают одно поле)
  3. Резонанс              -> ответ = узлы с накопленной активацией (план)
  4. Экономика памяти      -> частый ансамбль консолидируется в новый прототип

Без backprop, без координат/сетки. Стенд: типизированный граф «ремонт» с
переиспользуемыми шаблонами рассуждений (диагноз / оснастка / выполнение).
"""

from __future__ import annotations

import time
from collections import defaultdict


# --------------------------------------------------------------- граф знаний
class KnowledgeGraph:
    """Типизированный ориентированный граф: out[node][rel] -> [target, ...]."""

    def __init__(self):
        self.out = defaultdict(lambda: defaultdict(list))
        self.n_edges = 0

    def add(self, src, rel, dst):
        if dst not in self.out[src][rel]:
            self.out[src][rel].append(dst)
            self.n_edges += 1

    def nodes(self):
        seen = set()
        for s in self.out:
            seen.add(s)
            for rel in self.out[s]:
                seen.update(self.out[s][rel])
        return seen


def make_repair_graph(n_symptoms, seed=0):
    """Граф «ремонт»: N эпизодов с одинаковой структурой (тип-паттерн навыков).

    sym_i --suggests--> cause_i --remedied_by--> remedy_i --requires--> tool_i
                                                  remedy_i --starts_with--> step_i.a --then--> step_i.b
    """
    g = KnowledgeGraph()
    for i in range(n_symptoms):
        g.add(f"sym_{i}", "suggests", f"cause_{i}")
        g.add(f"cause_{i}", "remedied_by", f"remedy_{i}")
        g.add(f"remedy_{i}", "requires", f"tool_{i}")
        g.add(f"remedy_{i}", "starts_with", f"step_{i}a")
        g.add(f"step_{i}a", "then", f"step_{i}b")
    return g


# ------------------------------------------------------------------- навыки
SKILLS = {
    # имя: (вес, шаблон-цепочка типов отношений)
    "diagnose": (1.0, ("suggests", "remedied_by")),
    "equip":    (1.0, ("requires",)),
    "execute":  (1.0, ("starts_with", "then")),
}


def instantiate(g, template):
    """Все вхождения шаблона (кортеж типов рёбер) в графе: списки узлов пути."""
    results = []
    for s in g.out:
        _walk(g, s, template, 0, (s,), results)
    return results


def _walk(g, node, template, depth, path, results):
    if depth == len(template):
        results.append(path)
        return
    for nxt in g.out[node].get(template[depth], []):
        _walk(g, nxt, template, depth + 1, path + (nxt,), results)


def role(node):
    return node.split("_")[0]


class SkillEnsemble:
    """Параллельный волновой резонанс набора навыков."""

    def __init__(self, g, skills=None):
        self.g = g
        self.skills = skills or SKILLS
        self.instances = {name: instantiate(g, tpl)
                          for name, (_, tpl) in self.skills.items()}
        self.consolidated = {}   # query_node -> замороженный ответ (прототип)
        self.consolidate_hits = defaultdict(int)

    def resonate(self, start, iters=6, decay=0.5, thr=1e-6):
        """Суперпозиция волн: все навыки читают одно поле, пишут в следующее."""
        act = {start: 1.0}
        fired = set()
        for _ in range(iters):
            new = dict(act)
            for name, insts in self.instances.items():
                w = self.skills[name][0]
                for inst in insts:
                    a0 = act.get(inst[0], 0.0)
                    if a0 > thr:
                        fired.add(name)
                        for j, node in enumerate(inst[1:], 1):
                            new[node] = new.get(node, 0.0) + a0 * w * (decay ** j)
            act = new
        return act, fired

    def answer(self, start, iters=6, decay=0.5):
        act, fired = self.resonate(start, iters, decay)
        roles = defaultdict(list)
        for node, a in act.items():
            if node != start and a > 1e-9:
                roles[role(node)].append(node)
        return act, fired, dict(roles)

    def answer_completeness(self, roles_ans, expected_roles):
        return sum(1 for r in expected_roles if r in roles_ans) / len(expected_roles)

    def consolidate(self, query_node):
        """Частый ансамбль -> новый прототип: заморозить ответ в один узел."""
        _, _, roles = self.answer(query_node)
        self.consolidated[query_node] = roles

    def recall(self, query_node):
        if query_node in self.consolidated:
            return self.consolidated[query_node], 1  # 1 прототип (не 3 навыка)
        _, fired, roles = self.answer(query_node)
        return roles, len(fired)


def ablation(g, start, expected_roles):
    """Каждый навык по отдельности НЕ даёт полного ответа."""
    out = {}
    for name in SKILLS:
        ens = SkillEnsemble(g, {name: SKILLS[name]})
        _, _, roles = ens.answer(start)
        out[name] = ens.answer_completeness(roles, expected_roles)
    return out


def main():
    g = make_repair_graph(n_symptoms=12)
    ens = SkillEnsemble(g)
    expected = ("cause", "remedy", "tool", "step")

    # 1) Статистика факторизации
    n_inst = {n: len(v) for n, v in ens.instances.items()}
    print(f"[graph] узлов={len(g.nodes())} рёбер={g.n_edges} "
          f"навыков={len(SKILLS)} вхождений={sum(n_inst.values())}")

    # 2) Ансамбль: запрос собирает ответ из 3 навыков
    t0 = time.perf_counter()
    act, fired, roles = ens.answer("sym_0")
    dt = (time.perf_counter() - t0) * 1e6
    print(f"[ensemble] sym_0 -> навыков зажжено={len(fired)} {sorted(fired)} "
          f"полнота={ens.answer_completeness(roles, expected)} "
          f"время={dt:.1f} мкс")
    print(f"           роли={ {k: len(v) for k, v in roles.items()} }")

    # 3) Абляция: один навык недостаточен
    abl = ablation(g, "sym_0", expected)
    print(f"[ablation] полнота по одному навыку: "
          f"{ {k: f'{v:.2f}' for k, v in abl.items()} }")

    # 4) Новый симптом (не было готового ответа) — та же сборка
    g.add("sym_new", "suggests", "cause_new")
    g.add("cause_new", "remedied_by", "remedy_new")
    g.add("remedy_new", "requires", "tool_new")
    g.add("remedy_new", "starts_with", "step_new_a")
    g.add("step_new_a", "then", "step_new_b")
    ens2 = SkillEnsemble(g)
    _, fired2, roles2 = ens2.answer("sym_new")
    print(f"[novel] sym_new -> навыков={len(fired2)} полнота="
          f"{ens2.answer_completeness(roles2, expected)} (без нового шаблона)")

    # 5) Консолидация частого ансамбля
    for _ in range(3):
        ens.consolidate("sym_0")
    t0 = time.perf_counter()
    roles_c, n_proto = ens.recall("sym_0")
    dt = (time.perf_counter() - t0) * 1e6
    print(f"[consolidated] sym_0 -> прототипов={n_proto} (было 3 навыка) "
          f"время={dt:.1f} мкс полнота="
          f"{ens.answer_completeness(roles_c, expected)}")

    print("\nВывод: ответ собирается из 3+ навыков суперпозицией волн, без")
    print("готовой цепочки; частый ансамбль консолидируется в 1 прототип.")


if __name__ == "__main__":
    main()
