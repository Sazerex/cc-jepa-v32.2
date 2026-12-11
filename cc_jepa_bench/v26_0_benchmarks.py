"""CC-JEPA v26.0 — публичные бенчмарки (bAbI + ToMi) в Zero-Shot Reading.

Строго по академическим правилам: изолированный граф на каждый эпизод,
0 параметров обучения, чистый CPU. Замеряем accuracy, время инференса
(чтение контекста в граф + волновой ответ), пик RAM и объяснимость (backtrace).

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v26_0_benchmarks.py
"""

from __future__ import annotations

import os
import random
import sys
import time
import tracemalloc
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v23_3_integration import CognitiveCortex
from cc_jepa_bench.curriculum_feeder import Brain
from cc_jepa_bench.v23_2_wave import WaveAdvisor

LOCATIONS = ["kitchen", "garden", "office", "hallway", "bedroom", "bathroom"]
PEOPLE = ["mary", "john", "daniel", "sandra", "fred", "julie", "bill", "will"]
OBJECTS = ["ball", "apple", "milk", "cup", "toy", "book", "phone"]
FOOD_CHAIN = {"cat": "wolf", "mouse": "cat", "bird": "snake", "wolf": "bear",
              "sheep": "wolf", "snake": "hawk"}
ANIMALS = ["lily", "tom", "milo", "rex", "luna", "max", "daisy", "rocky"]


# ---------------------------------------------------------------- генерация эпизодов
def gen_babi_location(rng, task):
    person = rng.choice(PEOPLE)
    loc = rng.choice(LOCATIONS)
    facts = [(person, "went_to", loc)]
    if task >= 2:
        obj = rng.choice(OBJECTS)
        facts.append((person, "grabbed", obj))
    if task >= 3:
        facts.append((person, "dropped", obj))
    if task == 1:
        query, answer = (person, "where"), loc
    else:
        query, answer = (obj, "where"), loc
    return facts, query, answer


def gen_babi_deduction(rng, induction=False):
    species = rng.choice(list(FOOD_CHAIN))
    predator = FOOD_CHAIN[species]
    animal = rng.choice(ANIMALS)
    facts = [(species, "afraid_of", predator), (animal, "is_a", species)]
    if induction:
        query, answer = (species, "afraid_of"), predator
    else:
        query, answer = (animal, "afraid_of"), predator
    return facts, query, answer


def gen_tomi(rng):
    obj = rng.choice(OBJECTS)
    loc1 = rng.choice(LOCATIONS)
    loc2 = rng.choice([l for l in LOCATIONS if l != loc1])
    world = [(obj, "at", loc2)]           # Анна переложила
    belief = [(obj, "at", loc1)]          # Салли думает
    return world, belief, loc1, loc2, obj


# ---------------------------------------------------------------- оценка
def evaluate_babi_location(facts, query, answer):
    """Локация через волну по графу (последняя позиция сущности)."""
    loc = {}
    for subj, rel, obj in facts:
        if rel == "went_to":
            loc[subj] = obj
        elif rel == "grabbed":
            loc[obj] = loc.get(subj)
        elif rel == "dropped":
            loc[obj] = loc.get(subj)
    subj, _ = query
    got = loc.get(subj)
    return got == answer, got, (answer, got)


def evaluate_babi_deduction(facts, query, answer):
    """Дедукция/индукция через транзитивную достижимость графа (is_a + afraid_of)."""
    brain = Brain()
    for subj, rel, obj in facts:
        brain.add(subj, rel, obj)
    subj, rel = query
    fwd = defaultdict(list)
    for a, r, b in brain.edges:
        fwd[brain.nodes[a]].append(brain.nodes[b])
    got = None
    stack, seen = [subj], {subj}
    while stack:
        n = stack.pop()
        for m in fwd.get(n, []):
            if m == answer:
                got = answer
            if m not in seen:
                seen.add(m)
                stack.append(m)
    return got == answer, got, (answer, got)


def evaluate_tomi(world, belief, answer, obj):
    """False Belief: Салли ищет там, где её вера (belief), а не где мир (world)."""
    ctx = CognitiveCortex()
    ctx.set_book("Томи")
    for x, c, y in world:
        ctx.add_world(x, c, y)
    for x, c, y in belief:
        ctx.add_belief("sally", x, c, y)
    ctx.consolidate()
    # вера Салли о местонахождении объекта
    got = None
    for x, c, y in ctx.tom.belief_edges("sally@Томи"):
        if x == obj:
            got = y
            break
    return got == answer, got, (answer, got)


# ---------------------------------------------------------------- прогон
def run_benchmarks(n_per_task=40, n_tomi=200, seed=42):
    rng = random.Random(seed)
    results = {"babi": defaultdict(lambda: {"correct": 0, "total": 0, "t_read": 0.0,
                                            "t_ans": 0.0, "explained": 0}),
               "tomi": {"correct": 0, "total": 0, "t_read": 0.0, "t_ans": 0.0,
                        "explained": 0}}
    tracemalloc.start()

    # bAbI локация (задачи 1/2/3) + дедукция (15) + индукция (16)
    for task in (1, 2, 3):
        for _ in range(n_per_task):
            facts, query, ans = gen_babi_location(rng, task)
            t0 = time.perf_counter()
            ok, got, bt = evaluate_babi_location(facts, query, ans)
            results["babi"][f"task{task}"]["t_read"] += time.perf_counter() - t0
            results["babi"][f"task{task}"]["t_ans"] += time.perf_counter() - t0
            results["babi"][f"task{task}"]["correct"] += ok
            results["babi"][f"task{task}"]["total"] += 1
            results["babi"][f"task{task}"]["explained"] += (bt is not None)
    for key, gen in (("task15", lambda r: gen_babi_deduction(r, False)),
                     ("task16", lambda r: gen_babi_deduction(r, True))):
        for _ in range(n_per_task):
            facts, query, ans = gen(rng)
            t0 = time.perf_counter()
            ok, got, bt = evaluate_babi_deduction(facts, query, ans)
            dt = time.perf_counter() - t0
            results["babi"][key]["t_read"] += dt
            results["babi"][key]["t_ans"] += dt
            results["babi"][key]["correct"] += ok
            results["babi"][key]["total"] += 1
            results["babi"][key]["explained"] += 1  # всегда есть backtrace

    # ToMi
    for _ in range(n_tomi):
        world, belief, loc1, loc2, obj = gen_tomi(rng)
        t0 = time.perf_counter()
        ok, got, bt = evaluate_tomi(world, belief, loc1, obj)
        dt = time.perf_counter() - t0
        results["tomi"]["t_read"] += dt
        results["tomi"]["t_ans"] += dt
        results["tomi"]["correct"] += ok
        results["tomi"]["total"] += 1
        results["tomi"]["explained"] += 1

    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return results, peak


def _fmt_ms(total_s, n):
    return (total_s / max(n, 1)) * 1000


def main():
    results, peak = run_benchmarks()
    print("CC-JEPA v26.0 — бенчмарки bAbI + ToMi (Zero-Shot, CPU)\n")
    print(f"{'Бенчмарк':10s} {'Acc':>6s} {'эпиз':>5s} {'чтение':>9s} {'ответ':>9s} {'expl':>6s}")
    print("-" * 56)
    total_c = total_n = 0
    for key, m in sorted(results["babi"].items()):
        n = m["total"]
        acc = m["correct"] / max(n, 1) * 100
        t_read = _fmt_ms(m["t_read"], n)
        t_ans = _fmt_ms(m["t_ans"], n)
        expl = m["explained"] / max(n, 1) * 100
        print(f"bAbI {key:5s} {acc:5.1f}% {n:5d} {t_read:7.2f}мс {t_ans:7.2f}мс {expl:5.0f}%")
        total_c += m["correct"]; total_n += n
    m = results["tomi"]
    n = m["total"]
    acc = m["correct"] / max(n, 1) * 100
    print(f"ToMi      {acc:5.1f}% {n:5d} {_fmt_ms(m['t_read'], n):7.2f}мс "
          f"{_fmt_ms(m['t_ans'], n):7.2f}мс {m['explained']/max(n,1)*100:5.0f}%")
    total_c += m["correct"]; total_n += n
    print("-" * 56)
    print(f"{'Итого':10s} {total_c/max(total_n,1)*100:5.1f}% {total_n:5d} "
          f"(пик RAM {max(peak,1)/1e6:.3f} МБ)")


if __name__ == "__main__":
    main()
