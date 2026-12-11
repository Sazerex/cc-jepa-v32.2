"""CC-JEPA v32.2 — живое демо: золотой эталон + ThinkingLoop + интерактивный диалог.

Одна команда показывает всю когнитивную архитектуру в действии:
  1) метрики на золотом эталоне (8 доменов, 40 примеров);
  2) 4-шаговый ThinkingLoop с разделением фактов и гипотез;
  3) интерактивный цикл: вводите русское предложение -> извлекаются каузальные
     тройки (UD + case-frame) и добавляются в 12-канальный граф; запрос «? узел»
     запускает ThinkingLoop; «exit» — выход.

Запуск:
    python demo.py            # интерактивно
    python demo.py --demo     # только демо-сценарий без интерактива
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stdin, "reconfigure"):
    try:
        sys.stdin.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass

from cc_jepa_bench.v23_3_integration import CognitiveCortex
from cc_jepa_bench.v23_6_smart_extractor import extract_causality_ud, load_ru_nlp
from cc_jepa_bench.v32_1_thinking_loop import ThinkingLoop
from cc_jepa_bench.v32_0_eval import evaluate

# Мини-сценарий для демо (работает даже без spaCy-модели).
MINI_SCENARIO = [
    ("фермент", "triggers", "воспаление"),
    ("воспаление", "triggers", "боль"),
    ("жаропонижающее", "blocks", "воспаление"),
    ("воспаление", "requires", "инфекция"),
]


def _print_eval():
    print("=" * 68)
    print("1) Золотой эталон (extractor)")
    print("=" * 68)
    try:
        m = evaluate()
        print(f"  Extractor-F1        {m['f1']}")
        print(f"  Precision           {m['precision']}")
        print(f"  Recall              {m['recall']}")
        print(f"  Channel-Acc         {m['channel_acc']}")
        print(f"  Trend-Acc           {m['trend_acc']}")
        print(f"  Extractor-Noise     {m['noise_rate']}")
        print(f"  Fabrication-Rate    {m['fabrication_rate']}   <- 0.000 (детерминизм)")
    except Exception as e:  # noqa: BLE001
        print(f"  (spaCy недоступен, пропуск оценки: {e})")


def _build_cortex(edges, nlp):
    ctx = CognitiveCortex()
    for x, c, y in edges:
        ctx.add_world(x, c, y)
    ctx.add_ontology_edge("фермент", "is_a", "белок")
    ctx.consolidate()
    return ctx


def _show_thinking(ctx, query):
    loop = ThinkingLoop(ctx)
    result = loop.think(query)
    print(f"\n  Запрос: «{query}»")
    print(f"  Подграф: {[n for n, _ in result['subgraph']]}")
    if result["hypotheses"]:
        for h in result["hypotheses"]:
            print(f"  Гипотеза: «{h['node']}» (уверенность {h['confidence']:.0%})")
    print(f"  Речь: {loop.verbalize(result)}")


def _show_graph(ctx):
    s = ctx.summary()
    ch = s.get("channels", {})
    top = [c["node"] for c in s.get("centrality", [])[:5]]
    print(f"  Узлов-рёбер: {s['causal_edges']}, каналы: {ch}")
    print(f"  Топ-центральность: {top}")
    print(f"  L3-принципов: {s['l3']['n_protos']}")


def run_demo(nlp):
    ctx = _build_cortex(MINI_SCENARIO, nlp)
    print("=" * 68)
    print("2) Демо-граф (медицина)")
    print("=" * 68)
    _show_graph(ctx)
    _show_thinking(ctx, "воспаление")


def run_interactive(nlp):
    ctx = _build_cortex(MINI_SCENARIO, nlp)
    print("=" * 68)
    print("3) Интерактивный диалог")
    print("=" * 68)
    print("  Введите русское предложение (например: «стресс повышает давление»).")
    print("  «? узел» — ThinkingLoop по узлу; «graph» — сводка; «exit» — выход.\n")
    while True:
        try:
            raw = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nДо свидания.")
            break
        if not raw:
            continue
        if raw.lower() in ("exit", "quit", "выход"):
            print("До свидания.")
            break
        if raw.lower() in ("graph", "граф"):
            _show_graph(ctx)
            continue
        if raw.startswith("?"):
            q = raw[1:].strip()
            if q:
                _show_thinking(ctx, q)
            continue
        triples = extract_causality_ud(raw, nlp) or []
        if not triples:
            print("  (каузальные тройки не найдены — попробуйте другую формулировку)")
            continue
        for t in triples:
            x, c, y = t["x"], t["c"], t["y"]
            ctx.add_world(x, c, y)
            print(f"  + {x} --{c}--> {y}")
        ctx.consolidate()


def main():
    ap = argparse.ArgumentParser(description="CC-JEPA v32.2 demo")
    ap.add_argument("--demo", action="store_true",
                    help="только демо-сценарий без интерактивного цикла")
    args = ap.parse_args()

    print("CC-JEPA v32.2 — детерминированная 12-канальная когнитивная графовая "
          "архитектура (0-LLM, Pure CPU)\n")
    nlp = load_ru_nlp()

    _print_eval()
    run_demo(nlp)
    if not args.demo:
        run_interactive(nlp)


if __name__ == "__main__":
    main()
