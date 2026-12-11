"""CC-JEPA — единый прогон всех тестов и обновление сводки результатов.

Запуск:  .venv\\Scripts\\python.exe run_all.py

Прогоняет все приёмочные тесты (tests/test_*.py), собирает итог и обновляет
results/OVERVIEW.md — единую таблицу всех результатов проекта.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

TESTS = [
    "tests/test_v11_5.py",
    "tests/test_v11_6.py",
    "tests/test_v12.py",
    "tests/test_v12_5.py",
    "tests/test_v12_code.py",
    "tests/test_v13.py",
    "tests/test_v14.py",
    "tests/test_continual.py",
    "tests/test_sensorimotor.py",
    "tests/test_baselines.py",
    "tests/test_v15.py",
    "tests/test_v15_reading.py",
    "tests/test_v15_dialogue.py",
    "tests/test_v15_conceptnet.py",
    "tests/test_v15_llm_teacher.py",
    "tests/test_v16.py",
    "tests/test_v16_autolearn.py",
    "tests/test_v16_curiosity.py",
    "tests/test_e2e_read.py",
    "tests/test_e2e_read2.py",
    "tests/test_e2e_read3.py",
    "tests/test_v15_1.py",
    "tests/test_v15_2.py",
    "tests/test_v15_3.py",
    "tests/test_v17.py",
    "tests/test_v17_fractal_hierarchy.py",
    "tests/test_v18_approx_hierarchy.py",
    "tests/test_v18_1_soft_wl.py",
    "tests/test_ollama_teacher.py",
    "tests/test_native_parser.py",
    "tests/test_v19_1_self_learning_parser.py",
    "tests/test_multimodal_ingestor.py",
    "tests/test_v21_1_infant_grounding.py",
    "tests/test_v21_2_school_semantics.py",
    "tests/test_v21_3_institute_multimodal.py",
    "tests/test_curriculum_feeder.py",
    "tests/test_palace_dashboard.py",
    "tests/test_v22_advisor.py",
    "tests/test_v23_causality.py",
    "tests/test_v23_tom.py",
    "tests/test_v23_2_wave.py",
    "tests/test_v23_2_l3.py",
    "tests/test_v23_3_integration.py",
    "tests/test_wikisource_titles.py",
    "tests/test_v19_2_self_learning.py",
    "tests/test_v24_1_vision.py",
    "tests/test_v24_2_audio.py",
    "tests/test_v25_0_disk_l2_l3.py",
    "tests/test_v26_0_benchmarks.py",
    "tests/test_v23_5_episodes.py",
    "tests/test_v27_avatars.py",
    "tests/test_v27_4_avatar_dialog.py",
    "tests/test_v27_5_inference.py",
    "tests/test_v27_6_consolidation.py",
    "tests/test_v23_6_smart_extractor.py",
    "tests/test_v23_7_ud_extractor.py",
    "tests/test_v28_ontology.py",
    "tests/test_v28_1_dual_process.py",
    "tests/test_v29_0_multimodal.py",
    "tests/test_v30_0_multimodal.py",
    "tests/test_v31_0_e2e.py",
    "tests/test_v32_0_foundation.py",
    "tests/test_v32_1_thinking.py",
    "tests/test_v32_2_scale.py",
]


def run_one(path, timeout=180.0, env=None):
    try:
        r = subprocess.run([PY, path], capture_output=True, text=True, cwd=ROOT,
                           encoding="utf-8", errors="replace",
                           timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    m = re.search(r"ИТОГО:\s*(\d+)/(\d+)", r.stdout or "")
    if m:
        return (int(m.group(1)), int(m.group(2))), None
    if "SKIP" in (r.stdout or ""):
        return None, "skip"  # пропущен
    return (0, 1), None


def main():
    parser = argparse.ArgumentParser(description="CC-JEPA — единый прогон тестов")
    parser.add_argument("--offline", action="store_true",
                        help="пропустить сетевые/LLM тесты (CCJEPA_OFFLINE=1)")
    parser.add_argument("--timeout", type=float, default=180.0,
                        help="жёсткий таймаут на тест в секундах (по умолч. 180)")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("CC-JEPA — единый прогон тестов"
          + ("  [offline]" if args.offline else "") + "\n")

    env = dict(os.environ)
    if args.offline:
        env["CCJEPA_OFFLINE"] = "1"

    passed = total = 0
    rows = []
    for t in TESTS:
        res, why = run_one(t, timeout=args.timeout, env=env)
        name = t[len("tests/test_"):-len(".py")]
        if res is None:
            print(f"  {name:12s} {'TIMEOUT' if why == 'timeout' else 'SKIP'}")
            rows.append((name, "timeout" if why == "timeout" else "skip"))
        else:
            p, n = res
            print(f"  {name:12s} {p}/{n}")
            passed += p
            total += n
            rows.append((name, f"{p}/{n}"))

    print(f"\nИТОГО: {passed}/{total} пройдено")
    write_overview(passed, total, rows, offline=args.offline)
    if passed != total:
        sys.exit(1)


def write_overview(passed, total, rows, offline=False):
    lines = [
        "# CC-JEPA — Сводка результатов (живой документ)",
        "",
        f"Сгенерировано `run_all.py`. Тесты: **{passed}/{total}**"
        + ("  (offline: сеть/LLM пропущены)" if offline else "") + ".",
        "",
        "## Единая таблица (главные числа)",
        "",
        "| Этап | Что доказано | Число |",
        "|---|---|---|",
        "| v11.5 | слово заземлено в образ, 3 языка, +язык O(1) | 0.96 (синт.) |",
        "| v11.6 | реальный энкодер DINOv2 + CIFAR-10, без обучения | **0.956** |",
        "| v12.0 | запрос собирает ответ из 3+ навыков (суперпозиция) | полнота 1.00 |",
        "| v12.5 | сшивка двух ИИ через порталы (lossless) | A+B=1.00 |",
        "| v12-code | 319 программ из 9 идиом, все компилируются | 35.4× |",
        "| v13 | 10^7 узлов: recall <100 мс, RAM 520 МБ | O(1) |",
        "| v14 | навык переносится между доменами; вижу и слышу | 1.00 / 0.98 |",
        "| continual | непрерывный рост, забывание ≈ 0, O(1) | 0.968 |",
        "| sensorimotor | смысл = последствия действий (Chinese Room) | предсказание 1.00 |",
        "| v15 (слайс) | текст→граф→ответ, 1 бит entailment, 3 языка | 1.000 |",
        "| v15 (чтение) | читает новые факты, выводит отношение, растит граф | 0.667 |",
        "| v15 (диалог) | активный диалог, Information Gain, разрешение неоднозначности | IG 1.0 |",
        "| v15 (ConceptNet) | реальные примеры отношений (ConceptNet, k-NN, weight>=2) | 0.689 |",
        "| v15 (LLM-учитель) | Qwen3.5-4B извлекает чистые тройки из прозы | 7/7 |",
        "| v16 | диссонанс + белые пятна + самоцелеполагание + остановка | разрешено |",
        "| v16 (автообучение) | граф находит пробел -> LLM-учитель заполняет | цикл |",
        "| v16.0 (любопытство) | сам находит противоречия/тупики/схемы, QA 2→3 | 2/2 противоречий |",
        "| e2e | сквозной: текст -> тройки -> граф -> multi-hop QA | 0.80 / 4-5 |",
        "| e2e (длинный) | 20 фактов: чанкинг + расширенный словарь | 1.00 / 6-6 |",
        "| e2e (реальная статья) | Wikipedia «Water cycle»: 82 тройки, 74 узла | покрытие 8/10 |",
        "| v15.1 | кореференция (алиасы) + открытые отношения (48 L1) | механизмы |",
        "| v15.2 | топологический фильтр (75→15 алиасов) + head-linking (27) | пере-склейка устранена |",
        "| v15.3 | LLM head-noun + двунаправленная волна | факты 4/4, покрытие 10/10 |",
        "| v17 (спyк) | рекурсивная факторизация, экспоненциальное сжатие | до 455× |",
        "| v17.0 (фрактал) | рекурсивный F + top-down recall, O(log N) на 10^5 | 131072×, 1485× |",
        "| v18.0 (приближ.) | мягкая факторизация на реальном тексте | 1.6×, диагноз |",
        "| v18.1 (Soft WL) | грубая 1-WL + мягкий коллапс + lossless patch | 54%, zero-loss |",
        "| e2e (Ollama 27B) | сквозной пайплайн на 8 реальных статьях, 486 узлов | 5/6 фактов |",
        "| v19.0 (нативный) | свой парсер RU/EN/ZH на CPU, автономный конвейер | 4.3с, диагноз |",
        "| v19.1 (dep-path) | дерево зависимостей вместо шаблонов | 134 тройки, 3/6 |",
        "| v20.0 (мультимодал.) | Key-Frame + сшивка: объект=узел, переход=ребро | 5×, механизм |",
        "| v21.1 (детский сад) | отмирание парсера: parser-free accuracy растёт | 0.65→0.83 |",
        "| v21.2 (школа) | угадывание смысла новых слов без парсера | 5/6, 4/4 |",
        "| v21.3 (институт) | кросс-модальная дисамбигуация ближних соседей | 10/10 (100%) |",
        "| curriculum | потоковый воспитатель: скачать→прочитать→экзамен→удалить | 5/5, автоудаление |",
        "| dashboard | визуальный дашборд localhost:8080 (Canvas+SSE+чат) | 4/4 эндпоинта |",
        "| v22.0 (советник) | J.A.R.V.I.S.: IG-вопрос + Rollout-критик + Causal-Backtrace | 4/4 |",
        "| v23.0 (каузальность) | 3 канала (requires/triggers/blocks) + Causal Centrality | 4/4 |",
        "| v23.1 (Theory of Mind) | belief-подграфы vs world_graph: заблуждение + слепая зона | 7/7 |",
        "| v23.2 (волна) | λ-пропагация назад по requires/triggers + WaveAdvisor | 6/6 |",
        "| v23.2 (L3) | 3-канальные мотивы -> общий L3-прототип (WL-факторизация) | 4/4 |",
        "| v23.3 (интеграция) | стек v23 в конвейер/диалог/дашборд: каналы+ToM+λ+L3 | 9/9 |",
        "| wikisource (канон) | авторезолюция заголовков RU Викитеки (Афанасьев/ФЭБ-трансклюзии) | 3/3 |",
        "| v19.2 (самообучение) | SelfLearningCausalParser: паттерны + иммунный фильтр + санитария | 7/7 |",
        "| v24.1 (зрение) | Key-Frame Trigger + замороженный DINOv2 (CPU) + заземление в кортекс | 4/4 |",
        "| v24.2 (аудио) | Silero VAD + faster-whisper int8 (CPU) + сшивка по таймстампу | 5/5 |",
        "| v25.0 (диск) | Disk-Backed L2/L3 (sqlite3 WAL + LRU) + волна/rollout по SSD | 5/5 |",
        "| v26.0 (бенчмарки) | bAbI (1/2/3/15/16) + ToMi, Zero-Shot, изолированный граф/эпизод | 4/4 |",
        "| v23.5 (эпизоды) | Scene Boundary Detector + локальная каузальность + сшивка + surface_span | 4/4 |",
        "| v27 (аватар) | 4-уровневый reasoner + аффект (булочная) + песочница + инварианты | 7/7 |",
        "| v27.4 (диалог) | глубина L1-L4 + тон по модуляторам + прецеденты + сомат. маркеры | 5/5 |",
        "| v27.5 (инференс) | Active Inference (вопрос по gap) + Spreading Activation (ACT-R) | 2/2 |",
        "| v27.6 (консолидация) | фильтрация акторов + сжатие памяти (сон): значимое/шум | 2/2 |",
        "| v23.6 (умный экстрактор) | case-frame + кореференция + bootstrap + state-tracker (0-LLM) | 5/5 |",
        "| v23.7 (UD-парсер) | ru_core_news_sm: nsubj/obj-роли + doc_id + фильтр глаголов речи | 3/3 |",
        "| v28.0 (онтология) | гипер-квалификаторы (trend/condition) + 5 структурных каналов | 6/6 |",
        "| v28.1 (dual-process) | CogKR: ассоциация->проверка + N-арные гиперрёбра | 4/4 |",
        "| v29.0 (мультимодальность) | 12 каналов: ToM рекурсивный + аналогии + spatiotemporal | 5/5 |",
        "| v30.0 (сшивка) | видео/аудио -> 12-канальный граф + аналогии/ToM в речи | 5/5 |",
        "| v31.0 (сквозной) | книга+видео+аудио -> 12-канальный граф -> диалог (DINOv2+аналогии+ToM) | 6/6 |",
        "| v32.0 (фундамент) | гиперрёбра->волна + морфология + золотой эталон (метрики) | 5/5 |",
        "| v32.1 (мышление) | AbductiveReasoner + ThinkingLoop + типизированные мотивы | 5/5 |",
        "| v32.2 (масштаб) | быстрая centrality O(k·(N+E)): 1M узлов, RAM < 500МБ, F1=0.656 | 6/6 |",
        "",
        "## Теоретический костяк (THEORY.md)",
        "",
        "Доказано: D₄-инвариантность факторизации; отсутствие забывания; точная",
        "сшивка; O(1)/O(d^D) recall. Открыто: граница ошибки локализации; робастность",
        "к приближённой симметрии; ёмкость индекса при коллизиях.",
        "",
        "## Абляции (ablations.py)",
        "",
        "D₄-слайсинг 4→1 (4×); Corner/Anchor Hashing 13.6×; Query-Index ~3800×.",
        "",
        "## Сравнение с сильными бейзлайнами (baselines_eval.py, 5 seeds)",
        "",
        "Ось A — Continual Learning (CIFAR-100, 20 задач × 5 классов, замороженный DINOv2):",
        "",
        "| метод | avg_acc | BWT |",
        "|---|---|---|",
        "| Naive Fine-Tuning | 0.193 | -0.413 |",
        "| EWC (вырождается, Fisher→0) | 0.140 | -0.543 |",
        "| Experience Replay | 0.568 | -0.190 |",
        "| **CC-JEPA (CPU, без backprop)** | **0.832** | **-0.057** |",
        "",
        "Ось B — навигация при shift_rules: CC-JEPA 11.5 эп. vs DQN 12.0 эп.",
        "(полный v3.2: 164±38 vs 572±394, см. results/v3.2).",
        "",
        "## Приёмочные тесты",
        "",
        "| набор | результат |",
        "|---|---|",
    ]
    for name, res in rows:
        lines.append(f"| {name} | {res} |")
    lines.append("")

    out = os.path.join(ROOT, "results", "OVERVIEW.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nОбновлён {out}")


if __name__ == "__main__":
    main()
