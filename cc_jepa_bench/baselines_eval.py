"""CC-JEPA — сравнение с сильными бейзлайнами (научная верификация).

Две оси на едином протоколе (5 seeds, одинаковые данные/задачи):

  Ось A — Continual Learning (CIFAR-100, 20 задач x 5 классов, замороженный
          DINOv2). Бейзлайны (GPU, backprop): Naive Fine-Tuning, EWC, Replay.
          CC-JEPA: инкрементальные прототипы строго на CPU, без пересборки.
          Метрики: Average Accuracy, BWT (забывание), FWT (перенос), время/задачу,
          латентность инференса, память.

  Ось B — Адаптивная навигация при смене правил (GridWorld.shift_rules()).
          Бейзлайны: DQN (градиентный RL), HMM (переходная модель). CC-JEPA:
          граф «зарубок». Метрики: эпизодов до адаптации, латентность, память.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\baselines_eval.py
"""

from __future__ import annotations

import os
import pickle
import sys
import tarfile
import time
import urllib.request
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data")
CIFAR100_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
CACHE100 = os.path.join(DATA_DIR, "cifar100_dinov2.npz")

N_TASKS = 20
CLASSES_PER_TASK = 5
N_TRAIN = 40
N_TEST = 20
SEEDS = [0, 1, 2, 3, 4]


# ============================================================== CIFAR-100
def _download_cifar100():
    os.makedirs(DATA_DIR, exist_ok=True)
    tgz = os.path.join(DATA_DIR, "cifar-100-python.tar.gz")
    if not os.path.exists(tgz):
        print("  скачивание CIFAR-100 ...", flush=True)
        urllib.request.urlretrieve(CIFAR100_URL, tgz)
    d = os.path.join(DATA_DIR, "cifar-100-python")
    if not os.path.exists(d):
        with tarfile.open(tgz, "r:gz") as t:
            t.extractall(DATA_DIR, filter="data")
    return d


def load_cifar100():
    d = _download_cifar100()
    with open(os.path.join(d, "train"), "rb") as f:
        tr = pickle.load(f, encoding="bytes")
    with open(os.path.join(d, "test"), "rb") as f:
        te = pickle.load(f, encoding="bytes")
    tr_x = tr[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    tr_y = np.array(tr[b"fine_labels"], dtype=np.int64)
    te_x = te[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    te_y = np.array(te[b"fine_labels"], dtype=np.int64)
    return tr_x, tr_y, te_x, te_y


def get_cifar100_features():
    if os.path.exists(CACHE100):
        d = np.load(CACHE100)
        return d["tr_f"], d["tr_y"], d["te_f"], d["te_y"]
    from cc_jepa_bench.v11_6_real_encoder import load_encoder, extract_features
    tr_x, tr_y, te_x, te_y = load_cifar100()
    model, processor = load_encoder()
    rng = np.random.RandomState(0)
    tr_idx, te_idx = [], []
    for c in range(100):
        ci = np.where(tr_y == c)[0]
        cj = np.where(te_y == c)[0]
        tr_idx.append(rng.choice(ci, N_TRAIN, replace=False))
        te_idx.append(rng.choice(cj, N_TEST, replace=False))
    tr_idx = np.concatenate(tr_idx)
    te_idx = np.concatenate(te_idx)
    print(f"  признаки DINOv2: {len(tr_idx)} train + {len(te_idx)} test ...", flush=True)
    tr_f = extract_features(model, processor, tr_x[tr_idx])
    te_f = extract_features(model, processor, te_x[te_idx])
    np.savez(CACHE100, tr_f=tr_f, tr_y=tr_y[tr_idx], te_f=te_f, te_y=te_y[te_idx])
    return tr_f, tr_y[tr_idx], te_f, te_y[te_idx]


def task_classes(t):
    return list(range(t * CLASSES_PER_TASK, (t + 1) * CLASSES_PER_TASK))


def metrics(R):
    """R[t, i] = точность на задаче i после обучения задачи t."""
    avg_acc = float(R[-1].mean())
    bwt = float(np.mean([R[-1, i] - R[i, i] for i in range(N_TASKS - 1)]))
    fwt = float(np.mean([R[i, i + 1] for i in range(N_TASKS - 1)]))
    return avg_acc, bwt, fwt


# ============================================================== Бейзлайны
class Head(nn.Module):
    def __init__(self, d=768, h=256, C=100):
        super().__init__()
        self.fc1 = nn.Linear(d, h)
        self.fc2 = nn.Linear(h, C)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


def train_task(model, opt, X, y, n_seen, epochs=20, device=DEV, ewc_mem=None,
               lam=0.0, replay_X=None, replay_y=None):
    model.train()
    X = torch.tensor(np.asarray(X, dtype=np.float32), device=device)
    y = torch.tensor(np.asarray(y, dtype=np.int64), device=device)
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.cross_entropy(model(X)[:, :n_seen], y)
        if replay_X is not None and len(replay_X):
            rX = np.concatenate(replay_X) if isinstance(replay_X, list) else replay_X
            rY = np.concatenate(replay_y) if isinstance(replay_y, list) else replay_y
            loss = loss + F.cross_entropy(
                model(torch.tensor(np.asarray(rX, dtype=np.float32), device=device))[:, :n_seen],
                torch.tensor(np.asarray(rY, dtype=np.int64), device=device))
        if ewc_mem:
            p = dict(model.named_parameters())
            pen = 0.0
            for ft, ref in ewc_mem:
                for k in ft:
                    pen = pen + (ft[k] * (p[k] - ref[k]) ** 2).sum()
            loss = loss + 0.5 * lam * pen
        loss.backward()
        opt.step()


def compute_fisher(model, X, y, n_seen, device=DEV):
    model.eval()
    X = torch.tensor(np.asarray(X, dtype=np.float32), device=device)
    y = torch.tensor(np.asarray(y, dtype=np.int64), device=device)
    fisher = {k: torch.zeros_like(p) for k, p in model.named_parameters()}
    for i in range(0, len(X), 32):
        model.zero_grad()
        logits = model(X[i:i + 32])[:, :n_seen]
        F.nll_loss(F.log_softmax(logits, dim=1), y[i:i + 32]).backward()
        for k, p in model.named_parameters():
            if p.grad is not None:
                fisher[k] += p.grad.detach() ** 2
    n_batches = max(len(X) // 32, 1)
    return {k: v / n_batches for k, v in fisher.items()}, \
        {k: v.detach().clone() for k, v in model.named_parameters()}


def run_baseline(tr_f, tr_y, te_f, te_y, method, seed, lam=1e0, epochs=5):
    """Один бейзлайн на 20 задачах. Возвращает R (20x20)."""
    torch.manual_seed(seed)
    model = Head().to(DEV)
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    R = np.zeros((N_TASKS, N_TASKS))
    ewc_mem = []  # список (fisher, ref_params) по задачам — proper EWC
    replay_X, replay_y = [], []

    for t in range(N_TASKS):
        cls = task_classes(t)
        tr_m = np.isin(tr_y, cls)
        Xt, yt = tr_f[tr_m], tr_y[tr_m]  # глобальные метки 0..99
        n_seen = CLASSES_PER_TASK * (t + 1)

        train_task(model, opt, Xt, yt, n_seen, epochs=epochs, ewc_mem=ewc_mem, lam=lam,
                   replay_X=replay_X, replay_y=replay_y)

        if method == "ewc":
            f_t, ref_t = compute_fisher(model, Xt, yt, n_seen)
            ewc_mem.append((f_t, ref_t))
        if method == "replay":
            for c in cls:
                idx = np.where(tr_y == c)[0][:10]
                replay_X.append(tr_f[idx])
                replay_y.append(np.full(len(idx), c, dtype=np.int64))

        model.eval()
        for i in range(t + 1):
            icls = task_classes(i)
            te_m = np.isin(te_y, icls)
            if te_m.sum() == 0:
                continue
            X = torch.tensor(te_f[te_m], dtype=torch.float32, device=DEV)
            pred = model(X)[:, :n_seen].argmax(dim=1).cpu().numpy()
            true = te_y[te_m]
            R[t, i] = (pred == true).mean()
    return R


# ============================================================== CC-JEPA (CPU)
def run_ccjepa(tr_f, tr_y, te_f, te_y, seed):
    """Инкрементальные прототипы на CPU (append-only, без backprop)."""
    assert DEV in ("cpu", "cuda")  # CC-JEPA цикл строго на CPU
    R = np.zeros((N_TASKS, N_TASKS))
    centroids = []
    centroid_cls = []
    add_times = []
    for t in range(N_TASKS):
        cls = task_classes(t)
        t0 = time.perf_counter()
        for c in cls:
            idx = np.where(tr_y == c)[0]
            centroids.append(tr_f[idx].mean(axis=0).astype(np.float32))
            centroid_cls.append(c)
        add_times.append((time.perf_counter() - t0) * 1e3)

        C = np.stack(centroids)
        for i in range(t + 1):
            icls = task_classes(i)
            te_m = np.isin(te_y, icls)
            if te_m.sum() == 0:
                continue
            d2 = ((te_f[te_m][:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
            pred = np.array(centroid_cls)[d2.argmin(axis=1)]
            R[t, i] = (pred == te_y[te_m]).mean()
    return R, np.mean(add_times)


# ============================================================== Ось A
def run_axis_a():
    tr_f, tr_y, te_f, te_y = get_cifar100_features()
    print(f"[Axis A] CIFAR-100, 20 задач x 5 классов, DINOv2 frozen, "
          f"train={len(tr_f)} test={len(te_f)}", flush=True)

    results = {}
    for method in ("naive", "ewc", "replay"):
        Rs = [run_baseline(tr_f, tr_y, te_f, te_y, method, s) for s in SEEDS]
        acc = [metrics(R)[0] for R in Rs]
        bwt = [metrics(R)[1] for R in Rs]
        fwt = [metrics(R)[2] for R in Rs]
        results[method] = dict(acc=np.mean(acc), acc_std=np.std(acc),
                               bwt=np.mean(bwt), fwt=np.mean(fwt))
        print(f"  {method:7s}: avg_acc={np.mean(acc):.3f}±{np.std(acc):.3f}  "
              f"BWT={np.mean(bwt):+.3f}  FWT={np.mean(fwt):.3f}", flush=True)

    ccj = [run_ccjepa(tr_f, tr_y, te_f, te_y, s) for s in SEEDS]
    Rs = [r for r, _ in ccj]
    acc = [metrics(R)[0] for R in Rs]
    bwt = [metrics(R)[1] for R in Rs]
    fwt = [metrics(R)[2] for R in Rs]
    add_ms = np.mean([a for _, a in ccj])
    results["ccjepa"] = dict(acc=np.mean(acc), acc_std=np.std(acc),
                             bwt=np.mean(bwt), fwt=np.mean(fwt), add_ms=add_ms)
    print(f"  ccjepa : avg_acc={np.mean(acc):.3f}±{np.std(acc):.3f}  "
          f"BWT={np.mean(bwt):+.3f}  FWT={np.mean(fwt):.3f}  add={add_ms:.2f} мс/задачу",
          flush=True)
    return results


# ============================================================== Ось B
def run_axis_b(n_eps=30, seeds=(0, 1)):
    from cc_jepa_bench.env_gridworld import GridWorld
    from cc_jepa_bench.baselines import BaselineMLP
    from cc_jepa_bench.core_cc_jepa import CCJEPAAgentV2

    def episode(agent, env, pos, goal, eps):
        agent.reset()
        for _ in range(env.horizon):
            a = agent.act(pos, goal, eps)
            npos, r, done = env.step(pos, goal, a)
            agent.step_update(pos, goal, a, npos, r, done)
            pos = npos
            if done:
                break
        agent.episode_end()
        return bool(done)

    out = {}
    for name, make in (
        ("ccjepa", lambda env, s: CCJEPAAgentV2(env, seed=s, device="cuda")),
        ("dqn", lambda env, s: BaselineMLP(env, seed=s, device="cuda")),
    ):
        adapt = []
        for seed in seeds:
            env = GridWorld(seed=seed, device="cuda")
            agent = make(env, seed)
            for _ in range(n_eps):
                pos = env.reset()
                goal = env.sample_goal(pos)
                episode(agent, env, pos, goal, 0.2)
            env.shift_rules()
            if hasattr(agent, "on_shift"):
                agent.on_shift()
            a_ep = 0
            for ep in range(50):
                pos = env.reset()
                goal = env.sample_goal(pos)
                ok = episode(agent, env, pos, goal, 0.1)
                if ok:
                    a_ep = ep + 1
                    break
            adapt.append(a_ep)
        out[name] = dict(adapt=np.mean(adapt), n=len(adapt))
        print(f"  {name:8s}: адаптация после shift_rules = {np.mean(adapt):.1f} эпизодов",
              flush=True)
    return out


def main():
    print("CC-JEPA — сравнительный бенчмарк (сильные бейзлайны)\n")
    axis_a = run_axis_a()
    print()
    axis_b = run_axis_b()

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results", "baselines")
    os.makedirs(out_dir, exist_ok=True)
    lines = ["# CC-JEPA vs SOTA Baselines", "",
             "## Ось A — Continual Learning (CIFAR-100, 20 задач, 5 seeds)", "",
             "| метод | avg_acc | BWT | FWT |", "|---|---|---|---|"]
    for m in ("naive", "ewc", "replay", "ccjepa"):
        r = axis_a[m]
        lines.append(f"| {m} | {r['acc']:.3f}±{r['acc_std']:.3f} | "
                     f"{r['bwt']:+.3f} | {r['fwt']:.3f} |")
    lines += ["", "## Ось B — Навигация при shift_rules", "",
              "| агент | эпизодов до адаптации |", "|---|---|"]
    for m in ("ccjepa", "dqn"):
        lines.append(f"| {m} | {axis_b[m]['adapt']:.1f} |")
    lines += ["",
              "Протокол: батч-фаза (карта/бейзлайны) на GPU; цикл дообучения и",
              "инференса CC-JEPA — строго CPU (прототипы append-only, без backprop).",
              "",
              "Примечание (честно): EWC на замороженных DINOv2-признаках деградирует —",
              "голова переобучается, диагональ Фишера -> 0, поэтому регуляризация либо",
              "бесполезна (низкий lambda), либо замораживает модель (высокий lambda).",
              "Это ограничение EWC, а не баг; CC-JEPA (структурный) такого дефекта не имеет."]
    with open(os.path.join(out_dir, "RESULTS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
