"""Ядро CC-JEPA / Meta-PCN v2.0 для Стенда №1.

Без глобального backprop (в основном цикле запрещён `loss.backward()` и автоград)
и без жёсткой заморозки весов — 100% весов пластичны. Обновления — локальные
правила внутри `torch.no_grad()`.

Отличия от v1.0 (лечение трёх дефектов):
  * Encoder — детерминированное отбеливание (per-feature std-нормировка + tanh)
    + ортогональные слои Хаусхолдера; обучается ИСКЛЮЧИТЕЛЬНО через 3-слойную
    голову Inverse Dynamics Model (IDM) методом Direct Feedback Alignment (DFA).
  * WorldModel — вентильный двухшкальный каскад весов W_eff = W_slow + W_fast
    (Benna-Fusi-подобная метапластичность): быстрые веса адаптируются к смене
    правил, медленные защищают базовую геометрию через вентиль по ошибке.
  * SelfReplay — синтетические переходы из реальных стартов фильтруются по
    принадлежности к многообразию (cosine к резервуару) с анниллингом доли.
  * Latent MPC — компактный перебор K=64, H_plan=3 + MDL-макросы.
"""

from __future__ import annotations

import itertools
import math

import torch
import torch.nn.functional as F

try:
    from genomic_atom.core.nitinol import HouseholderRotation
except Exception:  # genomic_atom — отдельный проект; CPU-стек самодостаточен
    import torch.nn as nn

    class HouseholderRotation(nn.Module):
        """Локальный фолбэк: произведение рефлекторов Хаусхолдера."""

        def forward(self, x, reflectors):
            for i in range(reflectors.size(-2)):
                v = reflectors[..., i, :]
                x = x - 2.0 * (x * v).sum(dim=-1, keepdim=True) * v
            return x


def _all_seqs(h: int, na: int) -> torch.Tensor:
    return torch.tensor(list(itertools.product(range(na), repeat=h)), dtype=torch.long)


class Encoder:
    def __init__(self, d_in: int, d: int, seed: int = 0, device: str = "cuda",
                 lr: float = 0.0005):
        self.d_in = d_in
        self.d = d
        self.lr = lr
        self.device = device
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.W = (torch.randn(d_in, d, generator=g) * 0.1).to(device)
        gr = torch.Generator(device="cpu").manual_seed(seed + 999)
        self.reflectors = torch.randn(4, d, generator=gr)
        self.reflectors = self.reflectors / (self.reflectors.norm(dim=1, keepdim=True) + 1e-8)
        self.reflectors = self.reflectors.to(device)
        self.rotate = HouseholderRotation()
        self.running_mean = torch.zeros(d, device=device)
        self.running_var = torch.ones(d, device=device)
        self.mom = 0.01

    @torch.no_grad()
    def _components(self, x):
        y = x @ self.W
        if x.shape[0] > 1:
            m = y.mean(dim=0)
            v = y.var(dim=0, unbiased=False)
            self.running_mean = (1 - self.mom) * self.running_mean + self.mom * m
            self.running_var = (1 - self.mom) * self.running_var + self.mom * v
        std = self.running_var.sqrt() + 1e-5
        yn = (y - self.running_mean) / std
        pre = torch.tanh(yn)
        z = self.rotate(pre, self.reflectors)
        return z, pre, std

    @torch.no_grad()
    def forward(self, x):
        z, _, _ = self._components(x)
        return z

    @torch.no_grad()
    def dfa_update(self, x_t, x_tp1, dz_t, dz_tp1):
        z_t, pre_t, std_t = self._components(x_t)
        z_tp1, pre_tp1, std_tp1 = self._components(x_tp1)
        dzp_t = self.rotate(dz_t, self.reflectors)
        dzp_tp1 = self.rotate(dz_tp1, self.reflectors)
        g_t = dzp_t * (1.0 - pre_t * pre_t) / std_t
        g_tp1 = dzp_tp1 * (1.0 - pre_tp1 * pre_tp1) / std_tp1
        B = x_t.shape[0]
        grad = (x_t.t() @ g_t + x_tp1.t() @ g_tp1) / B
        self.W.sub_(self.lr * grad)


class IDM:
    """3-слойная Inverse Dynamics Model, обучаемая Direct Feedback Alignment."""

    def __init__(self, d: int, n_actions: int, seed: int = 0, device: str = "cuda",
                 lr: float = 0.02):
        self.d = d
        self.na = n_actions
        self.lr = lr
        self.device = device
        g = torch.Generator(device="cpu").manual_seed(seed + 11)
        self.W1 = (torch.randn(2 * d, d, generator=g) * 0.1).to(device)
        self.W2 = (torch.randn(d, d, generator=g) * 0.1).to(device)
        self.W3 = (torch.randn(d, n_actions, generator=g) * 0.1).to(device)
        gb = torch.Generator(device="cpu").manual_seed(seed + 22)
        self.B3 = (torch.randn(n_actions, d, generator=gb) * 0.1).to(device)
        self.B2 = (torch.randn(d, d, generator=gb) * 0.1).to(device)
        self.B1 = (torch.randn(d, 2 * d, generator=gb) * 0.1).to(device)

    @torch.no_grad()
    def forward(self, zt, ztp1):
        x = torch.cat([zt, ztp1], dim=-1)
        h1 = torch.relu(x @ self.W1)
        h2 = torch.relu(h1 @ self.W2)
        return h2 @ self.W3

    @torch.no_grad()
    def train_step(self, zt, ztp1, actions):
        B = zt.shape[0]
        x = torch.cat([zt, ztp1], dim=-1)
        h1 = torch.relu(x @ self.W1)
        h2 = torch.relu(h1 @ self.W2)
        out = h2 @ self.W3
        target = F.one_hot(actions.long(), self.na).float()
        e3 = out - target
        self.W3.sub_(self.lr * (h2.t() @ e3) / B)
        d2 = (e3 @ self.B3) * (h2 > 0).float()
        self.W2.sub_(self.lr * (h1.t() @ d2) / B)
        d1 = (d2 @ self.B2) * (h1 > 0).float()
        self.W1.sub_(self.lr * (x.t() @ d1) / B)
        dz = d1 @ self.B1
        return dz[:, :self.d], dz[:, self.d:]


class WorldModel:
    """Мир-модель CC-JEPA-v3.2: билинейное гейтирование + Feasibility Gate + остаток.

    Обучение локальным послойным правилом (без сквозного backprop). Устраняет дефект
    v2.0 (не учит «стена → no-op»):
      * действие подаётся покомпонентным умножением z * Emb(a) (маскирует признаки стены);
      * выход разделён на бинарный Feasibility Gate p_valid и остаточное смещение dZ:
        z_next = z + I[p_valid >= 0.5] * dZ;
      * веса обновляются точным локальным градиентом двухслойной сети с моментом.
    Сохранён вентильный двухшкальный каскад W_eff = W_slow + W_fast.
    """

    def __init__(self, d: int, n_actions: int, seed: int = 0, device: str = "cuda",
                 lr_fast: float = 0.02, lr_slow: float = 0.001, lam: float = 0.05,
                 gate_tau: float = 1.0, eta_b: float = 0.05, spatial_dims: int = 2):
        self.d = d
        self.na = n_actions
        self.device = device
        self.lr_fast = lr_fast
        self.lr_slow = lr_slow
        self.lr_val = 0.05
        self.lam = lam
        self.gate_tau = gate_tau
        self.eta_b = eta_b
        self.spatial_dims = spatial_dims
        g = torch.Generator(device="cpu").manual_seed(seed + 7)
        self.Emb_slow = (torch.randn(n_actions, d, generator=g) * 0.1).to(device)
        self.W1_slow = (torch.randn(d, d, generator=g) * 0.1).to(device)
        self.Wd_slow = (torch.randn(d, d, generator=g) * 0.1).to(device)
        self.Wval = (torch.randn(d, 1, generator=g) * 0.1).to(device)
        self.v_val = torch.zeros(d, 1, device=device)
        self.momentum = 0.9
        self.Emb_fast = torch.zeros(n_actions, d, device=device)
        self.W1_fast = torch.zeros(d, d, device=device)
        self.Wd_fast = torch.zeros(d, d, device=device)

    def _emb(self):
        return self.Emb_slow + self.Emb_fast

    def _W1(self):
        return self.W1_slow + self.W1_fast

    def _Wd(self):
        return self.Wd_slow + self.Wd_fast

    def _Wval(self):
        return self.Wval

    @torch.no_grad()
    def _forward(self, z, a):
        g = z * self._emb()[a.long()]
        h = torch.tanh(g @ self._W1())
        p = torch.sigmoid(h @ self._Wval())
        dz = h @ self._Wd()
        return g, h, p, dz

    @torch.no_grad()
    def predict(self, z, a):
        _, h, p, dz = self._forward(z, a)
        return z + (p > 0.5).float() * dz

    @torch.no_grad()
    def predict_valid(self, z, a):
        _, h, p, dz = self._forward(z, a)
        return p.squeeze(-1)

    @torch.no_grad()
    def update(self, z, a, zt, moved):
        B = z.shape[0]
        g, h, p, dz = self._forward(z, a)
        y_valid = moved.float().unsqueeze(1)
        e_val = p - y_valid
        target = zt - z
        e_delta = dz - target

        resid_err = e_delta.pow(2).sum(dim=-1).sqrt()
        mask = (resid_err < self.gate_tau).float().unsqueeze(1)
        denom = mask.sum().clamp(min=1.0)

        dh = e_val @ self._Wval().t() + e_delta @ self._Wd().t()
        dh_pre = dh * (1.0 - h * h)

        self.v_val.mul_(self.momentum).add_(self.lr_val * (h.t() @ e_val) / B)
        self.Wval.sub_(self.v_val)

        self.Wd_fast.mul_(1 - self.lam).sub_(self.lr_fast * (h.t() @ e_delta) / B)
        self.Wd_slow.sub_(self.lr_slow * (h.t() @ (e_delta * mask)) / denom)

        DeltaW1 = -self.lr_fast * (g.t() @ dh_pre) / B
        self.W1_fast.mul_(1 - self.lam).add_(DeltaW1)
        self.W1_slow.sub_(self.lr_slow * (g.t() @ (dh_pre * mask)) / denom)

        for j in range(self.na):
            idx = (a == j)
            if idx.any():
                gemb = (z[idx] * dh_pre[idx]).mean(0)
                self.Emb_fast[j].mul_(1 - self.lam).sub_(self.lr_fast * gemb)
                self.Emb_slow[j].sub_(self.lr_slow * gemb)

        for w in (self.Emb_fast, self.W1_fast, self.Wd_fast,
                  self.Emb_slow, self.W1_slow, self.Wd_slow, self.Wval):
            torch.nan_to_num(w, nan=0.0, posinf=1e2, neginf=-1e2, out=w)

    def reset_fast(self):
        self.Emb_fast.zero_()
        self.W1_fast.zero_()
        self.Wd_fast.zero_()

    def param_count(self):
        return (self.Emb_slow.numel() + self.W1_slow.numel() + self.Wd_slow.numel()
                + self.Wval.numel())


class AddressHead:
    """Адресная голова: усиливает направление движения в латенте (анти-алиасинг).

    Локальное правило (no-backprop): для подвижных переходов (z_t -> z_{t+1}) вес W
    усиливается вдоль разности dz = z_t - z_{t+1}, что разносит соседние состояния
    в адресном пространстве и не даёт им слиться в один VQ-код.
    """

    def __init__(self, d: int, d_addr: int = 32, seed: int = 0, device: str = "cuda",
                 lr: float = 0.01):
        self.d = d
        self.d_addr = d_addr
        self.lr = lr
        self.device = device
        g = torch.Generator(device="cpu").manual_seed(seed + 777)
        self.W = (torch.randn(d, d_addr, generator=g) * 0.1).to(device)
        for j in range(d_addr):
            n = self.W[:, j].norm()
            if n > 1e-8:
                self.W[:, j] /= n

    @torch.no_grad()
    def forward(self, z):
        v = z @ self.W
        return v / (v.norm(dim=-1, keepdim=True) + 1e-8)

    @torch.no_grad()
    def sep_update(self, z_t, z_tp1, moved):
        m = moved.float().unsqueeze(1)
        if m.sum() < 1:
            return
        dz = (z_t - z_tp1) * m
        v = self.forward(z_t)
        grad = dz.t() @ v / m.sum()
        self.W.add_(self.lr * grad)
        n = self.W.norm(dim=0, keepdim=True).clamp_min(1e-8)
        self.W.div_(n)


class VQCodebook:
    """EMA-VQ кодовая книга с репульсией прототипов (анти-алиасинг).

    Прототипы обновляются EMA по назначенным латентам и отталкиваются друг от друга,
    чтобы min ||e_i - e_j|| оставался выше порога (критерий приёмки v4.0).
    """

    def __init__(self, dim: int, n_codes: int = 512, ema_decay: float = 0.9,
                 device: str = "cuda", seed: int = 0):
        self.dim = dim
        self.n_codes = n_codes
        self.ema_decay = ema_decay
        self.device = device
        g = torch.Generator(device="cpu").manual_seed(seed + 555)
        self.codes = torch.randn(n_codes, dim, generator=g)
        self.codes = self.codes / (self.codes.norm(dim=-1, keepdim=True) + 1e-8)
        self.codes = self.codes.to(device)
        self.usage = torch.zeros(n_codes, device=device)

    @torch.no_grad()
    def assign(self, v):
        vn = v / (v.norm(dim=-1, keepdim=True) + 1e-8)
        sims = vn @ self.codes.t()
        return sims.argmax(dim=-1)

    @torch.no_grad()
    def update(self, v, idx):
        for j in idx.unique().tolist():
            m = idx == j
            vj = v[m].mean(0)
            vj = vj / (vj.norm() + 1e-8)
            self.codes[j] = self.ema_decay * self.codes[j] + (1 - self.ema_decay) * vj
            self.codes[j] = self.codes[j] / (self.codes[j].norm() + 1e-8)
            self.usage[j] = 0.99 * self.usage[j] + 0.01

    @torch.no_grad()
    def repulse(self, thr: float = 0.8):
        sims = self.codes @ self.codes.t()
        eye = torch.eye(self.n_codes, device=self.device, dtype=torch.bool)
        close = (sims > thr) & (~eye)
        if close.any():
            for i, j in close.nonzero(as_tuple=False).tolist():
                ei, ej = self.codes[i], self.codes[j]
                self.codes[i] = ei - (ei @ ej) * ej
                self.codes[i] = self.codes[i] / (self.codes[i].norm() + 1e-8)

    @torch.no_grad()
    def add_code(self, z):
        self.codes[self.usage.argmin()] = z / (z.norm() + 1e-8)
        self.usage[self.usage.argmin()] += 1.0

    @torch.no_grad()
    def min_pairwise_dist(self, active: int):
        c = self.codes[:active]
        if c.shape[0] < 2:
            return 0.0
        sims = c @ c.t()
        eye = torch.eye(c.shape[0], device=self.device, dtype=torch.bool)
        return float((1.0 - (sims * (~eye)).max()).sqrt())


class CognitiveWaveGraph:
    """Когнитивная карта v4.0: VQ place-cells + клоны (конъюнктивная привязка).

    Узлы — индексы VQ-кодовой книги; при алиасинге (переход сдвинул наблюдение, но
    квантование дало тот же код) создаётся клон. Рёбра: воображаемые (0.7*p_valid) и
    реальные (1.0/0.0). Планирование — волновой BFS + любопытство.
    """

    def __init__(self, vq, n_actions: int, n_max: int = 2048, device: str = "cuda"):
        self.vq = vq
        self.na = n_actions
        self.n_max = n_max
        self.device = device
        self.next_node = torch.full((n_max, n_actions), -1, dtype=torch.long, device=device)
        self.edge_conf = torch.zeros(n_max, n_actions, device=device)
        self.visited = torch.zeros(n_max, dtype=torch.bool, device=device)
        self.node_count = torch.zeros(n_max, device=device)
        self.n_nodes = 0

    @torch.no_grad()
    def _new_node(self, code):
        if self.n_nodes >= self.n_max:
            return 0
        n = self.n_nodes
        self.n_nodes += 1
        return n

    @torch.no_grad()
    def quantize(self, z):
        return int(self.vq.assign(z)[0])

    @torch.no_grad()
    def split(self, z):
        self.vq.add_code(z)
        return self._new_node(int(self.vq.assign(z)[0]))

    @torch.no_grad()
    def add_real(self, u, a, v):
        if v == u:
            self.next_node[u, a] = u
            self.edge_conf[u, a] = 0.0
        else:
            self.next_node[u, a] = v
            self.edge_conf[u, a] = 1.0
        self.visited[u] = True
        self.visited[v] = True
        self.node_count[u] += 1

    @torch.no_grad()
    def imagine_node(self, u, z, wm, addr):
        a = torch.arange(self.na, device=self.device)
        zs = z.expand(self.na, -1)
        p = wm.predict_valid(zs, a)
        zn = wm.predict(zs, a)
        v = self.vq.assign(addr.forward(zn))
        for i in range(self.na):
            if self.edge_conf[u, i] >= 1.0:
                continue
            if float(p[i]) >= 0.6:
                self.next_node[u, i] = int(v[i])
                self.edge_conf[u, i] = 0.7 * float(p[i])
            else:
                self.next_node[u, i] = u
                self.edge_conf[u, i] = 0.0

    @torch.no_grad()
    def wavefront(self, goal_idx, hmax: int = 32):
        n = self.n_nodes if self.n_nodes > 0 else 1
        dist = torch.full((self.n_max,), float(hmax + 1), device=self.device)
        dist[goal_idx] = 0.0
        for _ in range(hmax):
            nxt = self.next_node[:n]
            valid = (self.edge_conf[:n] >= 0.4) & (nxt >= 0)
            d_next = dist[nxt.clamp(min=0)]
            cand = torch.where(valid, d_next + 1.0, torch.full_like(d_next, float(hmax + 1)))
            new = cand.min(dim=1).values
            dist[:n] = torch.minimum(dist[:n], new)
        return dist

    @torch.no_grad()
    def plan(self, u, dist):
        nxt = self.next_node[u]
        conf = self.edge_conf[u]
        d = torch.where(conf >= 0.4, dist[nxt], torch.full_like(conf, 1e9))
        return int(d.argmin().item())

    @torch.no_grad()
    def curiosity(self, u, beta: float = 1.0):
        cnt = self.node_count[u]
        count_bonus = 1.0 / (1.0 + cnt).sqrt()
        nxt = self.next_node[u]
        frontier = (self.edge_conf[u] < 0.4).float().mean()
        return count_bonus + beta * frontier

    def on_shift(self):
        self.next_node[self.edge_conf < 1.0] = -1
        self.edge_conf[self.edge_conf < 1.0] = 0.0


class NotchGraph:
    """Граф «зарубок» (graph-first / path-anchored): узел = место, наблюдение = проверка.

    Узлы создаются топологией переходов, а не VQ-словарём:
      * Шаг А — известное ребро u--a-->w согласуется с наблюдением -> перейти в w;
      * Шаг Б — замыкание цикла: наблюдение совпадает с существующим узлом -> сшить;
      * Шаг В — новая «зарубка» (реально новое место).
    Планирование — волновой BFS + frontier-исследование.
    """

    def __init__(self, n_max: int = 2048, n_actions: int = 4, obs_dim: int = 27,
                 device: str = "cuda", tau_merge: float = 0.9):
        self.n_max = n_max
        self.na = n_actions
        self.obs_dim = obs_dim
        self.device = device
        self.tau_merge = tau_merge
        self.n_nodes = 0
        self.o = torch.zeros(n_max, obs_dim, device=device)
        self.next_node = torch.full((n_max, n_actions), -1, dtype=torch.long, device=device)
        self.edge_conf = torch.zeros(n_max, n_actions, device=device)
        self.visited = torch.zeros(n_max, dtype=torch.bool, device=device)
        self.node_count = torch.zeros(n_max, device=device)

    @torch.no_grad()
    def _sims(self, obs):
        obs = obs.reshape(1, -1)
        on = self.o[:self.n_nodes] / (self.o[:self.n_nodes].norm(dim=-1, keepdim=True) + 1e-8)
        obn = obs / (obs.norm(dim=-1, keepdim=True) + 1e-8)
        return obn @ on.t()

    @torch.no_grad()
    def localize(self, obs):
        if self.n_nodes == 0:
            return None, -1.0
        sims = self._sims(obs)[0]
        return int(sims.argmax().item()), float(sims.max().item())

    @torch.no_grad()
    def new_node(self, obs):
        if self.n_nodes >= self.n_max:
            return self.n_nodes - 1
        w = self.n_nodes
        self.o[w] = obs.squeeze(0)
        self.n_nodes += 1
        self.visited[w] = True
        return w

    @torch.no_grad()
    def step(self, u, a, obs_next):
        if self.next_node[u, a] >= 0 and self.edge_conf[u, a] >= 1.0:
            w = int(self.next_node[u, a])
            if self.n_nodes > 0 and self._sims(obs_next)[0][w] >= self.tau_merge:
                self.node_count[w] += 1
                return w
            self.next_node[u, a] = -1
            self.edge_conf[u, a] = 0.0
        if self.n_nodes > 0:
            sims = self._sims(obs_next)[0]
            w = int(sims.argmax().item())
            if sims[w] >= self.tau_merge:
                self.next_node[u, a] = w
                self.edge_conf[u, a] = 1.0
                self.node_count[w] += 1
                self.visited[w] = True
                return w
        if self.n_nodes >= self.n_max:
            return u
        w = self.n_nodes
        self.o[w] = obs_next.squeeze(0)
        self.n_nodes += 1
        self.next_node[u, a] = w
        self.edge_conf[u, a] = 1.0
        self.node_count[w] += 1
        self.visited[w] = True
        return w

    @torch.no_grad()
    def wavefront(self, goal_idx, hmax: int = 48):
        n = self.n_nodes if self.n_nodes > 0 else 1
        dist = torch.full((self.n_max,), float(hmax + 1), device=self.device)
        dist[goal_idx] = 0.0
        for _ in range(hmax):
            nxt = self.next_node[:n]
            valid = (self.edge_conf[:n] >= 0.4) & (nxt >= 0)
            d_next = dist[nxt.clamp(min=0)]
            cand = torch.where(valid, d_next + 1.0, torch.full_like(d_next, float(hmax + 1)))
            new = cand.min(dim=1).values
            dist[:n] = torch.minimum(dist[:n], new)
        return dist

    @torch.no_grad()
    def plan(self, u, dist):
        nxt = self.next_node[u]
        conf = self.edge_conf[u]
        d = torch.where(conf >= 0.4, dist[nxt], torch.full_like(conf, 1e9))
        return int(d.argmin().item())

    @torch.no_grad()
    def frontier(self, u):
        conf = self.edge_conf[u]
        nxt = self.next_node[u]
        unconf = (conf < 0.4) | (nxt < 0)
        if unconf.any():
            return int(unconf.nonzero(as_tuple=False)[0][0])
        return -1

    @torch.no_grad()
    def frontier_plan(self, u, forward_untried, turn_penalty: float = 0.2):
        n = self.n_nodes if self.n_nodes > 0 else 1
        dist = torch.full((self.n_max,), float("inf"), device=self.device)
        first_a = torch.full((self.n_max,), -1, dtype=torch.long, device=self.device)
        dist[u] = 0.0
        queue = [u]
        order = [2, 0, 1]
        while queue:
            cur = queue.pop(0)
            for a in order:
                v = int(self.next_node[cur, a])
                if v >= 0 and self.edge_conf[cur, a] >= 0.4 and dist[v] == float("inf"):
                    c = 1.0 + (turn_penalty if a != 2 else 0.0)
                    dist[v] = dist[cur] + c
                    first_a[v] = a if cur == u else first_a[cur]
                    queue.append(v)
        cand = forward_untried[:n] & (dist[:n] < float("inf"))
        if cand.any():
            idx = cand.nonzero(as_tuple=False).squeeze(-1)
            best = int(idx[dist[idx].argmin()])
            return int(first_a[best])
        return -1

    def on_shift(self):
        self.next_node[self.edge_conf < 1.0] = -1
        self.edge_conf[self.edge_conf < 1.0] = 0.0

    def min_pairwise_dist(self):
        if self.n_nodes < 2:
            return 0.0
        on = self.o[:self.n_nodes]
        d = torch.cdist(on, on)
        eye = torch.eye(self.n_nodes, device=self.device, dtype=torch.bool)
        d = d.masked_fill(eye, float("inf"))
        return float(d.min())


class HERBuffer:
    def __init__(self, capacity: int = 20000, surprise_frac: float = 0.1,
                 d: int = 96, obs_dim: int = 27, device: str = "cuda"):
        self.capacity = capacity
        self.surprise_frac = surprise_frac
        self.obs = torch.zeros(capacity, obs_dim, device=device)
        self.obs_next = torch.zeros(capacity, obs_dim, device=device)
        self.z = torch.zeros(capacity, d, device=device)
        self.a = torch.zeros(capacity, dtype=torch.long, device=device)
        self.zt = torch.zeros(capacity, d, device=device)
        self.surprise = torch.zeros(capacity, device=device)
        self.moved = torch.zeros(capacity, dtype=torch.bool, device=device)
        self.ptr = 0
        self.size = 0

    def add(self, obs, obs_next, z, a, zt, surprise, moved):
        self.obs[self.ptr] = obs
        self.obs_next[self.ptr] = obs_next
        self.z[self.ptr] = z
        self.a[self.ptr] = a
        self.zt[self.ptr] = zt
        self.surprise[self.ptr] = surprise
        self.moved[self.ptr] = moved
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: str):
        if self.size == 0:
            return None
        k = max(1, int(self.size * self.surprise_frac))
        idx = self.surprise[:self.size].topk(k).indices
        idx = idx[torch.randperm(idx.numel())[:batch_size]]
        return self._gather(idx)

    def sample_movable(self, batch_size: int, device: str):
        m = self.moved[:self.size].nonzero(as_tuple=False).squeeze(-1)
        if m.numel() < 8:
            return None
        idx = m[torch.randperm(m.numel())[:batch_size]]
        return self._gather(idx)

    def sample_balanced(self, batch_size: int, device: str):
        m = self.moved[:self.size].nonzero(as_tuple=False).squeeze(-1)
        b = (~self.moved[:self.size]).nonzero(as_tuple=False).squeeze(-1)
        half = batch_size // 2
        if m.numel() < half or b.numel() < half:
            return self.sample(batch_size, device)
        mi = m[torch.randperm(m.numel())[:half]]
        bi = b[torch.randperm(b.numel())[:half]]
        idx = torch.cat([mi, bi])
        return self._gather(idx)

    def _gather(self, idx):
        return (self.z[idx], self.a[idx], self.zt[idx],
                self.obs[idx], self.obs_next[idx], self.moved[idx])

    def __len__(self):
        return self.size


class SelfReplay:
    def __init__(self, capacity: int = 2048, tau_cos: float = 0.9, d: int = 96,
                 device: str = "cuda"):
        self.capacity = capacity
        self.tau_cos = tau_cos
        self.device = device
        self.d = d
        self.buf = torch.zeros(capacity, d, device=device)
        self.size = 0
        self.ptr = 0

    def add(self, z):
        self.buf[self.ptr] = z
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    @torch.no_grad()
    def generate(self, world_model, n, n_actions):
        if self.size < 16:
            return None
        idx = torch.randint(0, self.size, (n,), device="cpu")
        z_t = self.buf[idx]
        a = torch.randint(0, n_actions, (n,), device=self.device)
        zhat = world_model.predict(z_t, a)
        R = self.buf[:self.size]
        Rn = R / (R.norm(dim=1, keepdim=True) + 1e-8)
        zn = zhat / (zhat.norm(dim=1, keepdim=True) + 1e-8)
        maxsim = (zn @ Rn.t()).max(dim=-1).values
        keep = maxsim > self.tau_cos
        if keep.sum() == 0:
            return None
        return z_t[keep], a[keep], zhat[keep], torch.ones(keep.sum(), dtype=torch.bool, device=self.device)


class MDLChunker:
    def __init__(self, n_actions: int = 4, k_min: int = 4, min_len: int = 4,
                 max_len: int = 6, purity_thr: float = 0.8, device: str = "cuda"):
        self.n_actions = n_actions
        self.k_min = k_min
        self.min_len = min_len
        self.max_len = max_len
        self.purity_thr = purity_thr
        self.device = device
        self.stats = {}
        self.macros = {}

    def _fp(self, pos) -> int:
        return int(pos[0].item() // 2) * 4 + int(pos[1].item() // 2)

    def observe_episode(self, actions, positions):
        pc = torch.stack(positions).cpu().long()
        L = len(actions)
        for m in range(self.min_len, self.max_len + 1):
            for i in range(L - m + 1):
                seq = tuple(int(a) for a in actions[i:i + m])
                s_fp = int(pc[i, 0].item()) // 2 * 4 + int(pc[i, 1].item()) // 2
                e_fp = int(pc[i + m, 0].item()) // 2 * 4 + int(pc[i + m, 1].item()) // 2
                st = self.stats.setdefault(seq, {"count": 0, "out": {}, "held": {}})
                st["count"] += 1
                key = (s_fp, e_fp)
                st["out"][key] = st["out"].get(key, 0) + 1
                if st["count"] % 2 == 1:
                    st["held"][key] = st["held"].get(key, 0) + 1

    def crystallize(self):
        new_macros = []
        for seq, st in self.stats.items():
            if seq in self.macros:
                continue
            cnt = st["count"]
            if cnt < self.k_min:
                continue
            m = len(seq)
            L_raw = m * math.log2(self.n_actions)
            L_macro = math.log2(self.n_actions)
            penalty = (m / 2.0) * math.log2(cnt + 1.0)
            if L_raw - L_macro - penalty <= 0:
                continue
            if not st["out"]:
                continue
            total = sum(st["out"].values())
            best_key, best_val = max(st["out"].items(), key=lambda kv: kv[1])
            purity = best_val / total
            held_total = sum(st["held"].values())
            held_best = st["held"].get(best_key, 0)
            held_purity = held_best / held_total if held_total > 0 else 0.0
            if purity < self.purity_thr or held_purity < self.purity_thr * 0.75:
                continue
            self.macros[seq] = {"start_fp": best_key[0], "end_fp": best_key[1],
                                "uses": 0, "active": True}
            new_macros.append(seq)
        return new_macros

    def lookup(self, pos):
        p = pos.cpu()
        fp = int(p[0].item()) // 2 * 4 + int(p[1].item()) // 2
        for seq, info in self.macros.items():
            if info["active"] and info["start_fp"] == fp:
                return list(seq)
        return None

    def num_macros(self):
        return len(self.macros)


class CCJEPAAgentV2:
    name = "CC-JEPA-v2"

    def __init__(self, env, d: int = 96, seed: int = 0, train_interval: int = 8,
                 device: str = "cuda", h_plan: int = 3, self_replay: bool = True,
                 gated: bool = True, replay_anneal_steps: int = 4000):
        self.env = env
        self.d = d
        self.device = device
        self.d_in = env.state_dim
        self.train_interval = train_interval
        self.h_plan = h_plan
        self.gamma = 0.05
        self.encoder = Encoder(self.d_in, d, seed, device)
        self.idm = IDM(d, env.n_actions, seed, device)
        self.wm = WorldModel(d, env.n_actions, seed, device,
                             gate_tau=1.0 if gated else 1e9)
        self.graph = NotchGraph(n_max=2048, n_actions=env.n_actions,
                                obs_dim=self.d_in, device=device, tau_merge=0.99)
        self.buffer = HERBuffer(d=d, obs_dim=self.d_in, device=device)
        self.self_replay = SelfReplay(d=d, device=device) if self_replay else None
        self.chunker = MDLChunker(env.n_actions, device=device)
        self._mpc_seqs = _all_seqs(h_plan, env.n_actions).to(device)
        self._step = 0
        self._ep_actions = []
        self._ep_positions = []
        self._last_success = False
        self._cache = None
        self._macro_queue = []
        self.replay_anneal_steps = replay_anneal_steps
        self.heldout = []
        self._last_pos = None
        self._stuck = 0
        self._blocked = {}
        self._u = None

    def _state_obs(self, pos):
        return self.env.encode_state(pos)

    def reset(self):
        self._ep_actions = []
        self._ep_positions = []
        self._last_success = False
        self._cache = None
        self._macro_queue = []
        self._last_pos = None
        self._stuck = 0
        self._blocked = {}
        self._u = None

    @torch.no_grad()
    def _plan_graph(self, pos, goal):
        u = self._u
        if u is None:
            u, _ = self.graph.localize(self._state_obs(pos))
            if u is None:
                u = self.graph.new_node(self._state_obs(pos))
            self._u = u
        g, gs = self.graph.localize(self._state_obs(goal))
        if g is None or gs < self.graph.tau_merge:
            g = self.graph.new_node(self._state_obs(goal))
        dist = self.graph.wavefront(g)

        nxt = self.graph.next_node[u]
        conf = self.graph.edge_conf[u]
        d = torch.where(conf >= 0.4, dist[nxt], torch.full_like(conf, 1e9))
        cell = tuple(int(p) for p in pos.tolist())
        for b in self._blocked.get(cell, set()):
            d[b] = 1e9

        if dist[u] >= 1e9:
            f = self.graph.frontier(u)
            if f >= 0:
                return f
        return int(d.argmin().item())

    @torch.no_grad()
    def act(self, pos, goal, epsilon: float):
        if self._macro_queue:
            return self._macro_queue.pop(0)
        if self._last_pos is not None and torch.equal(pos, self._last_pos):
            self._stuck += 1
        else:
            self._stuck = 0
        self._last_pos = pos.clone()
        if self._stuck >= 3:
            self._cache = None
            return int(torch.randint(0, self.env.n_actions, (1,)).item())
        if torch.rand(1).item() < epsilon:
            self._cache = None
            return int(torch.randint(0, self.env.n_actions, (1,)).item())
        return self._plan_graph(pos, goal)

    @torch.no_grad()
    def step_update(self, pos, goal, action, next_pos, reward, done):
        obs = self._state_obs(pos)
        obs_next = self._state_obs(next_pos)
        if self._cache is not None:
            z, _, _ = self._cache
            self._cache = None
        else:
            z = self.encoder.forward(obs)
        zn = self.encoder.forward(obs_next)
        a = torch.tensor([action], device=self.device)
        zhat = self.wm.predict(z, a).squeeze(0)
        surprise = float((zhat - zn.squeeze(0)).pow(2).sum())
        moved = bool((obs_next - obs).abs().sum() > 0)
        if not moved:
            cell = tuple(int(p) for p in pos.tolist())
            self._blocked.setdefault(cell, set()).add(int(action))
        self.buffer.add(obs.squeeze(0), obs_next.squeeze(0), z.squeeze(0), action,
                        zn.squeeze(0), surprise, moved)
        if self.self_replay is not None:
            self.self_replay.add(z.squeeze(0))
        if len(self.heldout) < 512:
            self.heldout.append((z.squeeze(0), action, zn.squeeze(0)))
        if self._u is None:
            self._u, _ = self.graph.localize(obs)
            if self._u is None:
                self._u = self.graph.new_node(obs)
        self._u = self.graph.step(self._u, action, obs_next)
        self._ep_actions.append(int(action))
        self._ep_positions.append(pos.clone())
        self._step += 1
        if done:
            self._last_success = True
        if self._step % self.train_interval == 0 and len(self.buffer) >= 64:
            self._train()

    def episode_end(self):
        if self._ep_positions:
            self._ep_positions.append(self._ep_positions[-1].clone())
        if self._last_success and len(self._ep_actions) >= self.chunker.min_len:
            self.chunker.observe_episode(self._ep_actions, self._ep_positions)

    @torch.no_grad()
    def _train(self):
        batch_idm = self.buffer.sample_movable(128, self.device)
        if batch_idm is not None:
            z_i, a_i, zt_i, obs_i, obs_next_i, moved_i = batch_idm
            dz_t, dz_tp1 = self.idm.train_step(z_i, zt_i, a_i)
            self.encoder.dfa_update(obs_i, obs_next_i, dz_t, dz_tp1)

        batch = self.buffer.sample_balanced(64, self.device)
        if batch is not None:
            z, a, zt, obs, obs_next, moved = batch
            self.wm.update(z, a, zt, moved)

            frac = min(0.5, self._step / self.replay_anneal_steps)
            if self.self_replay is not None and frac > 0.0 and self._step % 32 == 0:
                syn = self.self_replay.generate(self.wm, 64, self.env.n_actions)
                if syn is not None:
                    zs, as_, zts, ms = syn
                    if zs.shape[0] >= 8:
                        self.wm.update(zs, as_, zts, ms)

    def crystallize(self):
        return self.chunker.crystallize()

    def on_shift(self):
        self.wm.reset_fast()
        self.graph.on_shift()
        self._blocked = {}
        self._u = None

    def param_count(self):
        return self.encoder.W.numel() + self.wm.param_count() + \
            self.idm.W1.numel() + self.idm.W2.numel() + self.idm.W3.numel()
