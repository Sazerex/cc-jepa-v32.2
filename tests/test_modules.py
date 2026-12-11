"""Смоук-тест «Золотого Ядра»: чистые модули + GenomicAtom на фейк-бекбоне.

Запуск:  .venv\\Scripts\\python.exe tests\\test_modules.py
Не требует transformers и скачивания модели — проверяет только новую
архитектуру (FSQ, Нитинол, Зеркало, Latent Loop, Конденсатор, Словарь,
Плазмида) на реальном GPU (sm_120).
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from genomic_atom.config import CoreConfig
from genomic_atom.core.diode import SemanticDiode
from genomic_atom.core.fsq import FSQ
from genomic_atom.core.latent_loop import LatentLoop
from genomic_atom.core.mirror import ProprioceptionProbe
from genomic_atom.core.model import GenomicAtom
from genomic_atom.core.nitinol import HouseholderRotation, Nitinol
from genomic_atom.memory.condenser import HebbianCondenser
from genomic_atom.memory.dictionary import AccordDictionary
from genomic_atom.memory.plasmid import Plasmid

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def close(a: torch.Tensor, b: torch.Tensor, tol: float = 1e-4) -> bool:
    return bool(torch.allclose(a, b, atol=tol, rtol=tol))


def test_fsq():
    fsq = FSQ(levels=4)
    x = torch.randn(4, 8, requires_grad=True)
    y = fsq(x)
    assert y.shape == x.shape
    # ровно 4 дискретных уровня {-1, -1/3, 1/3, 1}
    assert torch.unique(y).numel() <= 4
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_householder_orthogonality():
    d, k = 32, 8
    rot = HouseholderRotation()
    v = torch.randn(3, k, d)
    v = v / v.norm(dim=-1, keepdim=True)
    # строим полную матрицу R и проверяем R R^T = I
    R = torch.eye(d).repeat(3, 1, 1)
    for i in range(k):
        vi = v[:, i, :].unsqueeze(-1)  # (3, d, 1)
        P = torch.eye(d) - 2.0 * vi @ vi.transpose(-2, -1)
        R = R @ P
    I = torch.eye(d).unsqueeze(0)
    assert close(R @ R.transpose(-2, -1), I, tol=1e-3)
    # норма вектора сохраняется
    x = torch.randn(3, d)
    xr = rot(x, v)
    assert close(x.norm(dim=-1), xr.norm(dim=-1), tol=1e-3)


def test_nitinol():
    d = 64
    nit = Nitinol(d, n_reflectors=8, bottleneck=32).to(DEV)
    chord = torch.randn(2, d, device=DEV)
    refl = nit(chord)
    assert refl.shape == (2, 8, d)
    assert close(refl.norm(dim=-1), torch.ones(2, 8, device=DEV), tol=1e-4)
    x = torch.randn(2, d, device=DEV)
    xr = nit.rotate_activations(x, chord)
    assert close(x.norm(dim=-1), xr.norm(dim=-1), tol=1e-3)


def test_diode():
    d = 64
    diode = SemanticDiode(d).to(DEV)
    x = torch.randn(2, d, device=DEV)
    out = diode(x)
    assert out.shape == x.shape
    assert out.abs().max().item() <= x.abs().max().item() * 2  # gate в [0,1]


def test_mirror():
    d = 64
    mirror = ProprioceptionProbe(d).to(DEV)
    h = torch.randn(2, d, device=DEV)
    h_same = h.clone()
    energy, stop = mirror(h, h_same)
    assert energy.shape == ()
    assert stop.shape == (2,)
    assert bool(stop.all())  # идентичные состояния -> зацикливание


def test_latent_loop():
    d = 64
    loop = LatentLoop(d, n_iters=6).to(DEV)
    fsq = FSQ(4)
    nit = Nitinol(d, 8, 32).to(DEV)
    mirror = ProprioceptionProbe(d, stagnation_threshold=0.999).to(DEV)
    h = torch.randn(2, d, device=DEV)
    refined, energies = loop(h, fsq, nit, mirror)
    assert refined.shape == (2, d)
    assert 0 < len(energies) <= 6
    assert all(torch.isfinite(torch.tensor(e)) for e in energies)


def test_condenser():
    d = 64
    cond = HebbianCondenser(d, dim=32, eta=0.01).to(DEV)
    x = torch.randn(4, d, device=DEV)
    cond.reset()
    cond.write(x)
    out = cond.read(x)
    assert out.shape == (4, d)
    cond.reset()
    assert cond.W_fast.abs().sum().item() == 0.0


def test_dictionary():
    dic = AccordDictionary()
    e1 = torch.randn(8)
    e2 = torch.randn(8)
    dic.add("pattern A", e1)
    dic.add("pattern B", e2)
    hits = dic.retrieve(e1, top_k=1)
    assert hits == ["pattern A"]
    assert len(dic) == 2
    assert AccordDictionary().retrieve(torch.zeros(8)) == []


def test_plasmid(tmp_path="plasmids/_test.pt"):
    d = 64
    p = Plasmid(d, d, rank=8).to(DEV)
    x = torch.randn(2, d, device=DEV)
    assert p(x).shape == (2, d)
    os.makedirs(os.path.dirname(tmp_path), exist_ok=True)
    p.save(tmp_path)
    p2 = Plasmid(d, d, rank=8).to(DEV)
    p2.load(tmp_path)
    assert close(p(x).detach(), p2(x).detach())


class FakeBackbone(nn.Module):
    def __init__(self, d: int = 64, vocab: int = 100):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d)
        self.embed = nn.Embedding(vocab, d)
        self.proj = nn.Linear(d, d)

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False):
        x = self.embed(input_ids)
        x = self.proj(x)
        return SimpleNamespace(last_hidden_state=x)


def test_genomic_atom():
    cfg = CoreConfig()
    backbone = FakeBackbone(d=64).to(DEV)
    atom = GenomicAtom(backbone, cfg)
    ids = torch.randint(0, 100, (2, 5), device=DEV)
    mask = torch.ones(2, 5, device=DEV)
    energies, loops, refined = atom.think(ids, mask)
    assert refined.shape == (2, 64)
    assert loops <= cfg.latent_loops
    assert len(energies) == loops


def main() -> None:
    print(f"device = {DEV}  ({torch.cuda.get_device_name(0) if DEV == 'cuda' else 'cpu'})\n")
    for name, fn in [
        ("FSQ (4 уровня, STE)", test_fsq),
        ("HouseholderRotation (ортогональность)", test_householder_orthogonality),
        ("Nitinol (поворот, норма)", test_nitinol),
        ("SemanticDiode (GLU)", test_diode),
        ("ProprioceptionProbe (Зеркало)", test_mirror),
        ("LatentLoop (квантовый цикл)", test_latent_loop),
        ("HebbianCondenser (fast weights)", test_condenser),
        ("AccordDictionary (словарь-декодер)", test_dictionary),
        ("Plasmid (LoRA save/load)", test_plasmid),
        ("GenomicAtom (сборка на фейк-бекбоне)", test_genomic_atom),
    ]:
        check(name, fn)

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\n{'=' * 60}")
    for name, ok, msg in RESULTS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -> {msg}" if not ok else ""))
    print(f"{'=' * 60}")
    print(f"ИТОГО: {passed}/{len(RESULTS)} пройдено")
    if passed != len(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
