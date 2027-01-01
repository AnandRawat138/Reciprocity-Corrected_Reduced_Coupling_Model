import math, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.physics.vie import *

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def case(ny=24, nx=40, kh=0.3, lossy=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    chi = (1 + 3 * torch.rand(1, ny, nx, generator=g, dtype=torch.float64)) * (torch.rand(1, ny, nx, generator=g) > .5)
    chi = chi.to(torch.complex128) * (1 - (0.05j if lossy else 0))
    return VIE(chi.to(DEV), [kh], torch.complex128)


def test_matvec_matches_dense():
    op = case(); m, iy, ix = op.dense()
    w = torch.randn(1, 3, op.ny, op.nx, dtype=torch.complex128, device=DEV) * op.mask
    assert torch.allclose(op.A(w)[0][:, iy, ix], (m @ w[0][:, iy, ix].T).T, atol=1e-10)


def test_complex_symmetry_and_reciprocity():
    op = case(); m, *_ = op.dense()
    assert torch.allclose(m, m.T, atol=1e-12)
    b = op.plane(torch.linspace(0, 2 * math.pi, 9)[:-1]); S = scattering_matrix(b, solve_dense(op, b), op.kh)
    assert (S - S.transpose(1, 2)).abs().max() < 1e-9 * S.abs().max()


def mie_error(n):
    R = 1.0; h = 2.2 * R / n; ka = 2.0; kh = ka * h
    c = (np.arange(n) - (n - 1) / 2) * h
    ss = (np.arange(8) - 3.5) / 8 * h   # sub-cell averaged permittivity at the rim
    X = c[:, None] + ss[None]
    inside = (X[None, :, None, :] ** 2 + X[:, None, :, None] ** 2 <= R * R).mean((-1, -2))
    op = VIE(torch.tensor(2.0 * inside[None], dtype=torch.complex128, device=DEV), [kh], torch.complex128)
    phi = np.linspace(0, 2 * np.pi, 37)[:-1]
    w = solve_dense(op, op.plane(torch.zeros(1)))
    S = (bil(op.plane(torch.tensor(phi + np.pi)), w)[0, :, 0] * float(ff_scale(kh))).cpu().numpy()
    ex = mie_dielectric_amplitude(ka, 3.0, phi)
    return np.linalg.norm(S - ex) / np.linalg.norm(ex)


def test_mie_convergence():
    e = [mie_error(n) for n in (12, 24, 48)]
    print("Mie relative errors", e)
    assert e[2] < 0.01 and e[0] > 2 * e[1] > 3 * e[2]


def test_optical_theorem():
    """Lossless: total scattered power equals extinction."""
    op = case(lossy=False); th = torch.arange(256, dtype=torch.float64) * 2 * math.pi / 256
    w = solve_dense(op, op.plane(torch.zeros(1)))
    f = bil(op.plane(th + math.pi), w)[0, :, 0] * float(ff_scale(op.kh[0]))
    psca = (f.abs() ** 2).mean() / 4; pext = -f[0].imag
    assert abs(psca / pext - 1) < 1e-9, (psca, pext)


def test_gpu_kernel():
    a = green_kernel(0.3, 16, 40); b = green_kernel_torch([0.3], 16, 40, DEV)[0].cpu().numpy()
    assert np.abs(a - b).max() < 1e-6 * np.abs(a).max()
