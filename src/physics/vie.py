"""2-D TM_z volume-integral (contrast-source) operator, complex symmetric by construction.

Time convention exp(+j w t).  Unknown: contrast source w = chi * E_z, chi = eps_r - 1.
On scatterer cells:            w/chi - k^2 (G * w) = E_inc          i.e.  A(mu) w = b
with G = -(j/4) H0^(2)(k rho) averaged over the equal-area disk (Richmond, 1965).
Uniform square cells make G symmetric Toeplitz, hence A = A^T (no conjugation) even with loss.
Cells with chi = 0 carry w = 0; all vectors are masked fields of shape (B, M, Ny, Nx).
Lengths are in cell units: kh = k*h is the electrical cell size.
"""
import math

import numpy as np
import torch
from scipy.special import hankel2, jv


def green_kernel(kh, ny, nx, dtype=np.complex128):
    """k^2 * integral of G over a source cell, on lags (-ny..ny-1, -nx..nx-1), FFT order."""
    a = kh / math.sqrt(math.pi)  # k * equal-area radius
    iy = np.fft.fftfreq(2 * ny, 1 / (2 * ny))
    ix = np.fft.fftfreq(2 * nx, 1 / (2 * nx))
    rho = np.hypot(iy[:, None], ix[None, :]) * kh
    rho[0, 0] = 1.0
    ker = -0.5j * math.pi * a * jv(1, a) * hankel2(0, rho)
    ker[0, 0] = -0.5j * (math.pi * a * hankel2(1, a) - 2j)
    return ker.astype(dtype)


def green_kernel_torch(kh, ny, nx, device):
    """Batched GPU version of green_kernel; kh: (B,) float64 -> (B,2ny,2nx).
    torch.special Bessel functions carry ~3e-7 absolute error for arguments > 5: single-precision use only."""
    kh = torch.as_tensor(kh, dtype=torch.float64).reshape(-1)
    a = (kh / math.sqrt(math.pi)).numpy()
    iy = torch.arange(ny + 1, device=device, dtype=torch.float64); ix = torch.arange(nx + 1, device=device, dtype=torch.float64)
    r = torch.hypot(iy[:, None], ix[None]) * kh.to(device)[:, None, None]; r[:, 0, 0] = 1.0
    amp = torch.from_numpy(-0.5j * math.pi * a * jv(1, a)).to(device)[:, None, None]
    q = amp * torch.complex(torch.special.bessel_j0(r), -torch.special.bessel_y0(r))
    q[:, 0, 0] = torch.from_numpy(-0.5j * (math.pi * a * hankel2(1, a) - 2j)).to(device)
    y = torch.cat([torch.arange(ny + 1), torch.arange(ny - 1, 0, -1)]).to(device); x = torch.cat([torch.arange(nx + 1), torch.arange(nx - 1, 0, -1)]).to(device)
    return q[:, y][:, :, x]


class VIE:
    """Batched matrix-free operator. chi: (B,Ny,Nx) complex; kh: (B,) floats."""

    def __init__(self, chi, kh, dtype=torch.complex64):
        self.chi = chi.to(dtype)
        self.kh = torch.as_tensor(kh, dtype=torch.float64).reshape(-1).cpu()
        self.B, self.ny, self.nx = chi.shape
        self.mask = (chi.abs() > 0)[:, None]
        self.inv = torch.where(self.mask[:, 0], 1 / torch.where(self.mask[:, 0], self.chi, torch.ones_like(self.chi)),
                               torch.zeros_like(self.chi))[:, None]
        self._ghat = None
        self.dtype = dtype
        self.matvecs = 0  # counts right-hand sides, summed over the batch

    @property
    def ghat(self):
        if self._ghat is None:
            if self.dtype == torch.complex128:  # reference path: SciPy Bessel functions (round-off accurate)
                k = torch.from_numpy(np.stack([green_kernel(float(k), self.ny, self.nx) for k in self.kh])).to(self.chi.device)
            else:
                k = green_kernel_torch(self.kh, self.ny, self.nx, self.chi.device)
            self._ghat = torch.fft.fft2(k).to(self.dtype)[:, None]
        return self._ghat

    def G(self, w):
        s = (2 * self.ny, 2 * self.nx)
        gh = self.ghat if w.dim() == 4 else self.ghat[:, None]
        return torch.fft.ifft2(torch.fft.fft2(w, s=s) * gh)[..., :self.ny, :self.nx]

    def A(self, w):
        self.matvecs += w.shape[0] * w.shape[1]
        return (self.inv * w - self.G(w)) * self.mask

    def grid(self, device=None):
        d = device or self.chi.device
        y = torch.arange(self.ny, device=d, dtype=torch.float64) - (self.ny - 1) / 2
        x = torch.arange(self.nx, device=d, dtype=torch.float64) - (self.nx - 1) / 2
        return y, x

    def plane(self, theta):
        """b for unit plane waves exp(-j k d.r), d=(cos,sin)(theta). theta: (M,) or (B,M)."""
        y, x = self.grid()
        th = torch.as_tensor(theta, dtype=torch.float64, device=self.chi.device)
        if th.dim() == 1:
            th = th[None].expand(self.B, -1)
        k = self.kh.to(self.chi.device)[:, None, None, None]
        ph = k * (th.cos()[..., None, None] * x + th.sin()[..., None, None] * y[:, None])
        return torch.exp(-1j * ph).to(self.dtype) * self.mask

    def dense(self, i=0):
        """Dense matrix restricted to scatterer cells (float64 reference path)."""
        iy, ix = torch.nonzero(self.mask[i, 0], as_tuple=True)
        if self.dtype == torch.complex64:  # online path: same GPU kernel as the iterative methods
            ker = green_kernel_torch(self.kh[i:i + 1], self.ny, self.nx, self.chi.device)[0].to(self.dtype)
        else:
            ker = torch.from_numpy(green_kernel(float(self.kh[i]), self.ny, self.nx)).to(self.chi.device).to(self.dtype)
        m = -ker[(iy[:, None] - iy[None]) % (2 * self.ny), (ix[:, None] - ix[None]) % (2 * self.nx)]
        m.diagonal().add_(self.inv[i, 0][iy, ix])
        return m, iy, ix


def bil(u, v):
    """Unconjugated Gram matrix u^T v: (B,M,..),(B,N,..) -> (B,M,N)."""
    return torch.einsum("bmyx,bnyx->bmn", u, v)


def solve_dense(op, b):
    """Reference solution by dense LU, one geometry at a time."""
    out = torch.zeros_like(b)
    for i in range(op.B):
        m, iy, ix = op.dense(i)
        out[i, :, iy, ix] = torch.linalg.solve(m, b[i][:, iy, ix].T).T
    return out


def scattering_matrix(b, w, kh):
    """S_{sm} = bilinear amplitude b_s^T w_m. Observation direction s <-> plane wave
    incident from s, i.e. b_s = exp(+j k s.r) = plane(theta_s + pi). Far field:
    E_s ~ -(j/4) sqrt(2/(pi k rho)) exp(-j(k rho - pi/4)) F, F = ff_scale(kh) S."""
    return bil(b, w)


def ff_scale(kh):
    """(kh)^2 * 2 J1(a)/a: far-field factor of the equal-area disk sources used in green_kernel.
    With it the discrete lossless system satisfies the optical theorem to round-off."""
    kh = np.asarray(kh, dtype=np.float64); a = kh / math.sqrt(math.pi)
    return kh ** 2 * 2 * jv(1, a) / a


def rcs_width_over_lambda(F):
    """2-D echo width sigma/lambda = |F|^2 / (8 pi), F = ff_scale(kh) * S, unit incidence."""
    return F.abs() ** 2 / (8 * math.pi)


def mie_dielectric_amplitude(ka, eps, phi, nmax=None):
    """Exact (kh)^2 S for a circular cylinder, TM_z, phi = observation minus incidence angle."""
    n = nmax or int(ka * max(1, abs(np.sqrt(eps))) + 25)
    o = np.arange(-n, n + 1)
    m = np.sqrt(eps + 0j)
    dj = lambda z: 0.5 * (jv(o - 1, z) - jv(o + 1, z))
    dh = 0.5 * (hankel2(o - 1, ka) - hankel2(o + 1, ka))
    an = -(dj(ka) * jv(o, m * ka) - m * jv(o, ka) * dj(m * ka)) / (dh * jv(o, m * ka) - m * hankel2(o, ka) * dj(m * ka))
    return 4j * (an[None] * np.exp(1j * o[None] * np.asarray(phi)[:, None])).sum(1)
