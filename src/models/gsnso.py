"""Reciprocal Neural Scattering Operator (RNSO): w = M(mu) b.

Structure guaranteed for ANY weights:
  * M is linear in the excitation b (so it can be applied to residuals of any magnitude);
  * M is complex symmetric, M = M^T: M = D + P^T C^T X C P with C^T coded as the exact algebraic
    (unconjugated) transpose of C, and X = X^T.  Hence b_i^T M b_j is exactly reciprocal and one
    network is simultaneously the primal and the adjoint surrogate.
Geometry (chi, kh) enters nonlinearly through an encoder that emits complex gate fields.
Latent fields live on a 2x coarser grid (pixel-unshuffle, lossless); long-range coupling uses the
exact Green convolution on that grid, so nothing depends on the aperture size.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.physics.vie import green_kernel_torch


class Norm(nn.Module):  # channel norm: no global spatial statistics -> size independent
    def __init__(s, c): super().__init__(); s.g = nn.Parameter(torch.ones(c, 1, 1)); s.b = nn.Parameter(torch.zeros(c, 1, 1))
    def forward(s, x): return s.g * x / (x.pow(2).mean(1, keepdim=True) + 1e-5).sqrt() + s.b


class Block(nn.Module):
    def __init__(s, c, d=1):
        super().__init__(); s.n = Norm(c); s.a = nn.Conv2d(c, 2 * c, 3, padding=d, dilation=d); s.b = nn.Conv2d(2 * c, c, 1)
    def forward(s, x): return x + s.b(F.gelu(s.a(s.n(x))))


class Encoder(nn.Module):
    """Two-level encoder on the coarse grid. Input: unshuffled geometry channels."""
    def __init__(s, cin, cout, c=64):
        super().__init__(); s.i = nn.Conv2d(cin, c, 3, padding=1); s.a = nn.ModuleList([Block(c, d) for d in (1, 2, 4)])
        s.dn = nn.Conv2d(c, 2 * c, 2, 2); s.m = nn.ModuleList([Block(2 * c, d) for d in (1, 2, 4, 1)])
        s.up = nn.ConvTranspose2d(2 * c, c, 2, 2); s.z = nn.ModuleList([Block(c, d) for d in (1, 2)])
        s.o = nn.Conv2d(c, cout, 1); nn.init.zeros_(s.o.bias); s.o.weight.data *= .1
    def forward(s, x):
        x = s.i(x)
        for l in s.a: x = l(x)
        y = s.dn(x)
        for l in s.m: y = l(y)
        x = x + s.up(y)
        for l in s.z: x = l(x)
        return s.o(x)


def geom_channels(chi, kh):
    e = 1 + chi; k = kh.float().to(chi.device)[:, None, None]; m = (chi.abs() > 0).float()
    n = torch.sqrt(e)
    return torch.stack([m, chi.real / 8, chi.imag * 2, k * n.real * m, m * k * 4, (k * 4).expand_as(m)], 1).float()


class RNSO(nn.Module):
    def __init__(s, ch=16, layers=3, width=64, symmetric=True, geometry=True, bound=0., damp=0.):
        super().__init__(); s.ch, s.L, s.symmetric, s.geometry = ch, layers, symmetric, geometry; s.bound, s.damp = bound, damp
        s.nstack = 1 if symmetric else 2
        s.cout = 4 * 2 + 4 * 2 * s.nstack + s.nstack * layers * 2 * ch * 2 + 0
        s.enc = Encoder(6 * 4, s.cout, width)
        cp = lambda *z, g=1.: nn.Parameter(torch.randn(*z, dtype=torch.cfloat) * g / math.sqrt(z[1] * (z[-1] ** 2 if len(z) == 4 else 1)))
        s.P = nn.ParameterList([cp(ch, 4) for _ in range(s.nstack)])
        s.T = nn.ParameterList([cp(ch, ch, g=.5) for _ in range(s.nstack * layers)])
        s.K = nn.ParameterList([cp(ch, ch, 3, 3, g=.3) for _ in range(s.nstack * layers)])
        s.X = cp(ch, ch, g=.5); s.XG = cp(ch, ch, g=.5)

    def ghat(s, kh, ny, nx, dev):
        """Spectra of the latent coupling: distance-damped kernel for the layers (its norm does not grow with the
        aperture) and the undamped Green kernel for the core. Both are even, which the symmetry of M needs."""
        g = green_kernel_torch(2 * kh, ny, nx, dev); f = lambda z: torch.fft.fft2(z).to(torch.complex64)[:, None, None]
        if not s.damp: return f(g), f(g)
        y = torch.fft.fftfreq(2 * ny, 1 / (2 * ny), device=dev); x = torch.fft.fftfreq(2 * nx, 1 / (2 * nx), device=dev)
        return f(g * torch.exp(-s.damp * 2 * kh.to(dev)[:, None, None] * torch.hypot(y[:, None], x[None]))), f(g)

    def prepare(s, chi, kh):
        """Everything independent of the excitation (run once per geometry)."""
        ny, nx = chi.shape[-2] // 2, chi.shape[-1] // 2
        x = geom_channels(chi, kh); x = F.pixel_unshuffle(x if s.geometry else x * 0 + x.mean((-1, -2), keepdim=True), 2)
        with torch.autocast('cuda', torch.bfloat16, enabled=x.is_cuda): g = s.enc(x)
        g = g.float(); c, L = s.ch, s.L
        if s.bound: g = s.bound * torch.tanh(g / s.bound)   # gates stay bounded for any geometry
        G, G0 = s.ghat(kh, ny, nx, chi.device)
        g = torch.complex(*g.chunk(2, 1))[:, None]          # (B,1,cout/2,ny,nx)
        D, rest = g[:, :, :4], g[:, :, 4:]
        lift = rest[:, :, :4 * s.nstack].split(4, 2); gates = rest[:, :, 4 * s.nstack:].split(c, 2)
        cu = F.pixel_unshuffle(chi[:, None], 2)[:, None]     # physical scale of w ~ chi E
        return dict(D=(D * .3 + .3) * cu, lift=[(1 + l) * cu for l in lift], U=gates[0::2], V=gates[1::2], G=G, G0=G0, ny=ny, nx=nx)

    @staticmethod
    def mix(T, h): return torch.einsum("dc,bmcyx->bmdyx", T, h)

    def g(s, h, c, k="G"):
        z = (2 * c["ny"], 2 * c["nx"]); return torch.fft.ifft2(torch.fft.fft2(h, s=z) * c[k])[..., :c["ny"], :c["nx"]]

    @staticmethod
    def conv(K, h):  # complex convolution written as one real convolution
        x = h.flatten(0, 1); y = F.conv2d(torch.cat([x.real, x.imag], 1), torch.cat([torch.cat([K.real, -K.imag], 1), torch.cat([K.imag, K.real], 1)]), padding=1)
        return torch.complex(*y.chunk(2, 1)).unflatten(0, h.shape[:2])

    def C(s, h, c, k=0):
        for l in range(k * s.L, (k + 1) * s.L):
            z = (1 + c["V"][l]) * h; h = h + c["U"][l] * (s.mix(s.T[l], s.g(z, c)) + s.conv(s.K[l], z))
        return h

    def Ct(s, h, c, k=0):
        for l in reversed(range(k * s.L, (k + 1) * s.L)):
            z = c["U"][l] * h
            h = h + (1 + c["V"][l]) * (s.g(s.mix(s.T[l].T, z), c) + s.conv(s.K[l].transpose(0, 1).flip(-1, -2), z))
        return h

    def apply(s, b, c):
        """b: (B,M,Ny,Nx) complex -> w."""
        x = F.pixel_unshuffle(b[:, :, None], 2)              # (B,M,4,ny,nx)
        j = s.nstack - 1
        h = s.C(s.mix(s.P[0], c["lift"][0] * x), c)
        h = s.mix((s.X + s.X.T) / 2, h) + s.g(s.mix((s.XG + s.XG.T) / 2, h), c, "G0") if s.symmetric else s.mix(s.X, h) + s.g(s.mix(s.XG, h), c, "G0")
        w = c["D"] * x + c["lift"][j] * s.mix(s.P[j].T, s.Ct(h, c, j))
        return F.pixel_shuffle(w, 2)[:, :, 0]

    def forward(s, chi, kh, b): return s.apply(b, s.prepare(chi, kh))

    # ---- online path for one geometry: algebraically identical, far fewer GPU launches ----
    def prepare_fast(s, chi, kh):
        """Both convolutions of a layer are translation invariant, so they are merged into one c x c symbol per frequency."""
        c = s.prepare(chi, kh); ny, nx, L, ch = c["ny"], c["nx"], s.L, s.ch
        if ny * nx * ch * ch > 2 ** 18: return c  # the c^2 symbols no longer pay off on long apertures
        z = (2 * ny, 2 * nx); G = c["G"][0, 0, 0].reshape(-1, 1, 1)
        def symbol(T, K):  # K: (n,c,c,3,3) cross-correlation kernels
            k = K.new_zeros(*K.shape[:3], *z)
            for i in range(3):
                for j in range(3): k[..., (1 - i) % z[0], (1 - j) % z[1]] = K[..., i, j]
            return torch.fft.fft2(k).flatten(3).permute(0, 3, 1, 2).contiguous() + T[:, None] * G
        T, K = torch.stack(list(s.T)), torch.stack(list(s.K)); j = (s.nstack - 1) * L
        c["H"] = symbol(T[:L], K[:L]); c["Ht"] = symbol(T[j:j + L].transpose(1, 2), K[j:j + L].transpose(1, 2).flip(-1, -2))
        sx = (lambda x: (x + x.T) / 2) if s.symmetric else (lambda x: x)
        c["HX"] = sx(s.X)[None] + sx(s.XG)[None] * c["G0"][0, 0, 0].reshape(-1, 1, 1)
        g = lambda x: x[0, 0].flatten(1).T[:, :, None]                      # (cells, channels, 1)
        c["u"] = [g(x) for x in c["U"]]; c["v"] = [g(1 + x) for x in c["V"]]; c["d"] = g(c["D"])
        c["pl"] = (s.P[0][None] * g(c["lift"][0]).transpose(1, 2)); c["pr"] = (s.P[-1][None] * g(c["lift"][-1]).transpose(1, 2)).transpose(1, 2).contiguous()
        return c

    def apply_fast(s, b, c):
        """b: (1,M,Ny,Nx). Latent layout (cells, channels, M)."""
        if "H" not in c: return s.apply(b, c)
        ny, nx, M, j = c["ny"], c["nx"], b.shape[1], (s.nstack - 1) * s.L; z = (2 * ny, 2 * nx)
        def conv(H, h):
            f = torch.fft.fft2(h.reshape(ny, nx, -1), s=z, dim=(0, 1)).reshape(-1, s.ch, M)
            return torch.fft.ifft2((H @ f).reshape(*z, -1), dim=(0, 1))[:ny, :nx].reshape(-1, s.ch, M)
        x = F.pixel_unshuffle(b[0][:, None], 2).flatten(2).permute(2, 1, 0); h = c["pl"] @ x
        for l in range(s.L): h = h + c["u"][l] * conv(c["H"][l], c["v"][l] * h)
        h = conv(c["HX"], h)
        for l in reversed(range(s.L)): h = h + c["v"][j + l] * conv(c["Ht"][l], c["u"][j + l] * h)
        w = c["d"] * x + c["pr"] @ h
        return F.pixel_shuffle(w.permute(2, 1, 0).reshape(M, 4, ny, nx), 2)[None, :, 0]
