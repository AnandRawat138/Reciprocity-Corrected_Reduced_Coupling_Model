"""Reduced coupling model of lattice arrays built from a library of elements, with reciprocity-based output correction.

Offline (library, frequency):  V_t = leading response modes of element type t;  exact element inverse;
    table T[t,u,dy,dx] = V_t^T A(t at lag (dy,dx), u at 0) V_u   from one FFT product per mode (lattice translation invariance).
Online (layout): E = V^T A V by look-up, one LU;  W = V E^-1 V^T B;  R = B - A W;  eta = R^T M R (M = element inverses);
    S = B^T W + eta.   Further steps: block COCG with the same operator, deflated by V.
A = A^T makes V both trial and test space, W both primal and adjoint solution."""
import numpy as np, torch
from src.physics.vie3d import VIE3, kernel_octant, IDX


def box(H, P, wy, wx, chi, h=None, oy=0, ox=0):
    c = np.zeros((H, P, P), complex); h = h or H; y, x = (P-wy)//2+oy, (P-wx)//2+ox; c[:h, y:y+wy, x:x+wx] = chi; return c


def snapshots(op, nf=160, seed=0, smax=1.2):
    """plane waves with k-vectors d, d.d = 1: one third propagating, the rest evanescent (decay up to sinh(smax) k)"""
    g = torch.Generator().manual_seed(seed); R = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64); d = R(nf, 3); d /= d.norm(dim=1, keepdim=True)
    v = torch.linalg.cross(d, R(nf, 3)); v /= v.norm(dim=1, keepdim=True); s = torch.rand(nf, generator=g, dtype=torch.float64)[:, None]*smax; s[:nf//3] = 0
    D = torch.complex(d*torch.cosh(s), v*torch.sinh(s)).to(op.dev); p = torch.linalg.cross(D, R(nf, 3).to(op.dev)+0j); nz, ny, nx = op.n; c = op.cells
    X = torch.stack([c % nx, c//nx % ny, c//(ny*nx)], 1).double(); X = X - X.mean(0); ph = torch.exp(-1j*op.kh*((X+0j)@D.T)); F = torch.cat([ph*p[:, a] for a in range(3)]); return F/F.norm(dim=0)


class Library:
    """patterns: list of (H,P,P) contrast arrays; n: largest array side; r: modes per element."""
    def __init__(s, patterns, kh, n, r, kern=None, dev="cuda", dtype=torch.complex64):
        H, P, _ = patterns[0].shape; s.H, s.P, s.n, s.kh, s.pat, s.dtype = H, P, n, kh, patterns, dtype; s.kern = kernel_octant(kh, H, n*P, n*P) if kern is None else kern; k0 = s.kern[:, :, :P, :P]
        s.ops = [VIE3(torch.from_numpy(c).to(dev), kh, dtype, kern=k0) for c in patterns]; s.inv = []; Y = []
        for o in s.ops: I = torch.linalg.inv(o.dense()); s.inv.append((I+I.T)/2); Y.append(s.inv[-1]@snapshots(o).to(dtype))
        big = VIE3(torch.ones((H, n*P, n*P), dtype=dtype, device=dev), kh, dtype, kern=s.kern); s.hat = big.hat; s.size = big.size; del big
        s.V = [s._orth(y, r) for y in Y]
        s._table(r)
    def _orth(s, y, r): return torch.linalg.svd(y.to(torch.complex128), full_matrices=False)[0][:, :r].to(s.dtype)
    def _fields(s):
        for o, v in zip(s.ops, s.V):
            for g in o.full(v):
                h = torch.fft.fftn(g, s=s.size, dim=(1, 2, 3)); y = torch.stack([s.hat[a]*h[0]+s.hat[b]*h[1]+s.hat[d]*h[2] for a, b, d in IDX]); yield torch.fft.ifftn(y, dim=(1, 2, 3))[:, :s.H].reshape(3, s.H, 2*s.n, s.P, 2*s.n, s.P)
    def _table(s, r):
        nl, n = len(s.V), s.n; s.r = r; G = torch.cat([o.full(v) for o, v in zip(s.ops, s.V)]); T = torch.empty(nl*r, nl*r, 2*n, 2*n, dtype=s.dtype, device=G.device)
        for q, f in enumerate(s._fields()): T[:, q] = -torch.einsum("gczyx,czuyvx->guv", G, f)
        for t, (o, v) in enumerate(zip(s.ops, s.V)): k = slice(t*r, (t+1)*r); T[k, k, 0, 0] += v.T@(o.inv.repeat(3)[:, None]*v)
        s.tab = T.reshape(nl, r, nl, r, 2*n, 2*n).permute(0, 2, 4, 5, 1, 3).contiguous()
    def sub(s, r):
        """the same library with r modes: the modes are nested, so no new field computation is needed"""
        import copy; c = copy.copy(s); c.r = r; c.V = [v[:, :r] for v in s.V]; c.tab = s.tab[..., :r, :r]; return c
    def chi(s, ty):
        n = len(ty); c = np.zeros((s.H, n*s.P, n*s.P), complex)
        for i in range(n):
            for j in range(n): c[:, i*s.P:(i+1)*s.P, j*s.P:(j+1)*s.P] = s.pat[ty[i, j]]
        return c


class Layout:
    """one array: ty (n,n) integer types"""
    def __init__(s, lib, ty, coarse=True):
        n, P, H = len(ty), lib.P, lib.H; s.lib = lib; s.n = n; s.op = op = VIE3(torch.from_numpy(lib.chi(ty)).to(lib.hat.device), lib.kh, lib.dtype, kern=lib.kern[:, :, :n*P, :n*P], hat=lib.hat if n == lib.n else None); dev = op.dev
        pos = torch.full((op.mask.numel(),), -1, device=dev); pos[op.cells] = torch.arange(len(op.cells), device=dev); t = torch.from_numpy(ty.ravel()).to(dev); nc = len(op.cells); s.g = []
        for q, o in enumerate(lib.ops):
            e = (t == q).nonzero()[:, 0]
            if len(e): c = o.cells; z, y, x = c//(P*P), c//P % P, c % P; I = pos[z*(n*P)**2 + (e[:, None]//n*P+y)*n*P + (e[:, None] % n)*P+x]; s.g.append((e, torch.cat([I, I+nc, I+2*nc], 1), q))
        if coarse: s.factor(t)
    def factor(s, t):
        n, r = s.n, s.lib.r; N = s.lib.n; k = torch.arange(n*n, device=t.device); y, x = k//n, k % n; E = torch.empty(n*n*r, n*n*r, dtype=s.lib.dtype, device=t.device)
        for a in range(0, n*n, 64):     # row blocks: bounded temporary memory
            i = slice(a, a+64); Q = s.lib.tab[t[i, None], t[None], (y[i, None]-y) % (2*N), (x[i, None]-x) % (2*N)]; E[a*r:(a+len(Q))*r] = Q.permute(0, 2, 1, 3).reshape(-1, n*n*r)
        E = E.mT      # symmetric: the transposed view is column-major, so LU runs in place
        piv = torch.empty(0, dtype=torch.int32, device=E.device); torch.linalg.lu_factor(E, out=(E, piv)); s.lu = (E, piv)
    def C(s, y):
        m = y.shape[1]; c = torch.empty(s.n**2, s.lib.r, m, dtype=y.dtype, device=y.device)
        for e, I, q in s.g: c[e] = torch.einsum("ab,eam->ebm", s.lib.V[q], y[I])
        c = torch.linalg.lu_solve(*s.lu, c.reshape(-1, m)).reshape(c.shape); o = torch.empty_like(y)
        for e, I, q in s.g: o[I] = torch.einsum("ab,ebm->eam", s.lib.V[q], c[e])
        return o
    def M(s, y):
        o = torch.empty_like(y)
        for e, I, q in s.g: o[I] = torch.einsum("ab,ebm->eam", s.lib.inv[q], y[I])
        return o
    def one_shot(s, B):
        W = s.C(B); R = B-s.op.A(W); eta = R.T@s.M(R); S = B.T@W; return S, (eta+eta.T)/2, W, R


def cocg(op, B, M, C=None, steps=300, floor=.01, stop=None, true_res=True):
    """block COCG; C: coarse solve (deflated start, directions (I - C A) M R). history: (S_W, eta, max relative residual)"""
    W = C(B) if C else torch.zeros_like(B); R = B-op.A(W) if C else B.clone(); bn = B.norm(dim=0); P = None; h = []
    for it in range(steps+1):
        Z = M(R); pk = torch.cat([(B.T@W).flatten(), (R.T@Z).flatten(), (R.norm(dim=0)/bn).to(R.dtype)]).cpu(); k = B.shape[1]; S, eta, res = pk[:k*k].reshape(k, k), pk[k*k:2*k*k].reshape(k, k), float(pk[2*k*k:].real.max()); h.append((S, (eta+eta.T)/2, res))
        if not res > floor or (stop and stop(it, S, eta, res)): break
        if C: Z = Z-C(op.A(Z))
        if P is not None: Z = Z-P@torch.linalg.solve(D, AP.T@Z)
        P = torch.linalg.qr(Z)[0]; AP = op.A(P); D = P.T@AP; a = torch.linalg.solve(D, P.T@R); W = W+P@a; R = R-AP@a
    return h, W
