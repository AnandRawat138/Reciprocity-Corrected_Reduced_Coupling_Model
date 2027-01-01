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


class TwoGridInverse:
    """Symmetric element inverse on mesh h/2 from the exact inverse on mesh h. Cells of h are unions of eight cells of h/2, so the mesh-h Galerkin matrix is
    exactly P^T A P (P orthonormal prolongation). M = P (P^T A P)^-1 P^T + H (H^T A_loc H)^-1 H^T, H: the 7 x 3 fluctuations inside one parent cell, A_loc: that cell alone."""
    def __init__(s, op, coarse, inv):
        nz, ny, nx = op.n; c = coarse.cells; cz, cy, cx = coarse.n; z, y, x = c//(cy*cx), c//cx % cy, c % cx; pos = torch.full((op.mask.numel(),), -1, device=op.dev); pos[op.cells] = torch.arange(len(op.cells), device=op.dev)
        s.ix = torch.stack([pos[((2*z+a)*ny+2*y+b)*nx+2*x+d] for a in (0, 1) for b in (0, 1) for d in (0, 1)]); assert (s.ix >= 0).all() and 8*len(c) == len(op.cells); s.nc = len(op.cells); s.Dc = inv
        q = torch.linalg.qr(torch.cat([torch.ones(8, 1, dtype=torch.float64), torch.randn(8, 8, generator=torch.Generator().manual_seed(0), dtype=torch.float64)], 1))[0]; s.h = q[:, 1:8].to(op.dev).to(op.dtype)
        A = op.dense(s.ix[:, 0]); H = torch.block_diag(s.h, s.h, s.h); u = torch.unique(torch.view_as_real(op.inv), dim=0); assert len(u) == 1, "one material per element"; L = torch.linalg.inv(H.T@A@H); s.L = (L+L.T)/2
    def __call__(s, y):     # (elements, 3 N_f, m)
        e, _, m = y.shape; n = s.ix.shape[1]; v = y.reshape(e, 3, s.nc, m)[:, :, s.ix]                  # e,3,8,n,m
        a = torch.einsum("ij,ejm->eim", s.Dc, (v.sum(2)/8**.5).reshape(e, 3*n, m)).reshape(e, 3, 1, n, m)/8**.5
        f = torch.einsum("kp,eckjm->ecpjm", s.h, v).permute(0, 3, 4, 1, 2).reshape(-1, 21); f = (f@s.L).reshape(e, n, m, 3, 7).permute(0, 3, 4, 1, 2); b = torch.einsum("kp,ecpjm->eckjm", s.h, f)
        o = torch.empty_like(y).reshape(e, 3, s.nc, m); o[:, :, s.ix] = a+b; return o.reshape(e, -1, m)


class CompactInverse:
    """Symmetric approximation of an element inverse from K response modes U (K >> r):
    M = C + (I - C A) X (I - A C),  C = U (U^T A U)^-1 U^T,  X = diag(chi).  Exact on span(A U); storage O(N_el K) instead of O(N_el^2)."""
    def __init__(s, op, U, smooth=None):
        s.sm = smooth; s.U = U; s.G = op.A(U); E = U.T@s.G; s.Ei = torch.linalg.inv(((E+E.T)/2).to(torch.complex128)).to(U.dtype); s.x = (1/op.inv).repeat(3)
    def __call__(s, y):      # y: (elements, N_el, m)
        c = s.Ei@(s.U.T@y); z = y-s.G@c; z = s.sm(z) if s.sm else s.x[:, None]*z; return s.U@(c+s.Ei@(-(s.G.T@z))) + z


def element_solve(op, F, tol=1e-4, block=32, M=None):
    """responses A_t^-1 F without forming the element matrix"""
    M = M or (lambda r: (1/op.inv).repeat(3)[:, None]*r); return torch.cat([cocg(op, F[:, i:i+block], M, None, steps=150, floor=tol)[1] for i in range(0, F.shape[1], block)], 1)


class Library:
    """patterns: list of (H,P,P) contrast arrays; n: largest array side; r: modes per element."""
    def __init__(s, patterns, kh, n, r, kern=None, K=None, nf=None, twogrid=False, refl=None, refl_coarse=None, dev="cuda", dtype=torch.complex64):
        H, P, _ = patterns[0].shape; s.H, s.P, s.n, s.kh, s.pat, s.dtype = H, P, n, kh, patterns, dtype; s.kern = kernel_octant(kh, H, n*P, n*P) if kern is None else kern; k0 = s.kern[:, :, :P, :P]; s.refl = refl; rf = None if refl is None else refl[:, :, :P, :P]   # refl: half-space below the elements; everything else is unchanged because K_r depends on the lateral lag only
        s.ops = [VIE3(torch.from_numpy(c).to(dev), kh, dtype, kern=k0, refl=rf) for c in patterns]; s.inv = []; Y = []
        for o in s.ops:
            if K is None and not twogrid: I = torch.linalg.inv(o.dense()); s.inv.append((I+I.T)/2); Y.append(s.inv[-1]@snapshots(o, nf or 160).to(dtype))
            elif twogrid:     # patterns are given on mesh h/2
                c = o.chi[::2, ::2, ::2]; oc = VIE3(c, 2*kh, dtype, refl=None if refl is None else refl_coarse[:, :, :P//2, :P//2], kern=kernel_octant(2*kh, H//2, P//2, P//2) if not s.inv else kc); kc = oc.kern; I = torch.linalg.inv(oc.dense()); g = TwoGridInverse(o, oc, (I+I.T)/2)
                Y.append(element_solve(o, snapshots(o, nf or 160).to(dtype), M=lambda r: g(r[None])[0])); s.inv.append(CompactInverse(o, s._orth(Y[-1], K), g) if K else g)
            else: Y.append(element_solve(o, snapshots(o, nf or 160).to(dtype))); s.inv.append(CompactInverse(o, s._orth(Y[-1], K)))
        s.big = VIE3(torch.ones((H, n*P, n*P), dtype=dtype, device=dev), kh, dtype, kern=s.kern, refl=refl); s.hat = s.big.hat; s.size = s.big.size
        s.V = [s._orth(y, r) for y in Y]
        s._table(r)
    def _orth(s, y, r): return torch.linalg.svd(y.to(torch.complex128), full_matrices=False)[0][:, :r].to(s.dtype)
    def _fields(s):
        for o, v in zip(s.ops, s.V):
            for g in o.full(v):
                yield s.big.conv(g[None])[0].reshape(3, s.H, 2*s.n, s.P, 2*s.n, s.P)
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
        n, P, H = len(ty), lib.P, lib.H; s.lib = lib; s.n = n; s.op = op = VIE3(torch.from_numpy(lib.chi(ty)).to(lib.hat.device), lib.kh, lib.dtype, kern=lib.kern[:, :, :n*P, :n*P], hat=lib.hat if n == lib.n else None, refl=None if lib.refl is None else lib.refl[:, :, :n*P, :n*P], hatr=lib.big.hatr if n == lib.n else None); dev = op.dev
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
        for e, I, q in s.g: V = s.lib.inv[q]; o[I] = V(y[I]) if callable(V) else torch.einsum("ab,ebm->eam", V, y[I])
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
