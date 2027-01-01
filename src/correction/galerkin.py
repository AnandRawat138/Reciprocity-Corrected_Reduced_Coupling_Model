"""Reciprocity-tied goal-oriented Galerkin correction (the online part of GSNSO).

Outputs are S_ij = b_i^T A^{-1} b_j with A = A^T, so the adjoint of excitation j is the primal
solution of excitation i and one trial = test space V serves both:
    S_W = B^T W + W^T B - W^T A W,       S - S_W = R^T A^{-1} R,   R = B - A W,   W = V Y,
for any Y. Y minimises ||R|| (monotone residual), built by a block GCR recurrence.
eta = R^T M R (M ~ A^{-1}, symmetric) both corrects S_W and supplies the per-output indicator;
Z = M R is then re-used as the enrichment, so estimation costs nothing beyond correction."""
from dataclasses import dataclass, field
import torch
from src.physics.vie import bil


@dataclass
class Result:
    S: torch.Tensor; eta: torch.Tensor; accepted: torch.Tensor; iters: int; matvecs: int; applies: int
    history: list = field(default_factory=list); res: torch.Tensor = None; W: torch.Tensor = None; switched: int = -1


def _whitener(X, ref):
    """C and the worst round-off amplification; C is such that X C has orthonormal columns. Directions that lost all but 1e-5 of their pre-projection norm `ref`
    (round-off only) or are near-dependent (relative singular value < 1e-4) are dropped, so there is no breakdown.
    The small Gram matrix is handled in double precision on the CPU: one device synchronisation, no GPU SVD."""
    H = torch.cat([X.mH @ X, torch.diag_embed(ref.to(X.dtype))]).to(torch.complex128).cpu(); n = X.shape[1]; G, r = H[:n], H[n:].diagonal().real
    d = G.diagonal().real.clamp_min(0).sqrt(); keep = (d > 1e-5 * r).nonzero()[:, 0]
    if len(keep) == 0: return X.new_zeros(n, 0), 1.
    G = G[keep][:, keep]; di = 1 / d[keep]; lam, U = torch.linalg.eigh(di[:, None] * G * di[None]); k = lam > 1e-8 * lam[-1]
    C = torch.zeros(n, int(k.sum()), dtype=torch.complex128); C[keep] = di[:, None] * U[:, k] * lam[k].rsqrt()
    return C.to(X.dtype).to(X.device), float((r[keep] / d[keep]).max() / lam[k].min().sqrt())


def goal_galerkin(op, b, M, tol, q=1.0, want=None, max_iter=30, mode="goal", tol_ref=None, history=False,
                  max_basis=640, correct=True, floor=2e-5, kappa=0., safeguard=None, q_safe=None, rho_max=100., aux=None):
    """One geometry (op.B == 1). b: (1,m,Ny,Nx). want: (m,m) bool of requested outputs.
    Accept the query when q*(max |eta_ij| + kappa*ref) <= tol*ref over the requested outputs, ref = max |S| there.
    mode 'goal'     : all requested excitations stay active until every output is accepted. The iterates then do
                      not depend on tol or q, which the conformal argument in src/uncertainty needs.
    mode 'goal_drop': an excitation is dropped once no unaccepted output uses it (heuristic, tested separately).
    safeguard: optional second (cheap) direction generator added next to M R, e.g. jacobi(op). M alone defines eta.
    Self-check: rho_j = ||r_j - A M r_j|| / ||r_j|| is the measured contraction of M; it needs no extra product with A.
    Once it exceeds rho_max (M amplifies the residual; limit chosen in scripts/dev_rho.py) the query continues with the safeguard operator alone and with
    the calibration constant max(q, q_safe) of that operator. `switched` is the step of the switch (-1: never).
    mode 'residual' : excitation active while ||r_i|| > tol ||b_i|| (conventional criterion)."""
    m, sh = b.shape[1], b.shape[1:]
    want = torch.ones(m, m, dtype=torch.bool, device=b.device) if want is None else want | want.T
    cell = op.mask[0, 0].flatten().nonzero()[:, 0]; ncell = op.mask[0, 0].numel()   # basis lives on scatterer cells only
    def full_(x):
        o = x.new_zeros(x.shape[1], ncell); o[:, cell] = x.T; return o.reshape(1, -1, *sh[1:])
    pick = lambda f: f[0].reshape(f.shape[1], -1)[:, cell].T
    B = pick(b); bn = B.norm(dim=0)
    V = Q = None; Wf = torch.zeros_like(B); mv = ap = 0; hist = []
    want = want.cpu(); act = want.any(1); R = B.clone(); idx = act.nonzero()[:, 0]; bc = None; rho = B.new_zeros(1); sw = -1
    S = torch.zeros(m, m, dtype=b.dtype, device=b.device);
    for it in range(max_iter + 1):
        # indicator / correction with the current residuals (iteration 0: plain operator output)
        allon = len(idx) == m; Ra = R if allon else R[:, idx]
        Za = pick(M(full_(Ra))); ap += len(idx); Z = Za
        if not allon: Z = torch.zeros_like(B); Z[:, idx.to(B.device)] = Za
        # everything the stopping logic needs crosses to the CPU in one transfer
        pk = torch.cat([(R.T @ Z).flatten(), S.flatten(), R.norm(dim=0).to(R.dtype), bn.to(R.dtype), rho.to(R.dtype)]).cpu(); rh = float(pk[-1].real); pk = pk[:-1]
        if safeguard is not None and sw < 0 and not rh <= rho_max:   # also catches nan
            sw = it; M = safeguard; q = max(q, q_safe or q); Za = pick(M(full_(Ra))); Z = Za
            if not allon: Z = torch.zeros_like(B); Z[:, idx.to(B.device)] = Za
            eta_ = (R.T @ Z).flatten().cpu(); pk = torch.cat([eta_, pk[m * m:]])
        eta, Sg = pk[:m * m].reshape(m, m), pk[m * m:2 * m * m].reshape(m, m); rn, bc = pk[-2 * m:-m].real, pk[-m:].real
        full = torch.zeros(m, dtype=torch.bool); full[idx] = True
        # inactive columns have converged residuals; use symmetry to fill what is available
        eta = torch.where(full[None, :], eta, torch.where(full[:, None], eta.T, torch.zeros_like(eta)))
        Sc = Sg + eta if correct else Sg
        ref = tol_ref if tol_ref is not None else Sc[want].abs().max()
        if mode.startswith("goal"):
            ind = eta.abs() if mode == "goal_drop" else eta.abs()[want].max()   # per output / whole query
            bad = want & (q * (ind + kappa * ref) > tol * ref) if it > 0 else want.clone()
            act = bad.any(1) if mode == "goal_drop" else want.any(1)
        else:
            act = want.any(1) & (rn > tol * bc); bad = want & (act[:, None] | act[None])
        act = act & (rn > floor * bc)  # round-off floor: nothing left to enrich
        if aux is not None: aux.append((B.T @ Wf).cpu())   # conventional first-order output B^T W, for comparison only
        if history: hist.append((mv, ap, Sc.to(b.device), eta.to(b.device), (rn / bc).to(b.device)))
        if not bad.any() or not act.any() or it == max_iter: break
        idx = act.nonzero()[:, 0]
        if V is not None and V.shape[1] + len(idx) > max_basis: break
        Rs = R if len(idx) == m else R[:, idx]; D_ = Z if len(idx) == m else Z[:, idx]
        if safeguard is not None and sw < 0: D_ = torch.cat([D_, pick(safeguard(full_(Rs)))], 1)
        # block GCR: P, Q = A P with orthonormal Q; the residual norm of every excitation is non-increasing
        dn = D_.norm(dim=0, keepdim=True).clamp_min(1e-30); D_ = D_ / dn; AD = pick(op.A(full_(D_))); mv += D_.shape[1]
        if safeguard is not None and sw < 0: k_ = Rs.shape[1]; rho = ((Rs - AD[:, :k_] * dn[:, :k_]).norm(dim=0) / Rs.norm(dim=0)).max()[None]
        for p_ in range(2):
            ref_ = AD.norm(dim=0)
            if V is not None: H = Q.mH @ AD; AD = AD - Q @ H; D_ = D_ - V @ H
            C, amp = _whitener(AD, ref_); AD = AD @ C; D_ = D_ @ C
            if C.shape[1] == 0: break
            if p_ == 0 and amp > 100: AD = pick(op.A(full_(D_))); mv += D_.shape[1]   # strong cancellation: re-evaluate A P
        if D_.shape[1] == 0: break
        Wf = Wf + D_ @ (AD.mH @ R); R = B - pick(op.A(full_(Wf))); mv += m   # true residual: the recursive one drifts in single precision
        V = D_ if V is None else torch.cat([V, D_], 1); Q = AD if Q is None else torch.cat([Q, AD], 1)
        S = B.T @ Wf + Wf.T @ R; S = (S + S.T) / 2  # stationary (second-order) reciprocal output
    W = None if V is None else full_(Wf)
    return Result(Sc.to(b.device), eta.to(b.device), (want & ~bad).to(b.device), it, mv, ap, hist, R.norm(dim=0) / bn, W, sw)


def jacobi(op):
    return lambda r: op.chi[:, None] * r


def block_jacobi(op, width=64):
    """Stronger classical operator: exact inverses of A on vertical slabs of `width` cells. Complex symmetric like A.
    Slabs (of all geometries of a batch) are padded to a common size with unit diagonals and inverted in one batch."""
    from src.physics.vie import green_kernel_torch
    ny, nx, dev = op.ny, op.nx, op.chi.device; per = (nx + width - 1) // width; S = per * op.B
    g, iy, ix = torch.nonzero(op.mask[:, 0], as_tuple=True); s = g * per + ix // width
    o = torch.argsort(s, stable=True); g, iy, ix, s = g[o], iy[o], ix[o], s[o]; cnt = torch.bincount(s, minlength=S); n = int(cnt.max())
    pos = torch.arange(len(s), device=dev) - (cnt.cumsum(0) - cnt)[s]
    Y = torch.zeros(S, n, dtype=torch.long, device=dev); X = Y.clone(); ok = torch.zeros(S, n, dtype=torch.bool, device=dev); d = torch.ones(S, n, dtype=op.dtype, device=dev)
    Y[s, pos] = iy; X[s, pos] = ix; ok[s, pos] = True; d[s, pos] = op.inv[g, 0, iy, ix]
    ker = green_kernel_torch(op.kh, ny, width, dev).to(op.dtype); inv = torch.empty(S, n, n, dtype=op.dtype, device=dev)
    c = max(1, 2 ** 23 // max(n * n, 1))   # slabs per chunk: keeps the index arrays below about 0.3 GB
    for a in range(0, S, c):
        y, x, k = Y[a:a + c], X[a:a + c], ok[a:a + c]; gs = (torch.arange(a, a + len(y), device=dev) // per)[:, None, None]   # only lags inside a slab
        m = ker[gs, (y[:, :, None] - y[:, None]) % (2 * ny), (x[:, :, None] - x[:, None]) % (2 * width)].neg_().mul_(k[:, :, None] & k[:, None])
        m.diagonal(dim1=1, dim2=2).add_(d[a:a + c]); m = torch.linalg.inv(m); inv[a:a + c] = (m + m.transpose(1, 2)) / 2; del m

    def apply(r):
        v = torch.zeros(S, n, r.shape[1], dtype=r.dtype, device=dev); v[s, pos] = r.transpose(0, 1)[:, g, iy, ix].T; w = inv @ v
        out = torch.zeros_like(r); return out.transpose(0, 1).index_put((torch.arange(r.shape[1], device=dev)[:, None], g[None], iy[None], ix[None]), w[s, pos].T).transpose(0, 1)
    return apply


def sandwich(op, N, B):
    """Symmetric V-cycle: exact local solves B before and after the learned operator N, which then only has to supply
    the coupling between blocks. M = B + B E + E^T N E with E = I - A B; M = M^T, and N = A^{-1} gives M = A^{-1}."""
    def apply(r):
        z = B(r); r1 = r - op.A(z); y = N(r1); return z + y + B(r1 - op.A(y))
    return apply
