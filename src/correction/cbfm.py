"""CBFM-enhanced iterative baselines (principle of Ludick et al. 2017 and Marinovic et al. 2022: a reduced Galerkin system is solved in every step of a classical iteration).
Full texts were not available to us; these are our implementations of the principle stated in the abstracts, not copies of the published codes. History entries: (S, None-like zero, max relative residual)."""
import torch
from src.correction.arraymodel import cocg

def _res(R, bn): return float((R.norm(dim=0)/bn).max())
def _rec(h, B, W, R, bn): h.append(((B.T@W).cpu(), torch.zeros(B.shape[1], B.shape[1], dtype=B.dtype), _res(R, bn)))

def jacobi_fixed(op, B, M, C, steps=100, floor=.01, stop=None):
    """block Jacobi with element inverses; after every sweep a reduced system with the fixed library modes (two products with A per step)"""
    bn = B.norm(dim=0); W = C(B); R = B-op.A(W); h = []
    for it in range(steps+1):
        _rec(h, B, W, R, bn)
        if not h[-1][2] > floor or h[-1][2] > 1e3 or (stop and stop(it, *h[-1])): break
        D = M(R); D = D+C(R-op.A(D)); W = W+D; R = R-op.A(D)
    return h, W

def jacobi_iterates(L, B, steps=12, floor=.01, stop=None, keep=6, timing=None):
    """CBFM-enhanced Jacobi: the basis of an element consists of the restrictions of the last iterates of all excitations to this element; Galerkin system of size n^2 m k in every step.
    Every basis function needs its own product with A (timing['form']); timing['rest'] holds everything else, i.e. a lower bound if the coupling blocks were free."""
    import time; op, M = L.op, L.M; n2, m = L.n**2, B.shape[1]; el = torch.empty(op.N, dtype=torch.long, device=B.device)
    for e, I, q in L.g: el[I] = e[:, None].expand_as(I)
    bn = B.norm(dim=0); X = M(B); V = []; AV = []; h = []; W = torch.zeros_like(B); R = B.clone(); sync = torch.cuda.synchronize; T = timing if timing is not None else {}; T.update(form=0., rest=0.)
    for it in range(steps+1):
        sync(); t = time.perf_counter(); V.append(X); V = V[-keep:]; Q = torch.cat(V, 1); K = Q.shape[1]
        for e, I, q in L.g: Q[I] = torch.linalg.qr(Q[I])[0]   # per element, all types in batches
        sync(); a = time.perf_counter(); E = torch.empty(n2*K, n2*K, dtype=B.dtype, device=B.device); AWk = []
        bl = max(1, 64//K)
        for s in range(0, n2, bl):                    # fields of single basis functions
            idx = torch.arange(s, min(s+bl, n2), device=B.device); F = (Q[:, None, :]*(el[:, None] == idx)[:, :, None]).reshape(op.N, -1); Y = op.A(F); G = torch.zeros(n2, K, F.shape[1], dtype=B.dtype, device=B.device)
            for e, I, q in L.g: G[e] = torch.einsum("eia,eib->eab", Q[I], Y[I])
            E[:, s*K:(s+len(idx))*K] = G.reshape(n2*K, -1)
        sync(); b = time.perf_counter(); c = torch.zeros(n2, K, m, dtype=B.dtype, device=B.device)
        for e, I, q in L.g: c[e] = torch.einsum("eia,eib->eab", Q[I], B[I])
        c = torch.linalg.solve((E+E.T)/2, c.reshape(-1, m)).reshape(n2, K, m); W = torch.zeros_like(B)
        for e, I, q in L.g: W[I] = torch.einsum("eia,eab->eib", Q[I], c[e])
        R = B-op.A(W); _rec(h, B, W, R, bn); X = W+M(R); sync(); d = time.perf_counter(); T["form"] += b-a; T["rest"] += a-t+d-b
        if not h[-1][2] > floor or (stop and stop(it, *h[-1])): break
    return h, W

def gmres(op, B, M, C, steps=100, floor=.01, stop=None):
    """GMRES (as GCR, no restart) started from the reduced solution, right preconditioner Z = M R followed by the reduced correction; one residual minimisation per excitation"""
    bn = B.norm(dim=0); W = C(B); AW = op.A(W); R = B-AW; h = []; P = []; Q = []
    for it in range(steps+1):
        _rec(h, B, W, R, bn)
        if not h[-1][2] > floor or (stop and stop(it, *h[-1])): break
        Z = M(R); Z = Z+C(R-op.A(Z)); Y = op.A(Z)
        for _ in range(2):
            for p, y in zip(P, Q): a = (y.conj()*Y).sum(0); Y = Y-y*a; Z = Z-p*a
        nr = Y.norm(dim=0); Y = Y/nr; Z = Z/nr; a = (Y.conj()*R).sum(0); W = W+Z*a; R = R-Y*a; P.append(Z); Q.append(Y)
    return h, W

def deflated(op, B, M, C, steps=100, floor=.01, stop=None):
    """block COCG deflated by the library modes, stopped by the residual; same iteration as the proposed method, without correction and estimate"""
    return cocg(op, B, M, C, steps=steps, floor=floor, stop=stop)
