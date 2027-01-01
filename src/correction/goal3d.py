"""Goal-oriented block GCR for (N,M) vectors: same algorithm as correction/galerkin.py, all excitations kept active."""
import torch


def goal_gcr(op, B, M, steps=200, floor=2e-5, max_mem=2.5e9, stop=None):
    """Returns (history, W). history per step: (first-order output B^T W, S_W, eta, max relative residual).
    stop(step, S1, S_W, eta, res) -> True ends the run."""
    bn = B.norm(dim=0); R = B.clone(); W = torch.zeros_like(B); P = []; Q = []; h = []; S1 = S = torch.zeros(B.shape[1], B.shape[1], dtype=B.dtype)
    for it in range(steps + 1):
        Z = M(R); res = float((R.norm(dim=0)/bn).max()); eta = (R.T@Z).cpu(); eta = (eta + eta.T)/2; h.append((S1, S, eta, res))
        if res < floor or (stop and it and stop(it, S1, S, eta, res)) or (len(P) + 1)*2*B.numel()*8 > max_mem: break
        A = op.A(Z)
        for _ in range(2):
            for p, q in zip(P, Q): H = q.mH@A; A = A - q@H; Z = Z - p@H
            G = A.mH@A; G = (G + G.mH)/2; e, V = torch.linalg.eigh(G.to(torch.complex128)); k = e > 1e-10*e[-1]; T = (V[:, k]/e[k].sqrt()).to(B.dtype); A = A@T; Z = Z@T
        W = W + Z@(A.mH@R); R = B - op.A(W); P.append(Z); Q.append(A); S1 = (B.T@W); S = S1 + W.T@R; S1 = S1.cpu(); S = S.cpu(); S = (S + S.T)/2
    return h, W


def diag3(op):
    c = (1/op.inv).repeat(3)[:, None]; return lambda r: c*r


def element_blocks(op, labels):
    """Exact inverse for every scatterer element; identical elements (same voxel pattern and material) share one inverse.
    labels: integer element id per scatterer cell."""
    lib = {}; nc = len(op.cells); nz, ny, nx = op.n; c = op.cells
    X = torch.stack([c//(ny*nx), c//nx % ny, c % nx], 1)
    for l in labels.unique().tolist():
        s = (labels == l).nonzero()[:, 0]; x = X[s] - X[s].min(0).values; key = (x.cpu().numpy().tobytes(), op.inv[s].cpu().numpy().round(6).tobytes()); lib.setdefault(key, []).append(s)
    G = []
    for L in lib.values():
        I = torch.stack(L); inv = torch.linalg.inv(op.dense(I[0])); G.append((torch.cat([I, I+nc, I+2*nc], 1), (inv + inv.T)/2))

    def apply(r):
        o = torch.empty_like(r)
        for I, V in G: o[I] = torch.einsum("ab,ebm->eam", V, r[I])
        return o
    apply.distinct = len(G); return apply
