import numpy as np, torch
from src.correction.arraymodel import *
D="cuda" if torch.cuda.is_available() else "cpu"; C=torch.complex128
def setup(n=3,N=4,r=6):
    lib=Library([box(4,7,3,5,3.-.2j),box(4,7,5,4,5.),box(4,7,6,6,2.)],.25,N,r,dev=D,dtype=C); ty=np.random.default_rng(0).integers(3,size=(n,n)); L=Layout(lib,ty); B=L.op.plane([[0,0,1],[.6,0,-.8]],[[1,0,0],[0,1,0]]); return lib,ty,L,B
def test_table_equals_projection_and_identities():
    for n,N in((3,4),(4,4)):
        lib,ty,L,B=setup(n,N); V=torch.zeros(L.op.N,n*n*6,dtype=C,device=D)
        for e,I,q in L.g:
            for k,s in enumerate(e.tolist()): V[I[k],s*6:s*6+6]=lib.V[q]
        A=L.op.dense(); E=V.T@A@V; S0,eta,W,R=L.one_shot(B); S=B.T@torch.linalg.solve(A,B); W2=V@torch.linalg.solve(E,V.T@B); assert (W-W2).norm()<1e-9*W.norm() and (V.T@R).norm()<1e-9*B.norm()
        assert (S-S0-R.T@torch.linalg.solve(A,R)).abs().max()<1e-9*S.abs().max()                     # Proposition 1
        M=torch.stack([L.M(c[:,None])[:,0] for c in torch.eye(L.op.N,dtype=C,device=D)],1); O=A-torch.linalg.inv(M); assert (S-S0-eta+R.T@M@O@torch.linalg.solve(A,R)).abs().max()<1e-9*S.abs().max()   # Proposition 2
def test_single_element_is_exact_after_correction():
    lib,ty,L,B=setup(1,2,2); S0,eta,_,_=L.one_shot(B); S=B.T@torch.linalg.solve(L.op.dense(),B); assert (S-S0).abs().max()>1e-6*S.abs().max() and (S-S0-eta).abs().max()<1e-10*S.abs().max()
def test_deflated_cocg_keeps_orthogonality():
    _,_,L,B=setup(); h,W=cocg(L.op,B,L.M,L.C,floor=1e-9,steps=60); R=B-L.op.A(W); assert h[-1][2]<1e-9 and L.C(R).norm()<1e-7*W.norm() and len(h)<len(cocg(L.op,B,L.M,None,floor=1e-9,steps=200)[0])
