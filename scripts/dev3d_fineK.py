"""Development: choice of K and number of snapshots for the compact inverse; ordinary and nearly touching elements, mesh h, exact inverse as reference."""
import sys; sys.path.insert(0,"."); import numpy as np,torch; from src.correction.arraymodel import *; from experiments.study3d import pattern,request,kernel
torch.set_grad_enabled(False); P,H,n=16,10,6; kh=2*np.pi/30; ker=kernel(30,H,n*P)
for w in((5,13),(12,15)):
    C=[]
    for s in range(2): rng=np.random.default_rng([556,s]); C.append(([pattern(rng,H,P,w,rng.uniform(3,9)*(1-.02j)-1,"box") for _ in range(3)],rng.integers(3,size=(n,n)))) 
    for K,nf in((None,160),(48,160),(64,160),(96,160),(64,320),(96,320)):
        o=[]
        for s,(p,ty) in enumerate(C):
            lib=Library(p,kh,n,32,ker,K=K,nf=nf); L=Layout(lib,ty); B=request(L.op,np.random.default_rng(s)); S,e,_,_=L.one_shot(B); h,_=cocg(L.op,B,L.M,L.C,floor=1e-4,steps=60); E=lambda X:float((X.cpu()-h[-1][0]).abs().max()/h[-1][0].abs().max()); g,_=cocg(L.op,B,L.M,None,floor=.01,steps=200); o.append(f"plain {E(S):.4f} corr {E(S+e):.5f} eta/err {float(e.abs().max()/h[-1][0].abs().max())/E(S):.2f} to1e-4 {len(h)-1} COCG {len(g)-1}"); del lib,L
        print(w,K,nf,*o,sep=" | ",flush=True)
