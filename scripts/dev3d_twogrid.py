"""Development: two-grid element inverse on mesh h/2. Same seeds as dev3d_fineK.py."""
import sys,time; sys.path.insert(0,"."); import numpy as np,torch; from src.correction.arraymodel import *; from experiments.study3d import pattern,request
torch.set_grad_enabled(False); P,H,n=16,10,5; f=2; kh=2*np.pi/60; sync=torch.cuda.synchronize
a=VIE3(torch.ones(4,4,4,dtype=torch.complex128).cuda()*2,kh,torch.complex128); b=VIE3(torch.ones(2,2,2,dtype=torch.complex128).cuda()*2,2*kh,torch.complex128); X=torch.zeros(64,8,dtype=torch.complex128).cuda(); ii=torch.arange(64).cuda(); X[ii,(ii//32)*4+(ii//8%2)*2+ii//2%2]=8**-.5; Pr=torch.block_diag(X,X,X); print("coarse = projected fine matrix: %.1e"%float((Pr.T@a.dense()@Pr-b.dense()).norm()/b.dense().norm()),flush=True)
ker=kernel_octant(kh,H*f,n*P*f,n*P*f)
for w in((5,13),(12,15)):
    for s in range(2):
        rng=np.random.default_rng([556,s]); p=[np.kron(pattern(rng,H,P,w,rng.uniform(3,9)*(1-.02j)-1,"box"),np.ones((2,)*3)) for _ in range(3)]; ty=rng.integers(3,size=(n,n))
        for K in(None,48):
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); sync(); t=time.time(); lib=Library(p,kh,n,32,ker,K=K,twogrid=True); sync(); tl=time.time()-t; L=Layout(lib,ty); B=request(L.op,np.random.default_rng(s)); S,e,_,_=L.one_shot(B); sync(); t=time.time(); h,_=cocg(L.op,B,L.M,L.C,floor=1e-4,steps=60); sync(); tt=(time.time()-t)/len(h); E=lambda X:float((X.cpu()-h[-1][0]).abs().max()/h[-1][0].abs().max()); g,_=cocg(L.op,B,L.M,None,floor=.01,steps=200)
            print(f"{w} {s} N {L.op.N} K {K} lib {tl:.0f}s mem {torch.cuda.max_memory_allocated()/1e6:.0f} | plain {E(S):.4f} corr {E(S+e):.5f} eta/err {float(e.abs().max()/h[-1][0].abs().max())/E(S):.2f} to1e-4 {len(h)-1} ({tt*1e3:.0f} ms) last {h[-1][2]:.0e} COCG {len(g)-1}",flush=True); del lib,L
