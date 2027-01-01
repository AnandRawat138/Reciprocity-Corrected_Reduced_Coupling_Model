"""Development: behaviour of the CBFM baselines; seeds 660xxx used nowhere else."""
import sys,time; sys.path.insert(0,"."); from experiments.study3d import *; from src.correction.cbfm import *
for n,w in((6,(5,13)),(6,(12,15)),(8,(5,13))):
    for s in range(2):
        rng=np.random.default_rng([660001,n,w[0],s]); ker=kernel(30,10,n*16); p=[pattern(rng,10,16,w,rng.uniform(3,9)*(1-.02j)-1,"box") for _ in range(4)]; ty=rng.integers(4,size=(n,n)); lib=Library(p,2*np.pi/30,n,32,ker); L=Layout(lib,ty); B=request(L.op,rng); ref=cocg(L.op,B,L.M,L.C,floor=3e-5,steps=80)[0][-1][0]; E=lambda X:float((X-ref).abs().max()/ref.abs().max())
        for nm,f in(("deflated",lambda:deflated(L.op,B,L.M,L.C,floor=1e-3)),("gmres",lambda:gmres(L.op,B,L.M,L.C,floor=1e-3)),("jac-fixed",lambda:jacobi_fixed(L.op,B,L.M,L.C,floor=1e-3)),("cocg",lambda:cocg(L.op,B,L.M,None,floor=1e-3)),("jac-iter",None)):
            T={}; sync(); t=time.perf_counter(); h,_=f() if f else jacobi_iterates(L,B,steps=8,floor=1e-3,timing=T); sync(); t=time.perf_counter()-t; print(n,w,s,nm,"steps",len(h)-1,"ms/step %.0f"%(1e3*t/len(h)),"err",[round(E(x[0]),4) for x in h[:7]],"res",[round(x[2],3) for x in h[:7]],{k:round(v*1e3/len(h)) for k,v in T.items()},flush=True)
        _,e,_,_=L.one_shot(B); S=L.one_shot(B)[0]; print("   proposed step 0: %.5f"%E((S+e).cpu()))
