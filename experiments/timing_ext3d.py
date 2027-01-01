"""Measured online times on mesh h/2 and on a substrate, idle GPU; same protocol as timing3d.py (one warm-up layout, then nl layouts, tau = 1 %).
Rules: fine calibration for h/2, free-space calibration for the substrate. Seeds 44101 (fine), 54101 (substrate).  python experiments/timing_ext3d.py fine sub | smoke"""
import sys,time,json; from pathlib import Path; R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R))
from experiments.study3d import *; from experiments.analyse3d import calib,KAPPA,load as ld,qt,score; from experiments.substrate3d import refl; from src.physics.halfspace import waves
def one(kind,n,nl=5,seed0=0):
    f=2 if kind=="fine" else 1; lam=30*f; kh=2*np.pi/lam; rng=np.random.default_rng([(44101 if f==2 else 54101)+seed0,n]); Q=calib(); q,qc=Q["q32"],Q["qc"]
    if f==2: C=ld("finecal"); q=max(1.,qt([score(c["r"]["32"],1,2) for c in C])); qc=qt([score(c["cocg"][1:],0,3) for c in C])
    nt=6; p=[pattern(rng,10,16,(5,13),rng.uniform(3,9)*(1-1j*rng.uniform(0,.05))-1,"box") for _ in range(nt)]; p=[np.kron(c,np.ones((f,)*3)) for c in p]; ker=kernel(lam,10*f*(1 if f==2 else 2),n*16*f)[:,:10*f]; kw=dict(K=48,twogrid=True) if f==2 else dict(refl=refl(lam,4.,10,n*16)); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); sync(); t=time.perf_counter(); lib=Library(p,kh,n,32,ker,**kw); sync(); tl=time.perf_counter()-t; torch.cuda.empty_cache(); out=[]
    for l in range(nl+1):
        ty=rng.integers(nt,size=(n,n)); L=Layout(lib,ty,coarse=False)
        B=request(L.op,rng) if f==2 else L.op.waves([waves(4.,kh,s,np.arccos(rng.uniform(.5,1)),rng.uniform(0,2*np.pi),rng.choice(["s","p"])) for s in("above",rng.choice(["above","below"]))])
        t4=torch.from_numpy(ty.ravel()).cuda(); sync(); t=time.perf_counter(); L.factor(t4); sync(); a=time.perf_counter(); h,_=cocg(L.op,B,L.M,L.C,floor=3e-5,stop=lambda k,S,e,res:q*(float(e.abs().max())/float((S+e).abs().max())+KAPPA)<=.01); sync(); b=time.perf_counter(); g,_=cocg(L.op,B,L.M,None,floor=3e-5,steps=600,stop=lambda k,S,e,res:k>0 and qc*(res+KAPPA)<=.01); sync(); c=time.perf_counter(); h2,_=cocg(L.op,B,L.M,L.C,floor=3e-5,steps=80); ref=h2[-1][0]; E=lambda X:float((X-ref).abs().max()/ref.abs().max())
        if l: out.append(dict(kind=kind,n=n,N=L.op.N,lib=tl,setup=a-t,solve=b-a,steps=len(h)-1,err=E(h[-1][0]+h[-1][1]),cocg=c-b,cocg_steps=len(g)-1,cocg_err=E(g[-1][0]),cocg_res=g[-1][2],ref_res=h2[-1][2],mem=torch.cuda.max_memory_allocated()/1e6))
        del L,B
    md=lambda k:float(np.median([y[k] for y in out])); print(kind,n,"N %.0f lib %.1fs setup %.0f solve %.0f ms steps %.0f err %.4f | COCG %.0f ms %.0f steps err %.4f res %.3f | mem %.0f ref %.0e"%(md("N"),tl,1e3*md("setup"),1e3*md("solve"),md("steps"),max(y["err"] for y in out),1e3*md("cocg"),md("cocg_steps"),max(y["cocg_err"] for y in out),max(y["cocg_res"] for y in out),out[-1]["mem"],max(y["ref_res"] for y in out)),flush=True); del lib; return out
if __name__=="__main__":
    if sys.argv[1]=="smoke": [one(k,2,1,700000) for k in("fine","sub")]
    else:
        o=[x for k in sys.argv[1:] for n in((4,8,10) if k=="fine" else (4,8,16)) for x in one(k,n)]; (RAW/"timing_ext3d.json").write_text(json.dumps(o)); print("TIMING EXT COMPLETE",flush=True)
