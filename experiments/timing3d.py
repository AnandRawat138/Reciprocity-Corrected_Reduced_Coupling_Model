"""Complete online times of the 3-D methods (idle GPU). Same right-hand sides, tau = 1 %, rules calibrated on the same 60 queries (analyse3d.calib).
Libraries of this script use seed 41001. Reported: library (once per element set and frequency), layout set-up, solution incl. output, error estimate and continuation steps."""
import sys,time,json; from pathlib import Path; R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R))
from experiments.study3d import *; from experiments.analyse3d import calib,KAPPA
def main(ns=(4,8,12,16,20,24),nl=5,save=True):
    Q=calib(); out=[]; lam=30
    for n in ns:
        ker=kernel(lam,10,n*16); rng=np.random.default_rng([41001,n]); pats=[pattern(rng,10,16,(5,13),rng.uniform(3,9)*(1-1j*rng.uniform(0,.05))-1,"box") for _ in range(6)]; r=32 if n<=16 else 16; sync(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); t=time.perf_counter(); lib=Library(pats,2*np.pi/lam,n,r,ker); sync(); tl=time.perf_counter()-t; torch.cuda.empty_cache(); q2,qc,qd=Q[f"q{r}"],Q["qc"],Q["qc"]
        for l in range(nl+1):   # first layout: warm-up, discarded
            ty=rng.integers(6,size=(n,n)); torch.cuda.reset_peak_memory_stats(); L=Layout(lib,ty,coarse=False); B=request(L.op,rng); t4=torch.from_numpy(ty.ravel()).cuda(); sync(); t=time.perf_counter(); L.factor(t4); sync(); a=time.perf_counter(); h,_=cocg(L.op,B,L.M,L.C,floor=3e-5,stop=lambda k,S,e,res:q2*(float(e.abs().max())/float((S+e).abs().max())+KAPPA)<=.01); sync(); b=time.perf_counter(); m2=torch.cuda.max_memory_allocated()/1e6; g,_=cocg(L.op,B,L.M,None,floor=3e-5,steps=600,stop=lambda k,S,e,res:k>0 and qc*(res+KAPPA)<=.01); sync(); c=time.perf_counter()
            chi=(1/L.op.inv).repeat(3)[:,None]; sync(); d=time.perf_counter(); dg,_=cocg(L.op,B,lambda y:chi*y,None,floor=3e-5,steps=600 if n<=12 else 0,stop=lambda k,S,e,res:k>0 and qc*(res+KAPPA)<=.01); sync(); e=time.perf_counter(); h2,_=cocg(L.op,B,L.M,L.C,floor=3e-5); ref=h2[-1][0]; E=lambda X:float((X-ref).abs().max()/ref.abs().max())
            if l: out.append(dict(n=n,r=r,N=L.op.N,lib=tl,setup=a-t,solve=b-a,steps=len(h)-1,err=E(h[-1][0]+h[-1][1]),cocg=c-b,cocg_steps=len(g)-1,cocg_err=E(g[-1][0]),diag=(e-d) if n<=12 else None,diag_steps=len(dg)-1,diag_err=E(dg[-1][0]),diag_res=dg[-1][2],cocg_res=g[-1][2],mem=m2))
            del L,B
        x=out[-nl:]; md=lambda k:np.median([y[k] for y in x if y[k] is not None] or [np.nan]); print(f"n {n} N {md('N'):.0f} r {r} lib {tl:.1f}s setup {md('setup')*1e3:.0f} solve {md('solve')*1e3:.0f} ms steps {md('steps'):.0f} err {max(y['err'] for y in x):.4f} | COCG {md('cocg')*1e3:.0f} ms {md('cocg_steps'):.0f} steps err {max(y['cocg_err'] for y in x):.4f} res {md('cocg_res'):.3f} | diag {md('diag')*1e3:.0f} ms {md('diag_steps'):.0f} res {md('diag_res'):.3f} | mem {md('mem'):.0f}MB",flush=True); del lib
    if save: (RAW/"timing3d.json").write_text(json.dumps(out))
if __name__=="__main__": main()
