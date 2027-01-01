"""Paired online times on independent libraries: one layout per library, 12 libraries per case (new seed 77001; not used elsewhere), randomised order of methods, median of three repetitions (plain COCG: one).
Set-up (look-up and factorisation of E) is charged to every method that uses the reduced model, not to plain COCG. python experiments/cbfm_time.py free8 free16 fine8 fine10"""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.cbfm3d import *; from experiments.cbfm_stats import factor
CASE=dict(free8=(8,1),free16=(16,1),fine8=(8,2),fine10=(10,2))
def go(c,nl=12):
    n,f=CASE[c]; lam=30*f; s="fine" if f==2 else "test"; q={m:factor(s,m) for m in("proposed","cocg",*METH)}; ker=kernel(lam,10*f,n*16*f); out=[]; t0=time.time()
    for i in range(nl):
        rng=np.random.default_rng([77001,n,f,i]); p=[np.kron(pattern(rng,10,16,(5,13),rng.uniform(3,9)*(1-1j*rng.uniform(0,.05))-1,"box"),np.ones((f,)*3)) for _ in range(6)]; ty=rng.integers(6,size=(n,n)); torch.cuda.empty_cache(); sync(); t=time.perf_counter(); lib=Library(p,2*np.pi/lam,n,32,ker,**(dict(K=48,twogrid=True) if f==2 else {})); sync(); tl=time.perf_counter()-t; torch.cuda.empty_cache()
        L=Layout(lib,ty,coarse=False); B=request(L.op,rng); t4=torch.from_numpy(ty.ravel()).cuda(); L.factor(t4); v=[]
        for _ in range(3): sync(); t=time.perf_counter(); L.factor(t4); sync(); v.append(time.perf_counter()-t)
        ref=cocg(L.op,B,L.M,L.C,floor=3e-5,steps=80); rr=ref[0][-1][2]; ref=ref[0][-1][0]; E=lambda X:float((X-ref).abs().max()/ref.abs().max()); o=dict(case=c,i=i,N=L.op.N,lib=tl,setup=float(np.median(v)),ref_res=rr)
        rule=lambda m,first=0:(lambda k,S,e,r:k>=first and r<=TAUM and q[m]*(r+KAPPA)<=.01); J=dict(proposed=lambda:cocg(L.op,B,L.M,L.C,floor=3e-5,stop=lambda k,S,e,r:q["proposed"]*(float(e.abs().max())/float((S+e).abs().max())+KAPPA)<=.01)[0],cocg=lambda:cocg(L.op,B,L.M,None,floor=3e-5,steps=300,stop=rule("cocg",1))[0]); J.update({k:(lambda k=k:METH[k](L.op,B,L.M,L.C,floor=3e-5,stop=rule(k))[0]) for k in METH})
        for k in rng.permutation(list(J)):
            v=[]
            for _ in range(1 if k=="cocg" else 3): sync(); t=time.perf_counter(); h=J[k](); sync(); v.append(time.perf_counter()-t)
            r=h[-1][2]; o[k]=dict(t=float(np.median(v))+(0 if k=="cocg" else o["setup"]),steps=len(h)-1,err=E(h[-1][0]+(h[-1][1] if k=="proposed" else 0)),acc=bool(k=="proposed" or (r<=TAUM and q[k]*(r+KAPPA)<=.01)))
        out.append(o); del L,B,lib
    (RAW/f"cbfm_time_{c}.json").write_text(json.dumps(out))
    for k in J: print(c,k,"%.0f ms"%(1e3*np.median([o[k]["t"] for o in out])),"ratio %.2f (%.2f-%.2f)"%tuple(f([o[k]["t"]/o["proposed"]["t"] for o in out]) for f in(np.median,min,max)),[o[k]["steps"] for o in out],"err %.4f"%max(o[k]["err"] for o in out),"acc",sum(o[k]["acc"] for o in out),"%.0fs"%(time.time()-t0),flush=True)
if __name__=="__main__": [go(c) for c in sys.argv[1:]]
