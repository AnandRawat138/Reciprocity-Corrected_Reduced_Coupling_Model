"""Held-out queries on a half-space substrate. Everything is frozen: r = 32, exact element inverses (elements on the substrate), acceptance factor q from the FREE-SPACE calibration set.
subfine: mesh h/2 with the two-grid inverse, factor from finecal. Waves arrive from or leave to air or substrate at random.  python experiments/substrate3d.py sub sub16 subfine"""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.study3d import *; from src.physics.halfspace import reflected_kernel,waves
SS=dict(sub=(51101,40,8,1),sub16=(52101,10,16,1),subfine=(53101,12,6,2)); P,H=16,10; ES=(2.1,4.,9.); mem={}
def refl(lam,es,H,N):
    f=KC/f"refl_{lam}_{es}_{H}_{N}.npy"
    if not f.exists(): r,_=reflected_kernel(2*np.pi/lam,es,H,N,N,kernel(lam,2*H,N)); np.save(f,r)
    return np.load(f)
def run(split,seed0=0,nq=None,save=True):
    seed,q0,n,f=SS[split]; out=[]; t0=time.time()
    for i in range(nq or q0):
        rng=np.random.default_rng([seed+seed0,i]); lam=int(rng.choice((27,30,33) if split!="subfine" else (30,)))*f; es=float(rng.choice(ES if split=="sub" else (2.1,4.))); R=refl(lam,es,H*f,n*P*f); ker=kernel(lam,2*H*f,n*P*f)[:,:H*f]; kh=2*np.pi/lam; nt=6 if f==1 else 4; p=[pattern(rng,H,P,(5,13),rng.uniform(3,9)*(1-1j*rng.uniform(0,.05))-1,"box") for _ in range(nt)]; p=p if f==1 else [np.kron(c,np.ones((2,)*3)) for c in p]; ty=rng.integers(nt,size=(n,n)); torch.cuda.empty_cache(); sync(); t=time.perf_counter()
        kw={} if f==1 else dict(K=48,twogrid=True,refl_coarse=refl(lam//2,es,H,2*P)); lib=Library(p,kh,n,32,ker,refl=R,**kw); sync(); tl=time.perf_counter()-t; L=Layout(lib,ty)
        W=[waves(es,kh,"above",np.arccos(rng.uniform(.5,1)),rng.uniform(0,2*np.pi),rng.choice(["s","p"])),waves(es,kh,rng.choice(["above","below"]),np.arccos(rng.uniform(.5,1)),rng.uniform(0,2*np.pi),rng.choice(["s","p"]))]; B=L.op.waves(W); L.one_shot(B); sync(); t=time.perf_counter(); L.one_shot(B); sync(); t1=time.perf_counter()-t; h,_=cocg(L.op,B,L.M,L.C,floor=3e-5,steps=80); ref=h[-1][0]; sync(); t=time.perf_counter(); g,_=cocg(L.op,B,L.M,None,floor=1e-3,steps=300); sync(); tc=(time.perf_counter()-t)/len(g)
        out.append(dict(N=L.op.N,lam=lam,es=es,lib_s=tl,shot=t1,cocg_step=tc,ref_res=h[-1][2],r={"32":trace(h,ref)},cocg=trace(g,ref),isolated=trace([((B.T@L.M(B)).cpu(),torch.zeros(2,2),1.)],ref)[0][0])); del lib,L
        if i%4==3 or not save: o=out[-1]; print(split,i+1,"%.0fs"%(time.time()-t0),"N",o["N"],"lib %.1f shot %.3f"%(tl,t1),"plain/corr/eta",[round(x,5) for x in o["r"]["32"][0][:3]],"steps",len(h)-1,"COCG",len(g)-1,"ref %.0e"%o["ref_res"],flush=True)
    if save: (RAW/f"study3d_{split}.json").write_text(json.dumps(out)); print(split,"saved",flush=True)
if __name__=="__main__":
    if sys.argv[1]=="smoke": [run(s,700000,1,False) for s in sys.argv[2:]]
    else:
        for s in sys.argv[1:]: run(s)
