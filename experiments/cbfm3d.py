"""CBFM-enhanced iterative baselines on the query sets of study3d/fine3d (same generators, same right-hand sides). FROZEN before any held-out query was run with them.
All start from the same reduced solution and use the same library and coupling table as the proposed method; each stops by the relative residual, scaled by its own factor from the calibration set (same conformal rule, analyse3d).
python experiments/cbfm3d.py run cal test ... | iter | time"""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.study3d import *; from experiments.fine3d import SF,up; from experiments.analyse3d import load as ld,qt,score,KAPPA,TAUM,calib; from src.correction.cbfm import deflated,jacobi_fixed,jacobi_iterates,gmres
METH=dict(deflated=deflated,jacobi=jacobi_fixed,gmres=gmres)
def build(split,i):
    if split in SF:
        seed,_,n,w=SF[split]; rng=np.random.default_rng([seed,i]); lam=int(rng.choice((27,30,33)))*2; ker=kernel(lam,20,2*n*16); p=[up(pattern(rng,10,16,w,rng.uniform(3,9)*(1-1j*rng.uniform(0,.05))-1,"box")) for _ in range(4)]; ty=rng.integers(4,size=(n,n)); lib=Library(p,2*np.pi/lam,n,32,ker,K=48,twogrid=True)
    else: lam,ker,p,ty,rng=query(split,i); n=len(ty); lib=Library(p,2*np.pi/lam,n,32,ker)
    L=Layout(lib,ty); return L,request(L.op,rng)
def tr(h,ref): return [[float((x[0]-ref).abs().max()/ref.abs().max()),0.,0.,float(x[2])] for x in h]
def run(split):
    n=SF[split][1] if split in SF else S[split][1]; out=[]; t=time.time()
    for i in range(n):
        torch.cuda.empty_cache(); L,B=build(split,i); h,_=cocg(L.op,B,L.M,L.C,floor=3e-5,steps=80); ref=h[-1][0]; rr=h[-1][2]; o=dict(N=L.op.N,deflated=tr(h,ref),ref_res=rr)
        old=ld(split)[i]; assert old["N"]==L.op.N and abs(o["deflated"][0][0]-old["r"]["32"][0][0])<1e-3*max(1,10*old["r"]["32"][0][0]) or rr>1e-3 or old["ref_res"]!=old["ref_res"],(split,i,o["deflated"][0],old["r"]["32"][0])
        for k in("jacobi","gmres"): o[k]=tr(METH[k](L.op,B,L.M,L.C,floor=3e-4,steps=40)[0],ref)
        out.append(o); del L,B
        if i%8==7: print(split,i+1,"%.0fs"%(time.time()-t),flush=True)
    (RAW/f"cbfm3d_{split}.json").write_text(json.dumps(out)); print(split,"saved",flush=True)
def iterates(nq=8):
    """basis from the iterates themselves; expensive without a table, so the first nq queries of two sets only"""
    o={}
    for s in("test","tight"):
        o[s]=[]
        for i in range(nq):
            torch.cuda.empty_cache(); L,B=build(s,i); ref=cocg(L.op,B,L.M,L.C,floor=3e-5,steps=80)[0][-1][0]; T={}; sync(); h,_=jacobi_iterates(L,B,steps=12,floor=1e-3,keep=13,timing=T); W=L.M(B); pj=[]
            for _ in range(13): pj.append(float(((B.T@W).cpu()-ref).abs().max()/ref.abs().max())); W=W+L.M(B-L.op.A(W))
            o[s].append(dict(trace=tr(h,ref),plain=pj,form=T["form"],rest=T["rest"])); print(s,i,[round(x[0],4) for x in o[s][-1]["trace"]],"form %.1fs rest %.2fs"%(T["form"],T["rest"]),flush=True); del L,B
    (RAW/"cbfm3d_iter.json").write_text(json.dumps(o))
def factors(fine=False):
    C=json.loads((RAW/f"cbfm3d_{'finecal' if fine else 'cal'}.json").read_text()); return {k:qt([score(c[k],0,3) for c in C]) for k in METH}
def timing(nl=5):
    """same layouts as timing3d (41001) and timing_ext3d fine (44101); setup is common to all reduced methods"""
    out=[]
    for kind,n in(("free",8),("free",16),("fine",8)):
        f=2 if kind=="fine" else 1; lam=30*f; rng=np.random.default_rng([44101 if f==2 else 41001,n]); q=calib()["q32"]; F=factors(f==2)
        if f==2: q=max(1.,qt([score(c["r"]["32"],1,2) for c in ld("finecal")]))
        p=[np.kron(pattern(rng,10,16,(5,13),rng.uniform(3,9)*(1-1j*rng.uniform(0,.05))-1,"box"),np.ones((f,)*3)) for _ in range(6)]; torch.cuda.empty_cache(); lib=Library(p,2*np.pi/lam,n,32,kernel(lam,10*f,n*16*f),**(dict(K=48,twogrid=True) if f==2 else {})); torch.cuda.empty_cache()
        for l in range(nl+1):
            ty=rng.integers(6,size=(n,n)); L=Layout(lib,ty,coarse=False); B=request(L.op,rng); t4=torch.from_numpy(ty.ravel()).cuda(); sync(); t=time.perf_counter(); L.factor(t4); sync(); o=dict(kind=kind,n=n,N=L.op.N,setup=time.perf_counter()-t); ref=cocg(L.op,B,L.M,L.C,floor=3e-5,steps=80)[0][-1][0]; E=lambda X:float((X-ref).abs().max()/ref.abs().max())
            J=dict(proposed=lambda:cocg(L.op,B,L.M,L.C,floor=3e-5,stop=lambda k,S,e,r:q*(float(e.abs().max())/float((S+e).abs().max())+KAPPA)<=.01)[0])
            for k in METH: J[k]=lambda k=k:METH[k](L.op,B,L.M,L.C,floor=3e-5,stop=lambda j,S,e,r:r<=TAUM and F[k]*(r+KAPPA)<=.01)[0]
            for k in rng.permutation(list(J)) if False else J:
                v=[]
                for _ in range(3): sync(); t=time.perf_counter(); h=J[k](); sync(); v.append(time.perf_counter()-t)
                o[k]=dict(t=float(np.median(v)),steps=len(h)-1,err=E(h[-1][0]+(h[-1][1] if k=="proposed" else 0)))
            if l: out.append(o)
            del L,B
        for k in J: print(kind,n,k,"setup+solve %.0f ms steps %s err %.4f ratio %.2f"%(1e3*np.median([o["setup"]+o[k]["t"] for o in out[-nl:]]),[o[k]["steps"] for o in out[-nl:]],max(o[k]["err"] for o in out[-nl:]),np.median([(o["setup"]+o[k]["t"])/(o["setup"]+o["proposed"]["t"]) for o in out[-nl:]])),flush=True)
        del lib
    (RAW/"cbfm3d_time.json").write_text(json.dumps(out))
if __name__=="__main__":
    a=sys.argv[1:]
    if a[0]=="run": [run(s) for s in a[1:]]
    elif a[0]=="iter": iterates()
    elif a[0]=="time": timing()
