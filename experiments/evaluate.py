"""All learned-model and solver evaluations. Writes results/raw/*.json only from computed values.
Sections (run separately or together): python experiments/evaluate.py accuracy trace calibrate timing scaling
 accuracy : single-pass field / amplitude error of each trained model on every split (Exp. 1,2,3,4)
 trace    : per-iteration records of the correction for several operators M and requests (Exp. 4,5,6)
 timing   : end-to-end online wall-clock at fixed tolerance incl. preprocessing and fallback (Exp. 6)
 scaling  : aperture 128..1024 cells against dense LU and classical iteration (Exp. 9)"""
import json,sys,time
from pathlib import Path
R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R))
import numpy as np,torch
from src.training.train import *; from src.correction.galerkin import *; from src.geometry.arrays import sample
from src.physics.vie import *; from src.uncertainty.conformal import *
import os; SMOKE=bool(os.environ.get("GSNSO_SMOKE"))  # tiny run into a scratch folder, never used for reporting
D="cuda"; RAW=R/("results/logs/_smoke" if SMOKE else "results/raw"); RAW.mkdir(exist_ok=True);
if SMOKE:
    _S=Split
    def Split(name,n=None,**k): return _S(name,12 if name=="cal" else 3,**k)
SPL=["test","ood_geom","ood_freq","ood_mat","ood_exc","ood_size","ood_size4"]
CLS=dict(jacobi=jacobi,block=lambda op:block_jacobi(op,64))   # classical operators; slab width 64 chosen on development arrays (scripts/dev_block2.py)
MAIN=("jacobi","block","gsnso_s0")
def load(t):
    p=R/f"checkpoints/{t}.pt"
    z=torch.load(p,weights_only=False); a=z["args"]; n=build(a["model"],a["ch"],a["layers"],a["width"],a.get("bound",0.),a.get("damp",0.)); n.load_state_dict(z["net"]); return n.cuda().eval()
def done(t): return (R/f"results/logs/train_{t}.json").exists()
sync=torch.cuda.synchronize
def save(n,o): (RAW/f"{n}.json").write_text(json.dumps(o)); print("wrote",n,flush=True)
def op_apply(net,op,chi,kh):
    c=net.prepare_fast(chi,kh); return lambda r:net.apply_fast(r,c)*op.mask

@torch.no_grad()
def accuracy():
    old=json.loads((RAW/"accuracy.json").read_text()) if (RAW/"accuracy.json").exists() else {}
    tags=[p.stem[6:] for p in sorted((R/"results/logs").glob("train_*.json")) if not p.stem.startswith(("train_lr_","train_dev_","train_abl_"))]
    for t in tags:
        if t in old: continue
        net=load(t); rec={}
        for s in SPL:
            if getattr(net,"fixed",False) and "size" in s: continue
            sp=Split(s,store="cpu"); E=[];SE=[];S2=[];RS=[];PH=[]
            for i in range(sp.n):
                op,chi,kh,b,w=sp.batch([i]); p=torch.cat([net(chi,kh,b[:,j:j+4]) for j in range(0,16,4)],1)*op.mask
                S=bil(b,w)[0]; P=bil(b,p)[0]; r=b-op.A(p)  # P_ij = b_i^T w_j; second-order output adds w_i^T r_j
                C=bil(b,p)[0]+bil(p,r)[0]; n=S.abs().pow(2).sum().sqrt()
                E.append(float(rel(p,w).mean())); RS.append(float(rel(op.A(p),b).mean())); SE.append(float((P-S).abs().pow(2).sum().sqrt()/n)); S2.append(float((C-S).abs().pow(2).sum().sqrt()/n))
                PH.append(float((torch.angle(P*S.conj()).abs()*S.abs()**2).sum()/S.abs().pow(2).sum()*180/np.pi))
            rec[s]=dict(field=E,residual=RS,amp=SE,amp2=S2,phase=PH)
        old[t]=rec; del net; torch.cuda.empty_cache(); print(t,{s:round(float(np.mean(v["field"])),3) for s,v in rec.items()},{s:round(float(np.mean(v["amp2"])),3) for s,v in rec.items()},flush=True); save("accuracy",old)

def requests(m):  # index subsets of the 16 uniform directions
    return {1:[4],2:[4,12],4:[0,4,8,12],16:list(range(16))}[m]

@torch.no_grad()
def trace():
    """Error, estimate and cost at each iteration for M in {jacobi, gsnso variants}, m in {2,4,16}."""
    only=[x[3:] for x in sys.argv if x.startswith("op=")]; (RAW/"trace").mkdir(exist_ok=True)
    ops=["jacobi","block"]+[t for t in ("gsnso_s0","gsnso_s0:nosafe","gsnso_s1","gsnso_s2","gsnso5k_s0","abl_full","abl_nosym","abl_nogeo","abl_nolong","abl_nodamp","abl_nounroll","abl_sup","abl_res") if done(t.split(":")[0])]
    C2=["cal_long","cal_xl"]; C2=[c for c in C2 if (R/f"data/processed/{c}.h5").exists()]   # aperture-matched calibration sets
    for t in ops:
        if only and t not in only: continue
        f=RAW/f"trace/{t.replace(':','-')}.json"; out=json.loads(f.read_text()) if f.exists() else {}   # one file per operator: parallel and resumable
        net=None if t in CLS else load(t.split(":")[0])
        for s in ["cal"]+SPL+(C2 if t in MAIN else []):
            sp=Split(s,store="cpu")
            for m in (2,4,16):
                k=f"{t}|{s}|{m}"
                if k in out: continue
                if t not in MAIN and (m!=4 or s not in("cal","test","ood_geom","ood_mat","ood_size","ood_size4")): continue
                rec=[]
                for i in range(sp.n):
                    op,chi,kh,b,w=sp.batch([i],torch.tensor(requests(m)).to(sp.th.device)); S=bil(b,w)[0].cpu(); M=op_apply(net,op,chi,kh) if net else CLS[t](op)
                    r=goal_galerkin(op,b,M,1e-5,max_iter=(80 if t=="jacobi" else 30) if m<16 else 15,history=True,safeguard=None if t in CLS or "nosafe" in t else jacobi(op)); iu=torch.triu_indices(m,m)
                    h=[]
                    for j,(mv,ap,Sc,eta,rn) in enumerate(r.history):
                        ref=float(Sc.abs().max()); e=((Sc.cpu()-S).abs()/ref)[iu[0],iu[1]]; et=(eta.abs().cpu()/ref)[iu[0],iu[1]]; ok=et<=TAU_MAX; rp=(rn[:,None]*rn[None]).cpu()[iu[0],iu[1]]
                        h.append(dict(sw=int(0<=r.switched<=j),mv=mv,ap=ap,err=float(e.max()),eta=float(et.max()),res=float(rn.max()),score=float(e.max()/(et.max()+KAPPA)) if j and et.max()<=TAU_MAX else 0.,score_out=float((e/(et+KAPPA))[ok].max()) if j and ok.any() else 0.,**(dict(es=e.tolist(),ets=et.tolist(),rp=rp.tolist()) if j in(1,2) and m==4 else {})))
                    rec.append(h)
                out[k]=rec; it=[next((j for j,x in enumerate(h) if x["err"]<.01),len(h)) for h in rec]; print(k,"median it to 1%",np.median(it),"err0 median",round(float(np.median([h[0]["err"] for h in rec])),4),flush=True); f.write_text(json.dumps(out))
        del net; torch.cuda.empty_cache()

def calibrate():
    """q for every operator / request size from the calibration split only."""
    T={}; q={}
    for f in sorted((RAW/"trace").glob("*.json")): T.update(json.loads(f.read_text()))
    save("trace",T)
    for k,rec in T.items():
        t,s,m=k.split("|")
        if s in("cal","cal_long","cal_xl"): q[f"{t}|{m}"+("" if s=="cal" else "|"+s)]={str(a):quantile([max(x["score"] for x in h) for h in rec],a) for a in (.05,.1,.2)}
    save("calibration",dict(q=q,kappa=KAPPA,tau_max=TAU_MAX,n=300)); print({k:round(v["0.1"],2) for k,v in q.items()})

@torch.no_grad()
def openems():
    """GSNSO against genuine openEMS runs (finest mesh). Queries: incidence + 3 observation directions, tol 1 %."""
    net=load("gsnso_s0"); C=json.loads((R/"results/raw/convergence.json").read_text()); q=json.loads((RAW/"calibration.json").read_text())["q"]; qs=q["jacobi|4"]["0.1"]; q=q["gsnso_s0|4"]["0.1"]; out={}
    for n,c in (list(C.items())[:2] if SMOKE else C.items()):
        z=np.load(R/f"simulations/openems/cases/{n}_r1.npz"); obs=z["obs"]; chi=torch.from_numpy(z["chi"])[None].cuda(); ks="oe2" if "oe2" in c["F"] else "oe1"; O=np.array(c["F"][ks]); O=O[0]+1j*O[1]; V=np.array(c["F"]["vie1"]); V=V[0]+1j*V[1]; F0=[];F1=[];it=[];fb=[]
        for f in z["fr"]:
            kh=torch.tensor([float(z["kh"])*f]); op=VIE(chi,kh); M=op_apply(net,op,chi,kh); a=[];b_=[]; sc=float(ff_scale(kh[0]))
            for j in range(0,72,3):
                b=op.plane(torch.tensor([float(z["theta"])]+[float(o)+np.pi for o in obs[j:j+3]])); w=torch.zeros(4,4,dtype=torch.bool,device=D); w[0,1:]=True
                r=goal_galerkin(op,b,M,.01,q=q,want=w,kappa=KAPPA,max_iter=40,history=True,safeguard=jacobi(op),q_safe=qs); a+=(r.history[0][2][0,1:]*sc).cpu().tolist(); b_+=(r.S[0,1:]*sc).cpu().tolist(); it.append(r.iters); fb.append(int(not r.accepted[0,1:].all()))
            F0.append(a);F1.append(b_)
        F0,F1=np.array(F0),np.array(F1); d=lambda a,b:float(np.linalg.norm(a-b)/np.linalg.norm(b)); zz=lambda v:[v.real.tolist(),v.imag.tolist()]
        out[n]=dict(op_vs_oe=d(F0,O),gs_vs_oe=d(F1,O),vie_vs_oe=d(V,O),op_vs_vie=d(F0,V),gs_vs_vie=d(F1,V),iters=float(np.mean(it)),fallback=float(np.mean(fb)),F0=zz(F0),F1=zz(F1)); print(n,{k:round(v,4) for k,v in out[n].items() if not isinstance(v,list)},flush=True)
    save("openems_gsnso",out)

@torch.no_grad()
def ensemble():
    """Uncertainty baseline: spread of three independently trained operators versus the dual indicator (single pass)."""
    N=[load("gsnso_s0" if SMOKE else f"gsnso_s{i}") for i in range(3)]; out={}
    for s in SPL[:-1]:
        sp=Split(s,store="cpu"); r_=[]
        for i in range(sp.n):
            op,chi,kh,b,w=sp.batch([i],torch.tensor(requests(4)).to(sp.th.device)); S=bil(b,w)[0]; W=[n(chi,kh,b)*op.mask for n in N]; P=torch.stack([bil(b,x)[0] for x in W]); mu=P.mean(0); rf=mu.abs().max()
            r0=b-op.A(W[0]); C=P[0]+bil(W[0],r0)[0]; c=N[0].prepare(chi,kh); eta=bil(r0,N[0].apply(r0,c)*op.mask)[0]; rn=(rel(r0,b)[0]).max()
            r_.append([float((P[0]-S).abs().max()/rf),float((mu-S).abs().max()/rf),float((P-mu).abs().pow(2).mean(0).sqrt().max()/rf),float((C-S).abs().max()/rf),float(eta.abs().max()/rf),float(rn)])
        out[s]=r_; print(s,np.round(np.median(r_,0),3),flush=True)
    save("ensemble",dict(columns=["err_pass","err_ensemble_mean","ens_std","err_second_order","eta","residual"],rows=out))

def lu(chi,kh,th):
    op=VIE(chi,kh); b=op.plane(th); return bil(b,solve_dense(op,b))
def timed(f,n=1):
    sync(); t=time.perf_counter(); r=f(); sync(); return r,time.perf_counter()-t

@torch.no_grad()
def timing(sizes=(("test",60),("ood_size",40),("ood_size4",20))):
    """complex64 for every method; includes kernel construction, encoder, correction and stopping test."""
    net=load("gsnso_s0"); q=json.loads((RAW/"calibration.json").read_text())["q"]; out={}
    for s,n in sizes:
        sp=Split(s,n,store="cpu"); 
        for m in (2,4,16):
            for tol in (.05,.01):
                R_={k:[] for k in("lu","jacobi_goal","jacobi_res","block","gsnso","gsnso_drop")}
                n=min(n,sp.n)
                for i in range(-2,n):   # two warm-up passes
                    op,chi,kh,b,w=sp.batch([max(i,0)],torch.tensor(requests(m)).to(sp.th.device)); th=sp.th[max(i,0)][requests(m)].cuda(); S=bil(b,w)[0]; rf=S.abs().max()
                    fb=[0]
                    def go(t_,mode):
                        o=VIE(chi,kh); r=goal_galerkin(o,o.plane(th),CLS[t_](o) if t_ in CLS else op_apply(net,o,chi,kh),tol,q=q[f"{t_}|{m}"]["0.1"],kappa=KAPPA,mode=mode,max_iter=300 if t_ in CLS else 40,safeguard=None if t_ in CLS else jacobi(o),q_safe=q[f"jacobi|{m}"]["0.1"])
                        fb[0]=int(mode!="residual" and not bool(r.accepted.all())); return lu(chi,kh,th)[0] if fb[0] else r.S   # fallback cost is included
                    for k,f in(("lu",lambda:lu(chi,kh,th)[0]),("jacobi_goal",lambda:go("jacobi","goal")),("jacobi_res",lambda:go("jacobi","residual")),("block",lambda:go("block","goal")),("gsnso",lambda:go("gsnso_s0","goal")),("gsnso_drop",lambda:go("gsnso_s0","goal_drop"))):
                        fb[0]=0; r,t=timed(f)
                        if i>=0: R_[k].append((t,float((r-S).abs().max()/rf),fb[0]))
                out[f"{s}|{m}|{tol}"]=R_; print(s,m,tol,{k:(round(1e3*float(np.median([x[0] for x in v])),1),"%.0e"%np.median([x[1] for x in v]),"viol %.2f"%np.mean([x[1]>tol for x in v])) for k,v in R_.items()},flush=True)
    save("timing",out)

@torch.no_grad()
def scaling(matched=False):
    """Aperture 128..2048 cells (new geometries, seed 4242), 1 % calibrated tolerance with each method's own q; error against LU where it fits."""
    net=load("gsnso_s0"); rng=np.random.default_rng(4242); out=[]; q=json.loads((RAW/"calibration.json").read_text())["q"]
    for nx in ((128,256) if SMOKE else (128,256,512,1024,2048)):
        for i in range(3 if SMOKE else 17):
            chi,kh,_=sample(rng,nx=nx); chi=torch.from_numpy(chi)[None].cuda(); kh=torch.tensor([kh]); N=int((chi.abs()>0).sum())
            sfx="" if not matched or nx<256 else "|cal_long" if nx<512 else "|cal_xl"   # nearest calibrated aperture
            for m in(2,4):
                th=torch.tensor([0.,1.] if m==2 else [0.,.5,1.,1.5]).double()*np.pi; r=dict(nx=nx,N=N,m=m)
                meth=dict(jacobi=lambda:goal_galerkin(o:=VIE(chi,kh),o.plane(th),jacobi(o),.01,q=q[f"jacobi|{m}{sfx}"]["0.1"],kappa=KAPPA,max_iter=300,max_basis=1200),gsnso=lambda:goal_galerkin(o:=VIE(chi,kh),o.plane(th),op_apply(net,o,chi,kh),.01,q=q[f"gsnso_s0|{m}{sfx}"]["0.1"],kappa=KAPPA,max_iter=60,max_basis=1200,safeguard=jacobi(o),q_safe=q[f"jacobi|{m}{sfx}"]["0.1"]))
                meth["block"]=lambda:goal_galerkin(o:=VIE(chi,kh),o.plane(th),CLS["block"](o),.01,q=q[f"block|{m}{sfx}"]["0.1"],kappa=KAPPA,max_iter=300,max_basis=1200)
                if N<14000: meth["lu"]=lambda:lu(chi,kh,th)
                for k,f in meth.items():
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                    try: f(); x,t=timed(f)       # first call warms the FFT-plan and memory caches of every method
                    except torch.cuda.OutOfMemoryError: r[k]=None; continue
                    r[k]=dict(sec=t,mb=torch.cuda.max_memory_allocated()/2**20,it=getattr(x,"iters",None),ok=bool(x.accepted.all()) if k!="lu" else True,S=(x.S if k!="lu" else x[0]).cpu())
                if r.get("lu"):
                    S=r["lu"]["S"]
                    for k in("jacobi","block","gsnso"): r[k]["err"]=float((r[k]["S"]-S).abs().max()/S.abs().max())
                for k in meth: r[k] and r[k].pop("S")
                if i: out.append(r)
        for m in(2,4):
            z=[x for x in out if x["nx"]==nx and x["m"]==m]; print(nx,m,"N",int(np.median([x["N"] for x in z])),{k:(round(1e3*float(np.median([x[k]["sec"] for x in z if x.get(k)] or [np.nan])),1),float(np.median([x[k]["it"] or 0 for x in z if x.get(k)] or [np.nan])),float(np.mean([x[k]["ok"] for x in z if x.get(k)] or [np.nan])),"%.0e"%np.max([x[k].get("err",0) for x in z if x.get(k)] or [np.nan])) for k in("lu","jacobi","block","gsnso")},flush=True)
    save("scaling_matched" if matched else "scaling",out)
def scaling_matched(): scaling(True)
if __name__=="__main__":
    for a in sys.argv[1:]:
        if not a.startswith("op="): globals()[a]()
