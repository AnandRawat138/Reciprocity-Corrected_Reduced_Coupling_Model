"""Two tests suggested by the comparison with IEEE TAP papers. python experiments/extras.py austria design"""
import json,sys,time; from pathlib import Path; R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R))
from experiments.evaluate import *
def q4(): return json.loads((RAW/"calibration.json").read_text())["q"]
@torch.no_grad()
def austria():
    """'Austria' profile (two disks above a ring), 64x64 cells of the training size: a compact two-dimensional object unlike any training array."""
    net=load("gsnso_s0"); n=64; y,x=np.meshgrid((np.arange(n)-31.5)/32,(np.arange(n)-31.5)/32,indexing="ij"); s=np.hypot(x-.3,y-.6)<.2; s|=np.hypot(x+.3,y-.6)<.2; r=np.hypot(x,y+.2); s|=(r<.6)&(r>.3); out=[]
    for eps in (2.,3.,4.,6.,9.):
        for f in (.8,1.,1.2):
            chi=torch.from_numpy((s*(eps-1)).astype(np.complex64))[None].cuda(); kh=torch.tensor([2*np.pi/32*f]); th=torch.arange(4).double()*np.pi/2; op=VIE(chi,kh); od=VIE(chi,kh,torch.complex128); b=op.plane(th); w=solve_dense(od,od.plane(th)); S=bil(od.plane(th),w)[0]; rec=dict(eps=eps,f=f)
            for t in MAIN:
                M=CLS[t](op) if t in CLS else op_apply(net,op,chi,kh); g=goal_galerkin(op,b,M,.01,q=q4()[t+"|4"]["0.1"],kappa=KAPPA,max_iter=40,history=True,safeguard=None if t in CLS else jacobi(op),q_safe=q4()["jacobi|4"]["0.1"]); e=[float((h[2]-S).abs().max()/S.abs().max()) for h in g.history]; rec[t]=dict(e0=e[0],final=e[-1],it=g.iters,accepted=bool(g.accepted.all()))
            rec["field0"]=float(rel(net(chi,kh,b)*op.mask,w.to(torch.complex64)).mean()); out.append(rec); print(rec,flush=True)
    save("austria",out)
@torch.no_grad()
def design():
    """Screening of 400 graded dielectric deflectors (256 cells, about 8 wavelengths): maximise transmitted bistatic amplitude at +20 deg from normal incidence.
    Every candidate is evaluated by LU, by the classical method and by GSNSO at 5 % tolerance (fallback included)."""
    net=load("gsnso_s0"); rng=np.random.default_rng(20261231); Q=q4(); inc=-np.pi/2; st=np.deg2rad(-70.); th=torch.tensor([inc,st+np.pi]); out=dict(cands=[]); T=dict(lu=0.,jacobi=0.,block=0.,gsnso=0.); S_={k:[] for k in T}; fb=dict(jacobi=0,block=0,gsnso=0)
    for i in range(-3,12 if SMOKE else 400):
        P=int(rng.integers(12,17)); per=int(rng.integers(5,8)); H=int(rng.integers(12,25)); e=rng.uniform(4,12); w0,w1=np.sort(rng.uniform(.25,.95,2)); chi=np.zeros((32,256),np.complex64); y0=(32-H)//2
        for n in range(240//P):
            t=(n%per)/(per-1); w=max(3,int(round((w0+(w1-w0)*t)*(P-1)))); xs=8+n*P+(P-w)//2; chi[y0:y0+H,xs:xs+w]=e-1
        kh=torch.tensor([2*np.pi/32]); X=torch.from_numpy(chi)[None].cuda()
        def it(t):
            o=VIE(X,kh); r=goal_galerkin(o,o.plane(th),CLS[t](o) if t in CLS else op_apply(net,o,X,kh),.05,q=Q[(t if t in CLS else "gsnso_s0")+"|2"]["0.1"],kappa=KAPPA,max_iter=300 if t in CLS else 40,safeguard=None if t in CLS else jacobi(o),q_safe=Q["jacobi|2"]["0.1"])
            if bool(r.accepted.all()): return r.S
            fb[t]+=i>=0; return lu(X,kh,th)[0]
        for t,f in(("lu",lambda:lu(X,kh,th)[0]),("jacobi",lambda:it("jacobi")),("block",lambda:it("block")),("gsnso",lambda:it("gsnso"))):
            r,s=timed(f)
            if i>=0: T[t]+=s; S_[t].append(float(abs(r[0,1])*ff_scale(kh[0])))
        if i>=0: out["cands"].append(dict(P=P,per=per,H=H,eps=float(e),w0=float(w0),w1=float(w1)))
    A={k:np.array(v) for k,v in S_.items()}; top=lambda v:set(np.argsort(-v)[:10].tolist())
    out.update(total_seconds=T,fallback=fb,F=S_,best={k:int(v.argmax()) for k,v in A.items()},top10_overlap={k:len(top(A[k])&top(A["lu"])) for k in A},max_err={k:float((abs(A[k]-A["lu"])/A["lu"].max()).max()) for k in A}); print({k:v for k,v in out.items() if k not in("cands","F")}); save("design",out)
if __name__=="__main__":
    for a in sys.argv[1:]: globals()[a]()
