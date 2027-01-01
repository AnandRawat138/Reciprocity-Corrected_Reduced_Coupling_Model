"""Gain of the goal-oriented framework over conventional use of the SAME operator (diagonal, block, learned).
One run per geometry gives, at every step, three outputs from identical iterates: first-order B^T W, stationary S_W, and S_W + eta.
Stopping rules are compared at equal calibrated confidence (alpha = 0.1, 300 calibration arrays):
  conventional: q_r (residual + kappa) <= tau with output B^T W;   proposed: q (eta + kappa) <= tau with output S_W + eta.
Rules were fixed before any result was seen; nothing is tuned. python experiments/framework.py run|table [op]"""
import json,sys; from pathlib import Path; R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R))
from experiments.evaluate import *
SPLITS=("cal","test","ood_geom","ood_freq","ood_mat","ood_size","ood_size4")
@torch.no_grad()
def run(t):
    out={}; net=None if t in CLS else load(t)
    for s in SPLITS:
        sp=Split(s,store="cpu")
        for m in(2,4):
            rec=[]
            for i in range(sp.n):
                op,chi,kh,b,w=sp.batch([i],torch.tensor(requests(m)).to(sp.th.device)); S=bil(b,w)[0].cpu(); aux=[]
                r=goal_galerkin(op,b,op_apply(net,op,chi,kh) if net else CLS[t](op),1e-6,max_iter=100 if t=="jacobi" else 40,max_basis=1000,history=True,safeguard=None if t in CLS else jacobi(op),aux=aux); h=[]
                for (_,_,Sc,eta,rn),S1 in zip(r.history,aux):
                    Sc,eta=Sc.cpu(),eta.cpu(); f=lambda X:float((X-S).abs().max()/max(float(X.abs().max()),1e-12)); h.append([f(S1),f(Sc-eta),f(Sc),float(eta.abs().max()/Sc.abs().max()),float(rn.max()),int(0<=r.switched<=len(h))])
                rec.append(h)
            out[f"{s}|{m}"]=rec; print(t,s,m,len(rec),flush=True)
    (RAW/f"framework_{t}.json").write_text(json.dumps(out))
def table():
    K=KAPPA; out={}
    for t in("jacobi","block","gsnso_s0"):
        D=json.loads((RAW/f"framework_{t}.json").read_text())
        if t=="jacobi": QJ={}
        for m in(2,4):
            sc=lambda h,e,c:max([x[e]/(x[c]+K) for x in h[1:] if x[c]<=TAU_MAX] or [0.]); q={n:max(1.,quantile([sc(h,e,c) for h in D[f"cal|{m}"]],.1)) for n,e,c in(("conv",0,4),("res2",1,4),("goal",2,3))}
            if t=="jacobi": QJ[m]=q   # after the self-check has switched, the constant of the diagonal operator applies if larger
            qq=lambda n,x:max(q[n],QJ[m][n]) if x[5:] and x[5] else q[n]
            for s in SPLITS[1:]:
                H=D[f"{s}|{m}"]; first=lambda e,tau:float(np.median([next((j for j,x in enumerate(h) if j and x[e]<tau),len(h)) for h in H]))
                row=dict(q=q,true={n:[first(e,.05),first(e,.01)] for n,e in(("conv",0),("res2",1),("goal",2))})
                for tau in(.05,.01):
                    for n,e,c in(("conv",0,4),("res2",1,4),("goal",2,3)):
                        st=[next((j for j,x in enumerate(h) if j and qq(n,x)*(x[c]+K)<=tau),None) for h in H]; ok=[(h,j) for h,j in zip(H,st) if j is not None]
                        row[f"{n}|{tau}"]=dict(acc=len(ok)/len(H),steps=float(np.median([len(h) if j is None else j for h,j in zip(H,st)])),mean=float(np.mean([len(h) if j is None else j for h,j in zip(H,st)])),viol=float(np.mean([h[j][e]>tau for h,j in ok])) if ok else None)
                out[f"{t}|{s}|{m}"]=row
                print(f"{t:9s}{s:10s} m={m} true 1%: {row['true']['conv'][1]:.0f}/{row['true']['res2'][1]:.0f}/{row['true']['goal'][1]:.0f} | stop 1% steps {row['conv|0.01']['mean']:.1f}/{row['res2|0.01']['mean']:.1f}/{row['goal|0.01']['mean']:.1f} acc {row['conv|0.01']['acc']:.2f}/{row['goal|0.01']['acc']:.2f} viol {row['conv|0.01']['viol']}/{row['goal|0.01']['viol']} | 5% {row['conv|0.05']['mean']:.1f}/{row['goal|0.05']['mean']:.1f}")
            print("   q",{k:round(v,2) for k,v in q.items()})
    save("framework",out)
if __name__=="__main__": run(sys.argv[2]) if sys.argv[1]=="run" else table()
