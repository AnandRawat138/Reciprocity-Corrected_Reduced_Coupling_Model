"""Comparison of the proposed method with CBFM-enhanced iterations: table paper3d/tables/cbfm.tex and results/raw/cbfm3d_summary.json. Rules written before the held-out runs were finished."""
import sys,json; from pathlib import Path; R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R))
import numpy as np; from experiments.analyse3d import load,calib,qt,score,KAPPA,TAUM; # acceptance only inside the calibrated range (<= TAUM); added after the first held-out sets showed that CBFM + COCG was accepted outside it
stop=lambda h,q,c,tau,first=0:next((j for j,x in enumerate(h) if j>=first and x[c]<=TAUM and q*(x[c]+KAPPA)<=tau),len(h)-1); RAW=R/"results/raw"; rd=lambda s:json.loads((RAW/f"cbfm3d_{s}.json").read_text())
H=("test","shapes","tight","eps12","freq","size16"); F=("fine","finetight"); M=("jacobi","gmres","deflated")
Q=calib(); C=rd("cal"); CF=rd("finecal"); q={k:qt([score(c[k],0,3) for c in C]) for k in M}; qf={k:qt([score(c[k],0,3) for c in CF]) for k in M}; C0=load("finecal"); q0=dict(h=(Q["q32"],Q["qc"]),f=(max(1.,qt([score(c["r"]["32"],1,2) for c in C0])),qt([score(c["cocg"][1:],0,3) for c in C0])))
o=dict(q=q,qf=qf,sets={})
need=lambda h,e:next((j for j in range(len(h)) if all(x[e]<=.01 for x in h[j:])),len(h))
for s in H+F:
    D=rd(s); P=load(s); a=q0["f" if s in F else "h"]; r={}
    h=[d["r"]["32"] for d in P]; k=[stop(x,a[0],2,.01) for x in h]; r["proposed"]=dict(steps=float(np.mean(k)),viol=int(sum(x[j][1]>.01 for x,j in zip(h,k))),need=float(np.mean([need(x,1) for x in h])),max=max(x[j][1] for x,j in zip(h,k)),k=k)
    for m in M:
        h=[d[m] for d in D]; k=[stop(x,(qf if s in F else q)[m],3,.01) for x in h]; ok=lambda e:not e<=.01; r[m]=dict(steps=float(np.mean(k)),viol=int(sum(ok(x[j][0]) for x,j in zip(h,k))),need=float(np.mean([need(x,0) for x in h])),max=max(x[j][0] for x,j in zip(h,k)),fail=int(sum(not x[-1][3]<=.01 for x in h)),k=k)
    h=[d["cocg"] for d in P]; k=[stop(x,a[1],3,.01,1) for x in h]; r["cocg"]=dict(steps=float(np.mean(k)),viol=int(sum(x[j][0]>.01 for x,j in zip(h,k))),need=float(np.mean([need(x,0) for x in h])),k=k); r["n"]=len(D); o["sets"][s]=r
    print(s,len(D),{m:(round(v["steps"],2),"need %.2f"%v["need"],v["viol"],v.get("fail")) for m,v in r.items() if m!="n"})
print("q",q,"fine",qf,"total viol",{m:(sum(o["sets"][s][m]["viol"] for s in H),sum(o["sets"][s][m]["viol"] for s in F)) for m in ("proposed",*M,"cocg")})
if (RAW/"cbfm3d_iter.json").exists():
    I=rd("iter"); o["iter"]={s:dict(need=[need(x["trace"],0) for x in I[s]],len=[len(x["trace"]) for x in I[s]],plain_last=[x["plain"][-1] for x in I[s]],plain_min=[min(x["plain"]) for x in I[s]],rest=float(np.median([x["rest"]/len(x["trace"]) for x in I[s]])),form=float(np.median([x["form"]/len(x["trace"]) for x in I[s]]))) for s in I}; print(o["iter"])
if (RAW/"cbfm3d_time.json").exists():
    T=rd("time"); o["time"]={}
    for c in(("free",8),("free",16),("fine",8)):
        X=[t for t in T if (t["kind"],t["n"])==c]; o["time"]["%s%d"%c]={m:dict(ms=1e3*float(np.median([t["setup"]+t[m]["t"] for t in X])),ratio=[float(f([(t["setup"]+t[m]["t"])/(t["setup"]+t["proposed"]["t"]) for t in X])) for f in(np.median,min,max)],solve=[float(f([t[m]["t"]/t["proposed"]["t"] for t in X])) for f in(np.median,min,max)],steps=[t[m]["steps"] for t in X],err=max(t[m]["err"] for t in X)) for m in("proposed",*M)}
    print(json.dumps(o["time"],indent=0))
(RAW/"cbfm3d_summary.json").write_text(json.dumps(o,indent=1))
