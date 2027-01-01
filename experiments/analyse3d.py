"""Tables of the 3-D study from results/raw/study3d_*.json. Calibration: split conformal, score = largest err(S+eta)/(|eta|+kappa) over all steps with |eta| <= tau_max."""
import json,sys; from pathlib import Path; R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R))
import numpy as np; RAW=R/"results/raw"; KAPPA=1e-4; TAUM=.1; ALPHA=.1; ORDER=("test","shapes","tight","eps12","freq","size16"); load=lambda s:json.loads((RAW/f"study3d_{s}.json").read_text())
def qt(v): v=sorted(v); return float(v[min(len(v)-1,int(np.ceil((1-ALPHA)*(len(v)+1)))-1)])
def score(h,e,c): return max([x[e]/(x[c]+KAPPA) for x in h if x[c]<=TAUM] or [0.])
def calib():
    C=load("cal"); q={f"q{r}":max(1.,qt([score(c["r"][str(r)],1,2) for c in C])) for r in(8,16,32,64)}; q["qc"]=qt([score(c["cocg"][1:],0,3) for c in C]); q["qce"]=max(1.,qt([score(c["cocg"][1:],1,2) for c in C])); return q
def stop(h,q,c,tau,first=0): return next((j for j,x in enumerate(h) if j>=first and q*(x[c]+KAPPA)<=tau),len(h)-1)
def extra(Q):
    """fine mesh: own calibration; substrate: free-space calibration is applied unchanged (subfine: fine-mesh calibration)"""
    C=load("finecal"); F=dict(q=max(1.,qt([score(c["r"]["32"],1,2) for c in C])),qc=qt([score(c["cocg"][1:],0,3) for c in C])); o=dict(F=F,rows={}); print("\nfine calibration",F)
    for s,q,qc in(("fine",F["q"],F["qc"]),("finetight",F["q"],F["qc"]),("sub",Q["q32"],Q["qc"]),("sub16",Q["q32"],Q["qc"]),("subfine",F["q"],F["qc"])):
        try: D=load(s)
        except FileNotFoundError: print(s,"missing"); continue
        H=[d["r"]["32"] for d in D]; G=[d["cocg"] for d in D]; e0,e1,et=(np.array([h[0][i] for h in H]) for i in(0,1,2)); k=[stop(h,q,2,.01) for h in H]; g=[stop(h,qc,3,.01,1) for h in G]; tp=[d.get("setup",0)+d["shot"]*(1+2*j) for d,j in zip(D,k)]; tc=[d["cocg_step"]*(j+1) for d,j in zip(D,g)]
        r=dict(n=len(D),N=float(np.median([d["N"] for d in D])),ref=max(d["ref_res"] for d in D),plain=[float(np.median(e0)),float(np.quantile(e0,.9)),float(e0.max())],corr=[float(np.median(e1)),float(np.quantile(e1,.9)),float(e1.max())],ratio=[float(x) for x in np.quantile(et/e0,[.05,.5,.95])],within=float(np.mean(abs(et/e0-1)<.2)),zero=float(np.mean(np.array(k)==0)),steps=float(np.mean(k)),viol=float(np.mean([h[j][1]>.01 for h,j in zip(H,k)])),cocg=float(np.mean(g)),cocg_viol=float(np.mean([h[j][0]>.01 for h,j in zip(G,g)])),cocg_fail=int(sum(h[-1][3]>.01 for h in G)),lib=float(np.median([d["lib_s"] for d in D]))); o["rows"][s]=r; print(s,{a:(np.round(b,5).tolist() if isinstance(b,list) else round(b,5)) for a,b in r.items()})
    (RAW/"analysis3d_ext.json").write_text(json.dumps(o,indent=1))
if __name__=="__main__":
    Q=calib(); print("calibration",{k:round(v,3) for k,v in Q.items()}); out=dict(Q=Q,rows={})
    for s in ORDER:
        try: D=load(s)
        except FileNotFoundError: print(s,"missing"); continue
        o=dict(n=len(D),N=float(np.median([d["N"] for d in D])),iso=float(np.median([d["isolated"] for d in D])),ref=max(d["ref_res"] for d in D)); print(f"\n{s} n {len(D)} N {o['N']:.0f} isolated error {o['iso']:.2f} worst ref residual {o['ref']:.0e}")
        for r in(8,16,32,64):
            H=[d["r"][str(r)] for d in D if str(r) in d["r"]]
            if not H: continue
            e0,e1,et=(np.array([h[0][i] for h in H]) for i in(0,1,2)); k=[stop(h,Q[f"q{r}"],2,.01) for h in H]; v=[h[j][1]>.01 for h,j in zip(H,k)]
            o[r]=dict(plain=[float(np.median(e0)),float(np.quantile(e0,.9)),float(e0.max())],corr=[float(np.median(e1)),float(np.quantile(e1,.9)),float(e1.max())],ratio=[float(x) for x in np.quantile(et/e0,[.05,.5,.95])],steps=float(np.mean(k)),zero=float(np.mean(np.array(k)==0)),viol=float(np.mean(v)),q_cover=float(np.mean([score(h,1,2)<=Q[f"q{r}"] for h in H])),corr_med_gain=float(np.median(e0/np.maximum(e1,1e-6)))); x=o[r]
            print(f"  r {r:2d} plain med/90/max {x['plain'][0]:.4f} {x['plain'][1]:.4f} {x['plain'][2]:.4f} | corrected {x['corr'][0]:.5f} {x['corr'][1]:.5f} {x['corr'][2]:.4f} | eta/true 5-50-95% {np.round(x['ratio'],2)} | tau 1%: steps {x['steps']:.2f} none {100*x['zero']:.0f}% wrong {100*x['viol']:.0f}% cover {x['q_cover']:.2f}")
        G=[d["cocg"] for d in D]
        for nm,q,e,c in(("cocg_res",Q["qc"],0,3),("cocg_eta",Q["qce"],1,2)): k=[stop(h,q,c,.01,1) for h in G]; o[nm]=dict(steps=float(np.mean(k)),viol=float(np.mean([h[j][e]>.01 for h,j in zip(G,k)])),max=int(max(k)),true=float(np.mean([next((j for j,x in enumerate(h) if x[e]<.01),len(h)) for h in G]))); print(f"  {nm}: steps {o[nm]['steps']:.1f} wrong {100*o[nm]['viol']:.0f}% truly reached {o[nm]['true']:.1f}")
        out["rows"][s]=o
    (RAW/"analysis3d.json").write_text(json.dumps(out,indent=1))
    extra(Q)
