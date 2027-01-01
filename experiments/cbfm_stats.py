"""Acceptance statistics of all methods on the 208 held-out free-space queries. An output is ACCEPTED only if the rule of the method is met within the step limit; otherwise NOT ACCEPTED (never counted as a wrong acceptance).
Paired tests (same query, two methods): exact McNemar test on wrong acceptances, Wilcoxon signed-rank test on steps; Holm correction over the three CBFM variants. Writes results/raw/cbfm3d_stats.json"""
import sys,json; from pathlib import Path; R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R))
import numpy as np; from scipy.stats import binomtest,wilcoxon; from experiments.analyse3d import load,calib,qt,score,KAPPA,TAUM,RAW
rd=lambda s:json.loads((RAW/f"cbfm3d_{s}.json").read_text()); H=("test","shapes","tight","eps12","freq","size16"); F=("fine","finetight"); M=("proposed","deflated","gmres","jacobi","cocg"); NAMES=dict(proposed="Proposed",deflated="CBFM+COCG",gmres="CBFM+GMRES",jacobi="CBFM+Jacobi",cocg="COCG")
def traces(s,m): return [d["r"]["32"] if m=="proposed" else d["cocg"] for d in load(s)] if m in("proposed","cocg") else [d[m] for d in rd(s)]
def factor(s,m):
    c={"proposed":(1,2),"cocg":(0,3)}.get(m,(0,3)); h=[x[1:] if m=="cocg" else x for x in traces("finecal" if s in F else "cal",m)]; v=qt([score(x,*c) for x in h]); return max(1.,v) if m=="proposed" else v
def outcome(h,q,e,c,first):
    j=next((j for j,x in enumerate(h) if j>=first and x[c]<=TAUM and q*(x[c]+KAPPA)<=.01),None); ok=j is not None; j=len(h)-1 if j is None else j; er=h[j][e]; return dict(acc=ok,step=j,err=er if np.isfinite(er) else float("inf"),wrong=bool(ok and not er<=.01),zero=bool(ok and j==0))
def holm(p):
    o=np.argsort(p); out=[0]*len(p); m=0
    for i,k in enumerate(o): m=max(m,min(1,(len(p)-i)*p[k])); out[k]=m
    return out
if __name__=="__main__":
    O={s:{m:[outcome(h,factor(s,m),1 if m=="proposed" else 0,2 if m=="proposed" else 3,1 if m=="cocg" else 0) for h in traces(s,m)] for m in M} for s in H+F}; res=dict(sets={},groups={},tests={})
    def summ(x):
        a=[y["err"] for y in x if y["acc"]]; return dict(n=len(x),acc=len(a),wrong=sum(y["wrong"] for y in x),noacc=len(x)-len(a),zero=sum(y["zero"] for y in x),steps=float(np.mean([y["step"] for y in x])),med=float(np.median(a)),p90=float(np.quantile(a,.9)),max=max(a))
    G=dict(all=H+F,regular=("test","shapes","eps12","freq","size16","fine"),gaps=("tight","finetight"),h=H,h2=F)
    for s in O: res["sets"][s]={m:summ(O[s][m]) for m in M}; print(s,{m:{k:(round(v,4) if isinstance(v,float) else v) for k,v in res["sets"][s][m].items()} for m in M})
    for g,S in G.items():
        X={m:sum((O[s][m] for s in S),[]) for m in M}; res["groups"][g]={m:summ(X[m]) for m in M}; res["groups"][g]["n"]=len(X["cocg"]); t={}
        for m in M[1:]:
            a=[x["wrong"] for x in X["proposed"]]; b=[x["wrong"] for x in X[m]]; n01=sum(y and not x for x,y in zip(a,b)); n10=sum(x and not y for x,y in zip(a,b)); d=np.array([y["step"]-x["step"] for x,y in zip(X["proposed"],X[m])]); t[m]=dict(only_other=n01,only_prop=n10,p=float(binomtest(n10,n01+n10).pvalue) if n01+n10 else 1.,more=int((d>0).sum()),same=int((d==0).sum()),less=int((d<0).sum()),pw=float(wilcoxon(d).pvalue) if (d!=0).any() else 1.)
        for k,o in(("p","ph"),("pw","pwh")):
            for m,v in zip(M[1:4],holm([t[m][k] for m in M[1:4]])): t[m][o]=v
        res["tests"][g]=t; print("\n",g,len(X["cocg"]))
        for m in M: print("  ",m,{k:(round(v,5) if isinstance(v,float) else v) for k,v in res["groups"][g][m].items()},t.get(m))
    res["q"]={f:{m:factor(s,m) for m in M} for f,s in(("h","test"),("h2","fine"))}; res["wrong_list"]={m:[(s,i,round(x["err"],4)) for s in O for i,x in enumerate(O[s][m]) if x["wrong"]] for m in("proposed","deflated","cocg")}; print(res["q"],res["wrong_list"])
    (RAW/"cbfm3d_stats.json").write_text(json.dumps(res,indent=1))
