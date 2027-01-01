"""Sequential, resumable training queue. Stage 1: same 2-point LR search for every architecture (validation split,
800 steps). Stage 2: final runs with the chosen LR. All choices are written to results/raw/lr_search.json."""
import json,subprocess,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R)); STEPS=5000; BASE=["mlp","cnn","unet","fno","deeponet","gnn"]
def go(tag,*a):
    from src.training.train import late
    lg=R/f"results/logs/train_{tag}.json"
    if not lg.exists() and late(): print('QUEUE STOPPED by deadline before',tag,flush=True); sys.exit(0)
    if not lg.exists():
        r=subprocess.run([sys.executable,"-m","src.training.train","--tag",tag,*map(str,a)],cwd=R)
        if r.returncode: print("FAILED",tag,r.returncode,flush=True); return None
    return json.load(open(lg))
lr={}
for m in ["gsnso"]+BASE:
    c={}
    for l in (1e-3,3e-3):
        r=go(f"lr_{m}_{l:g}","--model",m,"--lr",l,"--steps",800,"--every",800); c[l]=r["history"][-1]["val_err"] if r else 9
    lr[m]=min(c,key=c.get); lr[m+"_scores"]=c
lr["pino"]=lr["fno"]; (R/"results/raw/lr_search.json").write_text(json.dumps(lr,indent=1)); print("LR",lr,flush=True)
# final recipe, chosen with scripts/dev_compare.py on val, dev_mat, dev_size and 512/1024-cell development arrays
F=["--ch",8,"--layers",4,"--width",64,"--long",.4,"--unroll",2,"--bound",3,"--damp",.3]; L15=["--steps",15000]
J=[("pino_s0","pino",[]),("gsnso_s0","gsnso",F+L15)]
J+=[(f"{m}15k_s0",m,L15) for m in ("cnn","fno")]                       # the two best baselines with the same longer budget
A=lambda **k:[x for i in range(0,len(F),2) if F[i][2:] not in k for x in F[i:i+2]]+[y for a,b in k.items() if b is not None for y in ("--"+a,b)]
J+=[("abl_full","gsnso",A()),("abl_nosym","gsnso_nosym",A()),("abl_nolong","gsnso",A(long=None)),("abl_nodamp","gsnso",A(damp=None)),("abl_nounroll","gsnso",A(unroll=None)),("abl_nogeo","gsnso_nogeo",A()),("abl_sup","gsnso",A(loss="sup")),("abl_res","gsnso",A(loss="res"))]
J+=[(f"gsnso_s{s}","gsnso",F+L15+["--seed",s]) for s in (1,2)]
J+=[(f"{t}_s{s}",m,["--seed",s]) for s in (1,2) for t,m in (("gsnso5k","gsnso"),("cnn","cnn"),("fno","fno"))]
J+=[(f"{t}_f{f:g}_s0",m,["--frac",f]) for f in (.1,.33) for t,m in (("gsnso5k","gsnso"),("cnn","cnn"))]
U=sys.argv[sys.argv.index("--until")+1] if "--until" in sys.argv else None   # stop after this run
if U: J=J[:[t for t,_,_ in J].index(U)+1]
for t,m,x in J: go(t,"--model",m,"--lr",lr[m.split("_no")[0]],*([] if "--steps" in x else ["--steps",STEPS]),*x)
print("QUEUE PAUSED after "+U if U else "QUEUE COMPLETE",flush=True)
