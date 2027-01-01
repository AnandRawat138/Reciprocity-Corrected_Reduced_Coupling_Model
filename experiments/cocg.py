"""Baseline that the first manuscript lacked: preconditioned block COCG (A = A^T, M = M^T) with conventional residual stopping.
Its iterates satisfy V^T R = 0, hence B^T W = S_W: the conventional output is already second order. Same arrays, same calibration rule as framework.py (m = 2).
python experiments/cocg.py"""
import json,sys,time; from pathlib import Path; R_=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R_))
from experiments.evaluate import *
@torch.no_grad()
def cocg(op,b,M,steps,floor=1e-4):
    sh=b.shape; cell=op.mask[0,0].flatten().nonzero()[:,0]; n=op.mask[0,0].numel()
    def full(x): o=x.new_zeros(x.shape[1],n); o[:,cell]=x.T; return o.reshape(1,-1,*sh[2:])
    pick=lambda f:f[0].reshape(f.shape[1],-1)[:,cell].T
    B=pick(b); bn=B.norm(dim=0); W=torch.zeros_like(B); R=B.clone(); P=None; h=[]
    for it in range(steps+1):
        Z=pick(M(full(R))); pk=torch.cat([(B.T@W).flatten(),(R.T@Z).flatten(),(R.norm(dim=0)/bn).to(R.dtype)]).cpu(); k=B.shape[1]; res=float(pk[2*k*k:].real.max()); h.append((pk[:k*k].reshape(k,k),pk[k*k:2*k*k].reshape(k,k),res))
        if not res>floor: break
        if P is not None: Z=Z-P@torch.linalg.solve(D,AP.T@Z)
        P=torch.linalg.qr(Z)[0]; AP=pick(op.A(full(P))); D=P.T@AP; a=torch.linalg.solve(D,P.T@R); W=W+P@a; R=R-AP@a
    return h
if __name__=="__main__":
    out={}; sync=torch.cuda.synchronize; rows=[]
    for t in("jacobi","block","gsnso_s0"):
        net=None if t in CLS else load(t); G=json.loads((RAW/f"framework_{t}.json").read_text()); rec={}; tc=[];tg=[]
        for s in("cal","test","ood_size"):
            sp=Split(s,store="cpu"); rec[s]=[]
            for i in range(sp.n):
                op,chi,kh,b,w=sp.batch([i],torch.tensor(requests(2)).to(sp.th.device)); S=bil(b,w)[0].cpu(); M=op_apply(net,op,chi,kh) if net else CLS[t](op); op.ghat; sync(); a=time.perf_counter()
                try: h=cocg(op,b,M,100 if t=="jacobi" else 40)
                except torch.linalg.LinAlgError: h=[(S*0,S*0,1.)]
                sync(); e=time.perf_counter(); f=lambda X:float(torch.nan_to_num((X-S).abs(),1e9).max()/max(float(torch.nan_to_num(X.abs(),1e9).max()),1e-12)); rec[s].append([(f(x[0]),f(x[0]+x[1]),float(x[1].abs().max()/max(float((x[0]+x[1]).abs().max()),1e-12)),x[2]) for x in h])
                if s=="test" and i<40:
                    tc.append((e-a)/len(h)); sync(); a=time.perf_counter(); r=goal_galerkin(op,b,M,1e-6,max_iter=len(h),max_basis=1000,history=True,safeguard=None if t in CLS else jacobi(op)); sync(); tg.append((time.perf_counter()-a)/len(r.history))
        K=KAPPA; rules={"GCR conv":(G,0,4),"GCR goal":(G,2,3),"COCG conv":(rec,0,3),"COCG goal":(rec,1,2)}
        for name,(D,e,c) in rules.items():
            X=lambda s:D[s] if D is rec else D[f"{s}|2"]; sc=lambda h:max([x[e]/(x[c]+K) for x in h[1:] if x[c]<=TAU_MAX] or [0.]); q=max(1.,quantile([sc(h) for h in X("cal")],.1)); o=f"{t:9s}{name:10s} q {q:6.2f}"
            for s in("test","ood_size"):
                H=X(s); st=[next((j for j,x in enumerate(h) if j and q*(x[c]+K)<=.01),None) for h in H]; ok=[(h,j) for h,j in zip(H,st) if j is not None]; r=dict(op=t,rule=name,split=s,q=q,steps=float(np.mean([len(h) if j is None else j for h,j in zip(H,st)])),acc=len(ok)/len(H),viol=float(np.mean([h[j][e]>.01 for h,j in ok])),true=float(np.mean([next((j for j,x in enumerate(h) if j and x[e]<.01),len(h)) for h in H]))); rows.append(r); o+=f" | {s}: steps {r['steps']:.1f} acc {r['acc']:.2f} wrong {100*r['viol']:.0f}% (truly reached {r['true']:.1f})"
            print(o,flush=True)
        ms=[1e3*float(np.median(x)) for x in(tg,tc)]; print(f"   ms per step GCR {ms[0]:.1f} COCG {ms[1]:.1f}",flush=True); out[t]=dict(trace=rec,ms_gcr=ms[0],ms_cocg=ms[1])
    save("cocg",dict(rows=rows,runs=out))
