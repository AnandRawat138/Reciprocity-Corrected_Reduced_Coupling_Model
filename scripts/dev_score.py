"""Design choice on validation / development data only: per-output versus query-level score."""
import sys; sys.path.insert(0,".")
from experiments.evaluate import *
net=load("gsnso_s0")
with torch.no_grad():
  for s in("val","dev_mat"):
    sp=Split(s,80,store="cpu"); 
    for t in("gsnso","jacobi"):
        A=[];B_=[];it=[];tm=0
        for i in range(sp.n):
            op,chi,kh,b,w=sp.batch([i],torch.tensor(requests(4))); S=bil(b,w)[0]; t0=time.perf_counter(); r=goal_galerkin(op,b,jacobi(op) if t=="jacobi" else op_apply(net,op,chi,kh),1e-4,max_iter=30 if t=="gsnso" else 80,history=True,safeguard=None if t=="jacobi" else jacobi(op)); tm+=time.perf_counter()-t0; a=[0];c=[0];e_=[]
            for j,h in enumerate(r.history):
                ref=h[2].abs().max(); e=(h[2]-S).abs()/ref; et=h[3].abs()/ref; e_.append(float(e.max()))
                if j:
                    k=et<=TAU_MAX
                    if k.any(): a.append(float((e/(et+KAPPA))[k].max()))
                    if et.max()<=TAU_MAX: c.append(float(e.max()/(et.max()+KAPPA)))
            A.append(max(a));B_.append(max(c)); it.append(next((k for k,x in enumerate(e_) if x<.01),99))
        print(s,t,"q90 per-output %.1f query-level %.1f | median steps %.0f stalled %d | ms/step %.1f"%(quantile(A,.1),quantile(B_,.1),np.median(it),sum(x==99 for x in it),1e3*tm/sp.n/np.mean(len(r.history))),flush=True)
