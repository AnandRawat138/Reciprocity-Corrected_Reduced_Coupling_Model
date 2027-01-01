import sys; sys.path.insert(0,".")
from experiments.evaluate import *
net=load("gsnso_s0")
with torch.no_grad():
  for s in("val","dev_mat","dev_size"):
    sp=Split(s,40,store="cpu")
    for m in(2,4):
      for t in("jacobi","gsnso","gsnso+safe"):
        it=[];mv=[]
        for i in range(sp.n):
            op,chi,kh,b,w=sp.batch([i],torch.tensor(requests(m))); S=bil(b,w)[0]; r=goal_galerkin(op,b,jacobi(op) if t=="jacobi" else op_apply(net,op,chi,kh),1e-4,max_iter=30 if t!="jacobi" else 80,history=True,safeguard=jacobi(op) if "safe" in t else None)
            e=[float((h[2]-S).abs().max()/h[2].abs().max()) for h in r.history]; it.append(next((k for k,x in enumerate(e) if x<.01),99))
        print(s,m,t,"med %.1f mean %.1f p90 %.0f stalled %d"%(np.median(it),np.mean(it),np.quantile(it,.9),sum(x==99 for x in it)),flush=True)
