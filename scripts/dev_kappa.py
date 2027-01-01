"""Validation-only choice of the noise constant kappa: q(0.1) and share of queries that can be accepted at 1 %."""
import sys; sys.path.insert(0,".")
from experiments.evaluate import *
with torch.no_grad():
    sp=Split("val",60,store="cpu")
    for t in(sys.argv[1:] or ("jacobi",)):
        net=None if t=="jacobi" else load(t)
        for m in(2,4,16):
            H=[]
            for i in range(sp.n):
                op,chi,kh,b,w=sp.batch([i],torch.tensor(requests(m))); S=bil(b,w)[0]
                r=goal_galerkin(op,b,jacobi(op) if net is None else op_apply(net,op,chi,kh),0,max_iter={2:60,4:40,16:12}[m] if net is None else {2:20,4:15,16:8}[m],history=True,safeguard=None if net is None else jacobi(op))
                H.append([(float((h[2]-S).abs().max()/h[2].abs().max()),float(h[3].abs().max()/h[2].abs().max())) for h in r.history])
            o=f"{t} m={m}: final err med {np.median([h[-1][0] for h in H]):.1e} eta {np.median([h[-1][1] for h in H]):.1e}"
            for k in(1e-4,3e-5,1e-5):
                q=quantile([max([e/(a+k) for j,(e,a) in enumerate(h) if j and a<=.1] or [0]) for h in H],.1)
                st=[next((j for j,(e,a) in enumerate(h) if j and q*(a+k)<=.01),999) for h in H]
                o+=f" | k={k:g} q={q:.1f} steps {np.median(st):.0f} acc {np.mean(np.array(st)<999):.2f}"
            print(o,flush=True)
