"""Online time of conventional (residual) and goal-oriented stopping with the same operator at equal calibrated confidence. Idle GPU, tau = 1 %.
The conventional run may drop converged excitations, which favours it. Order of the two runs alternates."""
import json,sys; from pathlib import Path; R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R))
from experiments.evaluate import *
with torch.no_grad():
    net=load("gsnso_s0"); F=json.loads((RAW/"framework.json").read_text()); out={}
    for s,n in(("test",60),("ood_size",40)):
        sp=Split(s,n,store="cpu")
        for m in(2,4):
            for t in("jacobi","block","gsnso_s0"):
                q=F[f"{t}|test|{m}"]["q"]; qs=F[f"jacobi|test|{m}"]["q"]["goal"]; T=[]
                for i in range(-2,n):
                    op,chi,kh,b,w=sp.batch([max(i,0)],torch.tensor(requests(m)).to(sp.th.device)); th=sp.th[max(i,0)][requests(m)].cuda()
                    def go(goal):
                        o=VIE(chi,kh); M=CLS[t](o) if t in CLS else op_apply(net,o,chi,kh); sg=None if t in CLS else jacobi(o)
                        if goal: return goal_galerkin(o,o.plane(th),M,.01,q=q["goal"],kappa=KAPPA,max_iter=100,max_basis=1000,safeguard=sg,q_safe=qs).iters
                        return goal_galerkin(o,o.plane(th),M,.01/q["conv"]-KAPPA,mode="residual",max_iter=100,max_basis=1000,safeguard=sg).iters
                    r={}
                    for g in((0,1) if i%2 else (1,0)): r[g]=timed(lambda:go(g))
                    if i>=0: T.append([r[0][1]*1e3,r[1][1]*1e3,r[0][0],r[1][0]])
                out[f"{t}|{s}|{m}"]=T; a=np.array(T); print(t,s,m,"ms conv %.1f goal %.1f"%tuple(np.median(a[:,:2],0)),"saved %.0f%%"%(100*(1-a[:,1].sum()/a[:,0].sum())),"steps",a[:,2:].mean(0).round(1),flush=True)
    save("framework_time",out)
