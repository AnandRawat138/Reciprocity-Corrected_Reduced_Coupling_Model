"""Validation-only choice of indicator: steps to calibrated acceptance (q from odd, steps on even val geometries)."""
import sys; sys.path.insert(0,".")
from experiments.evaluate import *
net=load("gsnso_s0")
def ind(h):
    ref=float(h[2].abs().max()); eta=float(h[3].abs().max())/ref; cs=float((h[5][:,None]*h[6][None]).max())/ref; return dict(eta=eta,cs=cs,gm=(eta*cs)**.5)
import src.correction.galerkin as G
src=open(G.__file__).read().replace("R.norm(dim=0) / bn))","R.norm(dim=0) / bn, R.norm(dim=0), Z.norm(dim=0)))",1); ns={}; exec(compile(src,"g","exec"),G.__dict__)
with torch.no_grad():
  sp=Split("val",store="cpu")
  for t in("gsnso","jacobi"):
    H=[]
    for i in range(150):
        op,chi,kh,b,w=sp.batch([i],torch.tensor(requests(4))); S=bil(b,w)[0]; r=G.goal_galerkin(op,b,jacobi(op) if t=="jacobi" else op_apply(net,op,chi,kh),1e-4,max_iter=30 if t=="gsnso" else 60,history=True,safeguard=None if t=="jacobi" else jacobi(op)); H.append([(float((h[2]-S).abs().max()/h[2].abs().max()),ind(h)) for h in r.history][1:])
    for k in("eta","cs","gm"):
      for tm in(.1,1e9):
        q=max(1. if tm<1 else 0.,sorted(max([e/(d[k]+KAPPA) for e,d in h if d[k]<=tm] or [0]) for h in H[1::2])[int(np.ceil(76*.9))-1]); out=[]
        for tau in(.05,.01): st=[next((j+1 for j,(e,d) in enumerate(h) if q*(d[k]+KAPPA)<=tau),len(h)) for h in H[::2]]; vi=[h[j-1][0]>tau for h,j in zip(H[::2],st)]; out.append("tau %.2f steps %.1f viol %.2f"%(tau,np.mean(st),np.mean(vi)))
        print(t,k,"tmax",tm,"q %.2f"%q,out,flush=True)
