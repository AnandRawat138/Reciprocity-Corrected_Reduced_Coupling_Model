import sys; sys.path.insert(0,".")
import torch,time,numpy as np
from src.physics.vie import *; from src.correction.galerkin import *; from src.geometry.arrays import *
d="cuda"
for nx,eps,k0 in [(128,(4,12),32),(256,(4,12),32)]:
  rng=np.random.default_rng(99); G=[sample(rng,nx=nx,eps=eps,kh0=2*np.pi/k0) for _ in range(10)]
  for m,pj in ((2,'galerkin'),(4,'galerkin'),(2,'minres'),(4,'minres')):
    out=[]; rng=np.random.default_rng(m)
    for chi,kh,_ in G:
        op=VIE(torch.from_numpy(chi)[None].to(d),[kh]); od=VIE(op.chi,[kh],torch.complex128)
        th=torch.tensor(rng.uniform(0,2*np.pi,m)); w=solve_dense(od,od.plane(th)); S=bil(od.plane(th),w)[0]
        r=goal_galerkin(op,op.plane(th),jacobi(op),0,max_iter=150 if m<4 else 40,history=True,proj=pj)
        e=[float((h[2]-S).abs().max()/S.abs().max()) for h in r.history]; rn=[float(h[4].max()) for h in r.history]
        f=lambda v,t: next((k for k,x in enumerate(v) if x<t),999)
        out.append((f(e,1e-1),f(e,1e-2),f(e,1e-3),f(rn,1e-2),min(e[-5:])))
    o=np.array(out); print(pj,nx,eps,"m",m,"iters err<.1,.01,.001 | res<.01 | final(max):",*np.median(o[:,:4],0),"max it(.01)",o[:,1].max(),"%.0e"%o[:,4].max(),flush=True)
