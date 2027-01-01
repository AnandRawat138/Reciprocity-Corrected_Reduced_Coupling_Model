import sys; sys.path.insert(0,".")
import torch,time,numpy as np
from src.training.train import *; from src.correction.galerkin import *
sp=Split("val"); D="cuda"
def load(t):
    z=torch.load(f"checkpoints/{t}.pt",weights_only=False); a=z.get("args",{}); n=build(a.get("model","gsnso"),a.get("ch",16),a.get("layers",3),a.get("width",64)).cuda().eval(); n.load_state_dict(z["net"]); return n
@torch.no_grad()
def run(net,m,N=30):
    out=[]
    for i in range(N):
        op,chi,kh,b,w=sp.batch([i*5],slice(0,16,16//m)); S=bil(b,w)[0]; op.ghat
        torch.cuda.synchronize(); t=time.perf_counter()
        if net: c=net.prepare(chi,kh); M=lambda r:net.apply(r,c)*op.mask
        else: M=jacobi(op)
        r=goal_galerkin(op,b,M,0,max_iter=60,history=True); torch.cuda.synchronize(); t=time.perf_counter()-t
        e=[float((h[2]-S).abs().max()/S.abs().max()) for h in r.history]; f=lambda x:next((k for k,v in enumerate(e) if v<x),99); out.append([e[0],f(.1),f(1e-2),f(1e-3),t/max(1,len(e))*1e3])
    o=np.array(out); return "e0 %.2f it.1 %.1f it.01 %.1f it.001 %.1f ms/it %.1f | mean it.01 %.1f"%(*np.median(o,0),o[:,2].mean())
if __name__=="__main__":
    for t in ["jacobi"]+sys.argv[1:]:
        for m in (2,4): print(t,m,run(None if t=="jacobi" else load(t),m),flush=True)
