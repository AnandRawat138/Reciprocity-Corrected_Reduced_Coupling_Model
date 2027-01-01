"""Development only: which dev_mat / 1024-cell cases stall, and how does the residual behave?"""
import sys; sys.path.insert(0,".")
from experiments.evaluate import *
TH=torch.tensor([0.,1.]).double()*np.pi
sp=Split("dev_mat",24,store="cpu"); C=[("mat",sp.chi[[i]].cuda(),sp.kh[[i]]) for i in range(24)]; rng=np.random.default_rng(777); [sample(rng,nx=512) for _ in range(8)]
for _ in range(8): c,k,_m=sample(rng,nx=1024); C.append(("1k",torch.from_numpy(c)[None].cuda(),torch.tensor([k])))
with torch.no_grad():
    if "mat" in sys.argv: C=C[:24]; sys.argv.remove("mat")
    for t in sys.argv[1:]:
        net=load(t) if t!="jacobi" else None
        W_=[]
        for j,(s,c,k) in enumerate(C):
            S=lu(c,k,TH)[0]; op=VIE(c,k); r=goal_galerkin(op,op.plane(TH),op_apply(net,op,c,k) if net else jacobi(op),0,max_iter=50 if net else 80,max_basis=1200,history=True,safeguard=jacobi(op) if net else None)
            e=[float((h[2]-S).abs().max()/S.abs().max()) for h in r.history]; n=next((i for i,x in enumerate(e) if x<.01),99)
            W_.append(r.switched)
            if n>(9 if s=="mat" else 12): print(t,s,j,"sw",r.switched,"n",n,"its",r.iters,"err",["%.0e"%e[i] for i in range(0,len(e),3)][:11],"res",["%.0e"%float(h[4].max()) for h in r.history][::3][:11],flush=True)
        print("switched at",W_)
