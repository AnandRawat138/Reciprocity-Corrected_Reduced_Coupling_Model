"""Choice of the self-check limit rho_max on dev_mat and val: steps to 1 % true error, 2 directions."""
import sys; sys.path.insert(0,".")
from experiments.evaluate import *
net=load("gsnso_s0")
with torch.no_grad():
    for s in("dev_mat","val"):
        sp=Split(s,40,store="cpu"); C=[sp.batch([i],torch.tensor([0,8])) for i in range(sp.n)]
        for rm in(3.,10.,100.,1e30):
            it=[];sw=0
            for op,chi,kh,b,w in C:
                S=bil(b,w)[0]; r=goal_galerkin(op,b,op_apply(net,op,chi,kh),0,max_iter=45,history=True,safeguard=jacobi(op),rho_max=rm); sw+=r.switched>=0
                it.append(next((j for j,h in enumerate(r.history) if (h[2]-S).abs().max()<.01*S.abs().max()),99))
            print(s,"rho_max",rm,"median",np.median(it),"mean %.1f"%np.mean(np.minimum(it,45)),"p90",np.quantile(it,.9),"stalled",sum(x==99 for x in it),"switched",sw,flush=True)
