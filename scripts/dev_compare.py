"""Development comparison of operators: median steps / stalls to 1 % true error and ms on val, dev_mat, dev_size and 512/1024-cell arrays (seed 777)."""
import sys; sys.path.insert(0,".")
from experiments.evaluate import *
TH=torch.tensor([0.,.5,1.,1.5]).double()*np.pi
def sets():
    for s,n in(("val",30),("dev_mat",24),("dev_size",20)):
        sp=Split(s,n,store="cpu"); yield s,[(sp.chi[[i]].cuda(),sp.kh[[i]],None) for i in range(n)]
    rng=np.random.default_rng(777)
    for nx in(512,1024): yield f"nx{nx}",[(torch.from_numpy((z:=sample(rng,nx=nx))[0])[None].cuda(),torch.tensor([z[1]]),None) for _ in range(8)]
with torch.no_grad():
    A={s:[(c,k,lu(c,k,TH)[0]) for c,k,_ in v] for s,v in sets()}
    for t in ["jacobi"]+sys.argv[1:]:
        net=None if t=="jacobi" else load(t); o=""
        for s,v in A.items():
            for m in(2,4):
                ix=[0,2] if m==2 else [0,1,2,3]; it=[];ms=[]
                for c,k,S in v:
                    S=S[ix][:,ix]; op=VIE(c,k); b=op.plane(TH[ix]); M=jacobi(op) if net is None else op_apply(net,op,c,k)
                    r=goal_galerkin(op,b,M,0,max_iter=80 if net is None else 30,max_basis=1200,history=True,safeguard=None if net is None else jacobi(op))
                    it.append(next((j for j,h in enumerate(r.history) if (h[2]-S).abs().max()<.01*S.abs().max()),99))
                    n=min(it[-1],80); _,x=timed(lambda:goal_galerkin(o_:=VIE(c,k),o_.plane(TH[ix]),jacobi(o_) if net is None else op_apply(net,o_,c,k),0,max_iter=n,floor=0,max_basis=1200,safeguard=None if net is None else jacobi(o_))); ms.append(x*1e3)
                o+=f" {s}/m{m}: {np.median(it):.0f}it p90 {np.quantile(it,.9):.0f} {np.median(ms):.0f}ms |"
        print(t,o,flush=True)
