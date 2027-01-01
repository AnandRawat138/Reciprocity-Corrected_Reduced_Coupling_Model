"""Strength of a block-Jacobi classical baseline on development arrays (slab width chosen here)."""
import sys; sys.path.insert(0,".")
from experiments.evaluate import *; from src.correction.galerkin import block_jacobi,sandwich
TH=torch.tensor([0.,1.]).double()*np.pi; rng=np.random.default_rng(777); net=load("gsnso_s0")
def dev(s,n): sp=Split(s,n,store="cpu"); return [(sp.chi[[i]].cuda(),sp.kh[[i]]) for i in range(n)]
G=dict(val=dev("val",12),dev_mat=dev("dev_mat",8),dev_size=dev("dev_size",8),nx1024=[(torch.from_numpy((z:=sample(rng,nx=1024))[0])[None].cuda(),torch.tensor([z[1]])) for _ in range(5)])
with torch.no_grad():
    for g,C in G.items():
        o=g+": "
        for t in("block32","block64","sand16","sand32","sand64","gsnso"):
            it=[];ms=[]
            for c,k in C[:1]+C:
                S=lu(c,k,TH)[0]
                def run(tol=0,mi=60):
                    p=VIE(c,k); B_=block_jacobi(p,int(t[4:])) if t[0]=="s" else None; M=sandwich(p,op_apply(net,p,c,k),B_) if B_ else jacobi(p) if t=="jacobi" else op_apply(net,p,c,k) if t[0]=="g" else block_jacobi(p,int(t[5:]))
                    return goal_galerkin(p,p.plane(TH),M,tol,max_iter=mi,max_basis=1200,history=True,safeguard=B_ if B_ else None if t[0]!="g" else block_jacobi(p,int(t[11:])) if "+" in t else jacobi(p))
                n=next((j for j,h in enumerate(run().history) if (h[2]-S).abs().max()<.01*S.abs().max()),60); it.append(n); ms.append(timed(lambda:run(0,n))[1]*1e3)
            o+=f"\n   {t:14s} mean {np.mean(it[1:]):.1f} {np.median(it[1:]):.0f}it {np.median(ms[1:]):.0f}ms |"
        print(o,flush=True)
