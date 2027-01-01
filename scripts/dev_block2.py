"""Development comparison: classical block-Jacobi (several widths) against the learned operator alone and inside the V-cycle.
Steps and time (setup included) until the TRUE output error is below 1%. Development arrays only; run on an idle GPU."""
import sys; sys.path.insert(0,".")
from experiments.evaluate import *; from src.correction.galerkin import block_jacobi,sandwich
rng=np.random.default_rng(778); N={t:load(t) for t in("gsnso_s0","dev_K","dev_L")}
def dev(s,n): sp=Split(s,n,store="cpu"); return [(sp.chi[[i]].cuda(),sp.kh[[i]]) for i in range(n)]
def new(nx,n):
    o=[]
    while len(o)<n:
        c,k,_=sample(rng,nx=nx)
        if (np.abs(c)>0).sum()<13500: o.append((torch.from_numpy(c)[None].cuda(),torch.tensor([k])))
    return o
G=dict(val=dev("val",16),dev_mat=dev("dev_mat",12),dev_size=dev("dev_size",10),nx1024=new(1024,8),nx2048=new(2048,6))
def make(t,p,c,k):
    """operator, safeguard"""
    if t=="jacobi": return jacobi(p),None
    if t[:5]=="block": return block_jacobi(p,int(t[5:])),None
    if t[:4]=="sand": B=block_jacobi(p,64); return sandwich(p,op_apply(N[t[5:]],p,c,k),B),B
    return op_apply(N[t],p,c,k),jacobi(p)
T=("jacobi","block32","block64","block128","gsnso_s0","sand_gsnso_s0","sand_dev_K","sand_dev_L"); out={}
with torch.no_grad():
    for m in(2,16):
        TH=torch.tensor(requests(m)).double() if m>2 else torch.tensor([0.,1.]).double()*np.pi
        for g,C in G.items():
            print(f"{g} m={m}",flush=True); SS=[lu(c,k,TH)[0] for c,k in C]
            for t in T:
                it=[];ms=[]
                for (c,k),S in zip(C[:1]+C,SS[:1]+SS):
                    def run(tol=0,mi=80 if m==2 else 25):
                        p=VIE(c,k); M,B=make(t,p,c,k); return goal_galerkin(p,p.plane(TH),M,tol,max_iter=mi,max_basis=1200,history=True,safeguard=B)
                    h=run().history; n=next((j for j,x in enumerate(h) if (x[2]-S).abs().max()<.01*S.abs().max()),len(h)-1); it.append(n); ms.append(timed(lambda:run(0,n))[1]*1e3)
                out[f"{g}|{m}|{t}"]=dict(it=it[1:],ms=ms[1:]); print(f"   {t:14s} steps {np.median(it[1:]):.0f} (max {max(it[1:])})  {np.median(ms[1:]):.0f} ms",flush=True)
json.dump(out,open("results/logs/dev_block2.json","w"))
