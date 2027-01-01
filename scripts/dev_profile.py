"""Development timing on an idle GPU: val, dev_size and random large arrays (seed 777, not a test seed)."""
import sys; sys.path.insert(0,".")
from experiments.evaluate import *
tag=sys.argv[1] if len(sys.argv)>1 else "gsnso_s0"
net=load(tag); TH=torch.tensor([0.,.5,1.,1.5]).double()*np.pi
def cases():
    for s in("val","dev_size"):
        sp=Split(s,14,store="cpu")
        for i in range(sp.n): yield s,sp.chi[[i]].cuda(),sp.kh[[i]]
    rng=np.random.default_rng(777)
    for nx in(512,1024,2048):
        for i in range(6):
            c,k,_=sample(rng,nx=nx); yield f"nx{nx}",torch.from_numpy(c)[None].cuda(),torch.tensor([k])
with torch.no_grad():
    O={}
    for s,chi,kh in cases():
        N=int((chi.abs()>0).sum()); rec=dict(N=N)
        M={"jacobi":lambda:goal_galerkin(o:=VIE(chi,kh),o.plane(TH),jacobi(o),.01,q=5.,max_iter=400,max_basis=1600),
           "gsnso":lambda:goal_galerkin(o:=VIE(chi,kh),o.plane(TH),op_apply(net,o,chi,kh),.01,q=5.,max_iter=60,max_basis=1600,safeguard=jacobi(o))}
        if N<15000: M["lu"]=lambda:lu(chi,kh,TH)
        for k,f in M.items():
            torch.cuda.empty_cache()
            try: f(); x,t=timed(f)
            except torch.cuda.OutOfMemoryError: continue
            rec[k]=t*1e3
            if k!="lu": rec[k+"_it"]=x.iters
        op=VIE(chi,kh); b=op.plane(TH); 
        _,rec["enc"]=timed(lambda:net.prepare_fast(chi,kh)); c=net.prepare_fast(chi,kh); _,rec["app"]=timed(lambda:net.apply_fast(b,c)); _,rec["A"]=timed(lambda:op.A(b)); op._ghat=None; _,rec["ghat"]=timed(lambda:op.ghat)
        for k in("enc","app","A","ghat"): rec[k]*=1e3
        O.setdefault(s,[]).append(rec)
    for s,r in O.items(): print(s,{k:round(float(np.median([x[k] for x in r[1:] if k in x])),1) for k in r[-1]},flush=True)
