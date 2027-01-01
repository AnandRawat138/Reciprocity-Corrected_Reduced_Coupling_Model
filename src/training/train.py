"""Train one model. python -m src.training.train --model gsnso --frac 1 --seed 0 --steps 6000 [--loss sup|res|both]
Checkpoints every 1000 steps and resumes automatically. Model selection uses the validation split only."""
import argparse,json,math,os,sys,time
late=lambda:time.strftime('%Y-%m-%d %H:%M')>=os.environ.get('GSNSO_DEADLINE','9999')   # optional clean stop at a checkpoint
from pathlib import Path
import h5py,numpy as np,torch
torch.set_float32_matmul_precision('high'); torch.backends.cudnn.benchmark=True
from src.physics.vie import VIE,bil
from src.models.gsnso import RNSO
from src.baselines.models import ZOO
from src.correction.galerkin import block_jacobi,sandwich
ROOT=Path(__file__).resolve().parents[2]
VARIANTS=dict(gsnso={},gsnso_nosym=dict(symmetric=False),gsnso_nogeo=dict(geometry=False))
def build(n,ch=16,layers=4,width=64,bound=0.,damp=0.): return RNSO(ch,layers,width,**VARIANTS[n],bound=bound,damp=damp) if n in VARIANTS else ZOO["fno" if n=="pino" else n]()
class Split:
    def __init__(s,name,n=None,dev="cuda",store="cuda"):
        with h5py.File(ROOT/f"data/processed/{name}.h5") as f:
            n=n or len(f["kh"]); s.chi,s.w=[torch.from_numpy(f[k][:n]).to(store) for k in("chi","w")]; s.kh=torch.from_numpy(f["kh"][:n]); s.th=torch.from_numpy(f["theta"][:n]).to(store)
            s.b=torch.from_numpy(f["b"][:n]).to(store) if "b" in f else None
        s.n=n; s.dev=dev
    def batch(s,i,ex=None):
        ii=torch.as_tensor(i,device=s.chi.device); chi=s.chi[ii].to(s.dev); kh=s.kh[torch.as_tensor(i)]; w=s.w[ii]; op=VIE(chi,kh)
        if ex is not None: w=w[:,ex]
        b=(s.b[ii] if ex is None else s.b[ii][:,ex]).to(s.dev) if s.b is not None else op.plane((s.th[ii] if ex is None else s.th[ii][:,ex]).to(s.dev))
        return op,chi,kh,b,w.to(s.dev)
def rel(a,b): return (a-b).abs().pow(2).sum((-1,-2)).sqrt()/b.abs().pow(2).sum((-1,-2)).sqrt()
@torch.no_grad()
def validate(net,sp,bs=10,m=8,block=0):
    e=[];r=[]
    for i in range(0,sp.n,bs):
        op,chi,kh,b,w=sp.batch(list(range(i,min(sp.n,i+bs))),slice(0,m)); p=net(chi,kh,b)*op.mask if not block else sandwich(op,(lambda c:lambda x:net.apply(x,c)*op.mask)(net.prepare(chi,kh)),block_jacobi(op,block))(b); e.append(rel(p,w)); r.append(rel(op.A(p),b))
    return float(torch.cat(e).mean()),float(torch.cat(r).mean())
@torch.no_grad()
def corrected(ap,op,b,n,safe):
    """n safeguarded residual-minimising steps with the current operator; returns the unit-norm residual and its scale and W."""
    f=lambda x:x.flatten(2).transpose(1,2); W=torch.zeros_like(b); r=b; P=None
    for _ in range(n):
        D=torch.cat([ap(r),safe(r)],1); D=D/D.abs().pow(2).sum((-1,-2),keepdim=True).sqrt().clamp_min(1e-20); P=D if P is None else torch.cat([P,D],1)
        a=f(op.A(P)); H=(a.mH@a).to(torch.complex128); H=H+1e-7*torch.eye(H.shape[-1],device=H.device); y=torch.linalg.solve(H,(a.mH@f(b)).to(torch.complex128)).to(b.dtype)
        W=torch.einsum("bdyx,bdm->bmyx",P,y); r=b-op.A(W)
    z=r.abs().pow(2).sum((-1,-2),keepdim=True).sqrt()/b.abs().pow(2).sum((-1,-2),keepdim=True).sqrt(); return r/z,W,z
def main():
    P=argparse.ArgumentParser(); A=P.add_argument
    A("--model",default="gsnso");A("--frac",type=float,default=1);A("--seed",type=int,default=0);A("--steps",type=int,default=5000);A("--bs",type=int,default=16);A("--ex",type=int,default=4)
    A("--lr",type=float,default=2e-3);A("--loss",default="");A("--tag",default="");A("--ch",type=int,default=16);A("--layers",type=int,default=4);A("--width",type=int,default=64);A("--long",type=float,default=0,help="share of batches from 256-cell arrays");A("--unroll",type=int,default=0,help="also train on residuals met after 1..n correction steps");A("--block",type=int,default=0,help="train N inside the block-Jacobi V-cycle of this slab width");A("--bound",type=float,default=0);A("--damp",type=float,default=0);A("--every",type=int,default=1000)
    a=P.parse_args(); loss="both" if a.model=="pino" else a.loss or ("both" if a.model in VARIANTS else "sup")
    tag=a.tag or f"{a.model}_{loss}_f{a.frac:g}_s{a.seed}"; ck=ROOT/f"checkpoints/{tag}.pt"; log=ROOT/f"results/logs/train_{tag}.json"
    if log.exists(): print(tag,"already complete"); return
    torch.manual_seed(a.seed); rng=np.random.default_rng(a.seed); tr=Split("train",int(3000*a.frac)); va=Split("val"); tl=[Split("train_long"),Split("train_xl",store="cpu")] if a.long else None
    net=build(a.model,a.ch,a.layers,a.width,a.bound,a.damp).cuda(); npar=sum(p.numel()*(2 if p.is_complex() else 1) for p in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),a.lr,weight_decay=1e-4,betas=(.9,.98)); f=lambda s:min(1,(s+1)/300)*(.5*(1+math.cos(math.pi*min(1,s/a.steps)))*.99+.01); sch=torch.optim.lr_scheduler.LambdaLR(opt,f)
    s0,h,el=0,[],0.
    if ck.exists():
        z=torch.load(ck,weights_only=False)
        if "opt" in z: net.load_state_dict(z["net"]);opt.load_state_dict(z["opt"]);sch.load_state_dict(z["sch"]);s0,h,el=z["step"],z["hist"],z["elapsed"]
    torch.cuda.reset_peak_memory_stats(); t0=time.time(); run=0.
    for s in range(s0,a.steps):
        L_=tl is not None and rng.random()<a.long; j=int(rng.random()<.4) if L_ else 0; src=tl[j] if L_ else tr
        op,chi,kh,b,w=src.batch(rng.integers(0,src.n,a.bs//(2 if j==0 else 4) if L_ else a.bs).tolist(),torch.from_numpy(rng.permutation(8)[:a.ex]).to(src.w.device))
        l=0
        if a.unroll or a.block:
            c=net.prepare(chi,kh); ap=lambda x:net.apply(x,c)*op.mask; safe=lambda x:op.chi[:,None]*x
            if a.block:
                with torch.no_grad(): safe=block_jacobi(op,a.block)
                ap=sandwich(op,ap,safe)
            p=ap(b)
        else: p=net(chi,kh,b)*op.mask
        if loss in("sup","both"): l=l+rel(p,w).mean()
        if loss in("res","both"): l=l+(1. if loss=="res" else .3)*rel(op.A(p),b).mean()
        if a.unroll:
            r,W,z=corrected(ap,op,b,int(rng.integers(1,a.unroll+1)),safe); e=(w-W)/z; q=ap(r)
            l=l+(0 if loss=='res' else rel(q,e).mean())+(0 if loss=='sup' else (1. if loss=='res' else .3)*rel(op.A(q),r).mean())
        opt.zero_grad(set_to_none=True); l.backward(); g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        if torch.isfinite(g): opt.step()
        sch.step(); run=.99*run+.01*l.item() if s>s0 else l.item()
        if (s+1)%a.every==0 or s+1==a.steps:
            v=validate(net,va,block=a.block); el+=time.time()-t0; t0=time.time(); h.append(dict(step=s+1,train=run,val_err=v[0],val_res=v[1],sec=el)); print(tag,s+1,f"train {run:.4f} val err {v[0]:.4f} res {v[1]:.4f} {el:.0f}s",flush=True)
            torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),sch=sch.state_dict(),step=s+1,hist=h,elapsed=el),ck)
            if late() and s+1<a.steps: print(tag,'stopped by deadline at',s+1,flush=True); sys.exit(3)
    torch.save(dict(net=net.state_dict(),args=vars(a)),ck)
    json.dump(dict(tag=tag,args=vars(a),loss=loss,params=npar,history=h,train_seconds=el,peak_gpu_mb=torch.cuda.max_memory_allocated()/2**20),open(log,"w"),indent=1)
if __name__=="__main__": main()
