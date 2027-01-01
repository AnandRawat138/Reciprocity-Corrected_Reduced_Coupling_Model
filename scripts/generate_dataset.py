"""Generate a split with the verified complex128 dense VIE solver. Resumable per split.
Usage: python scripts/generate_dataset.py train val ..."""
import hashlib,json,sys,time
from pathlib import Path
import h5py,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.geometry.arrays import *; from src.physics.vie import *
S=dict(train=dict(n=3000,seed=1,M=8),val=dict(n=150,seed=2),cal=dict(n=300,seed=3),test=dict(n=300,seed=4),
 ood_geom=dict(n=100,seed=5,shapes=OOD_SHAPES),ood_freq=dict(n=100,seed=6,fr=(1.2,1.5)),ood_mat=dict(n=100,seed=7,eps=(12.,16.)),
 ood_exc=dict(n=100,seed=8,line=True),ood_size=dict(n=60,seed=9,nx=256),ood_size4=dict(n=20,seed=10,nx=512),
 train_long=dict(n=800,seed=21,M=8,nx=256),
 train_xl=dict(n=250,seed=22,M=8,nx=512),
 cal_long=dict(n=150,seed=31,nx=256),cal_xl=dict(n=100,seed=32,nx=512),
 dev_mat=dict(n=80,seed=107,eps=(12.,16.)),dev_size=dict(n=40,seed=109,nx=256))  # dev_*: algorithm development only
S=dict(S)
dev="cuda" if torch.cuda.is_available() else "cpu"
def line_sources(op,rng,M):
    """Line sources 6-20 cells outside the box, unit rms over the scatterer."""
    y,x=op.grid(); py=rng.choice([-1,1],M)*(op.ny/2+rng.uniform(6,20,M)); px=rng.uniform(-op.nx/2,op.nx/2,M)
    r=np.hypot(y.cpu().numpy()[None,:,None]-py[:,None,None],x.cpu().numpy()[None,None]-px[:,None,None])*float(op.kh[0])
    b=torch.from_numpy(hankel2(0,r)).to(op.chi.device)[None]*op.mask
    return b/(b.abs().pow(2).sum((-1,-2),keepdim=True)/op.mask.sum()).sqrt(),np.stack([px,py],-1)
def main(name):
    c=dict(S[name]); n,seed,M,line=c.pop("n"),c.pop("seed"),c.pop("M",16),c.pop("line",False)
    p=ROOT/f"data/processed/{name}.h5"
    if p.exists(): print(name,"exists"); return
    rng=np.random.default_rng(seed); ny,nx=32,c.get("nx",128); t0=time.time(); tmp=p.with_suffix(".tmp"); seen=set(); worst=0
    with h5py.File(tmp,"w") as f:
        d=dict(chi=f.create_dataset("chi",(n,ny,nx),"c8"),kh=f.create_dataset("kh",(n,),"f8"),theta=f.create_dataset("theta",(n,M),"f8"),
               w=f.create_dataset("w",(n,M,ny,nx),"c8",chunks=(1,M,ny,nx)))
        if line: d["b"]=f.create_dataset("b",(n,M,ny,nx),"c8"); 
        hs=[];meta=[];ts=[]
        i=0
        while i<n:
            chi,kh,m=sample(rng,**c); h=hashlib.sha1(chi.tobytes()+np.float64(round(kh,4)).tobytes()).hexdigest()
            if h in seen: continue
            seen.add(h)
            th=np.arange(M)*2*np.pi/M if not name.startswith("train") else rng.uniform(0,2*np.pi,M)
            op=VIE(torch.from_numpy(chi)[None].to(dev),[kh],torch.complex128)
            b=op.plane(torch.from_numpy(th))
            if line: b,pos=line_sources(op,rng,M); d["b"][i]=b[0].to(torch.complex64).cpu().numpy()
            t=time.perf_counter(); w=solve_dense(op,b); w[0,0,0,0].item(); ts.append(time.perf_counter()-t)
            if i%50==0: worst=max(worst,float((op.A(w)-b).norm()/b.norm()))
            d["chi"][i]=chi; d["kh"][i]=kh; d["theta"][i]=th; d["w"][i]=w[0].to(torch.complex64).cpu().numpy(); hs.append(h); meta.append(m); i+=1
            if i%500==0: print(name,i,f"{time.time()-t0:.0f}s",flush=True)
        f.attrs.update(config=json.dumps({**S[name],"name":name}),meta=json.dumps(meta),hash=json.dumps(hs),max_checked_residual=worst,solve_seconds_mean=float(np.mean(ts)))
    tmp.replace(p); print(f"{name} done {time.time()-t0:.0f}s, dense solve {np.mean(ts)*1e3:.0f} ms/geom, residual {worst:.1e}",flush=True)
if __name__=="__main__":
    for a in (sys.argv[1:] or S): main(a)
