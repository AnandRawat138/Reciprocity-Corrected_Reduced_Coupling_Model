"""Mesh h/2 (wavelength/54 to /66) with the two-grid element inverse (K = 48) and r = 32. FROZEN before these queries were generated; own calibration set, same score and acceptance rule as study3d.
python experiments/fine3d.py finecal fine finetight | mesh"""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.study3d import *
SF=dict(finecal=(41101,40,6,(5,13)),fine=(42101,24,8,(5,13)),finetight=(43101,12,6,(12,15))); P,H=16,10; up=lambda c:np.kron(c,np.ones((2,2,2)))
def run(split):
    seed,nq,n,w=SF[split]; out=[]; t0=time.time()
    for i in range(nq):
        rng=np.random.default_rng([seed,i]); lam=int(rng.choice((27,30,33)))*2; ker=kernel(lam,2*H,2*n*P); p=[up(pattern(rng,H,P,w,rng.uniform(3,9)*(1-1j*rng.uniform(0,.05))-1,"box")) for _ in range(4)]; ty=rng.integers(4,size=(n,n)); torch.cuda.empty_cache(); sync(); t=time.perf_counter(); lib=Library(p,2*np.pi/lam,n,32,ker,K=48,twogrid=True); sync(); tl=time.perf_counter()-t
        sync(); t=time.perf_counter(); L=Layout(lib,ty); sync(); ts=time.perf_counter()-t; B=request(L.op,rng); L.one_shot(B); sync(); t=time.perf_counter(); S,e,_,_=L.one_shot(B); sync(); t1=time.perf_counter()-t; h,_=cocg(L.op,B,L.M,L.C,floor=3e-5,steps=80); ref=h[-1][0]; sync(); t=time.perf_counter(); g,_=cocg(L.op,B,L.M,None,floor=1e-3,steps=250); sync(); tc=(time.perf_counter()-t)/len(g); out.append(dict(N=L.op.N,lam=lam,lib_s=tl,setup=ts,shot=t1,cocg_step=tc,ref_res=h[-1][2],r={"32":trace(h,ref)},cocg=trace(g,ref))); del lib,L
        if i%4==3: print(split,i+1,"%.0fs"%(time.time()-t0),"N",out[-1]["N"],"corr %.5f"%out[-1]["r"]["32"][0][1],"ref %.0e"%out[-1]["ref_res"],flush=True)
    (RAW/f"study3d_{split}.json").write_text(json.dumps(out)); print(split,"saved",flush=True)
def mesh():
    """the openEMS arrays: proposed method on h and h/2, linear extrapolation 2 S(h/2) - S(h), against openEMS and against the extrapolation that includes h/3"""
    from experiments.openems3d_cases import cases,KH,TH,O; t=np.deg2rad(TH); rel=lambda a,b:float(np.linalg.norm(a-b)/np.linalg.norm(b)); al=lambda a,b:a*np.exp(-1j*np.angle(np.vdot(b,a))); out=[]
    d=np.concatenate([np.stack([np.sin(t),0*t,np.cos(t)],1),np.stack([0*t,np.sin(t),np.cos(t)],1)]); e=np.concatenate([np.stack([np.cos(t),0*t,-np.sin(t)],1),np.tile([-1.,0,0],(37,1))])
    for n,chi,T,ty in cases():
        F={}
        for f in(1,2):
            p=[box(H,P,a,b,c-1) for a,b,c in T]; lib=Library(p if f==1 else [up(x) for x in p],KH/f,3,32,**({} if f==1 else dict(K=48,twogrid=True))); L=Layout(lib,ty); B=L.op.plane(np.concatenate([[[0,0,1]],-d]),np.concatenate([[[1,0,0]],e])); W=L.C(B); R=B-L.op.A(W); F[f]=(B.T@W+R.T@L.M(R))[1:,0].cpu().numpy()*(KH/f)**3/(4*np.pi); del lib,L
        x=2*F[2]-F[1]; o=[]
        for r in(1,2): z=np.load(O/f"{n}_r{r}.npz"); o.append(np.concatenate([z["Et"][:,0],z["Ep"][:,1]]))
        o2=o[1]; ox=2*al(o[1],x)-al(o[0],x); out.append(dict(case=n,h=rel(al(F[1],o2),o2),h2=rel(al(F[2],o2),o2),x=rel(al(x,o2),o2),h_x=rel(al(F[1],ox),ox),h2_x=rel(al(F[2],ox),ox),x_x=rel(al(x,ox),ox),F=dict(rom2=np.abs(F[2]).tolist(),romx=np.abs(x).tolist()))); print({k:(round(v,4) if isinstance(v,float) else v) for k,v in out[-1].items() if k!="F"},flush=True)
    (RAW/"mesh3d.json").write_text(json.dumps(out))
if __name__=="__main__":
    for s in sys.argv[1:]: mesh() if s=="mesh" else run(s)
