"""3-D openEMS validation on 3x3 arrays (seed 991001, used nowhere else). run: openEMS environment, resumable, one subprocess per case; compare: main environment.
Both solvers at h and h/2 (a few at h/3) with Richardson extrapolation for an error of order p fixed beforehand to 1 (staircase-free boxes, first-order interface treatment)."""
import sys,json,subprocess; from pathlib import Path; R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R)); O=R/"simulations/openems/cases3d"; O.mkdir(parents=True,exist_ok=True)
import numpy as np
TH=np.linspace(0,180,37); PH=np.array([0.,90.]); KH=2*np.pi/30
def cases():
    C=[]
    for i in range(8):
        rng=np.random.default_rng([991001,i]); P,H=16,10; T=[(rng.integers(5,14),rng.integers(5,14),rng.uniform(3,7)*(1-1j*rng.uniform(0,.05)*(i%2))) for _ in range(3)]; ty=rng.integers(3,size=(3,3)); chi=np.zeros((H,3*P,3*P),complex)
        for a in range(3):
            for b in range(3): wy,wx,e=T[ty[a,b]]; y,x=a*P+(P-wy)//2,b*P+(P-wx)//2; chi[:,y:y+wy,x:x+wx]=e-1
        C.append((f"a{i}",chi,T,ty))
    return C
if __name__=="__main__":
    if sys.argv[1]=="one":
        from src.simulation.openems3d import solve; n,r=sys.argv[2],int(sys.argv[3]); c=next(c for c in cases() if c[0]==n); Et,Ep,i=solve(c[1],KH,TH,PH,O/f"tmp_{n}_{r}",refine=r,threads=4,xml=O/f"{n}_r{r}.xml"); np.savez(O/f"{n}_r{r}.npz",Et=Et,Ep=Ep,info=json.dumps({k:float(v) for k,v in i.items()}))
    if sys.argv[1]=="run":
        for r in(1,2):
            for c in cases():
                f=O/f"{c[0]}_r{r}"
                if f.with_suffix(".npz").exists(): continue
                with open(f.with_suffix(".log"),"w") as g: rc=subprocess.run([sys.executable,__file__,"one",c[0],str(r)],cwd=R,stdout=g,stderr=subprocess.STDOUT).returncode
                print(c[0],r,"ok" if rc==0 else "FAILED",flush=True)
        print("OPENEMS3D COMPLETE",flush=True)
    if sys.argv[1]=="compare":
        import torch; from src.physics.vie3d import *; from src.correction.arraymodel import *; torch.set_grad_enabled(False); out=[]; t=np.deg2rad(TH); rel=lambda a,b:float(np.linalg.norm(a-b)/np.linalg.norm(b))
        d=np.concatenate([np.stack([np.sin(t),0*t,np.cos(t)],1),np.stack([0*t,np.sin(t),np.cos(t)],1)]); e=np.concatenate([np.stack([np.cos(t),0*t,-np.sin(t)],1),np.tile([-1.,0,0],(37,1))]); align=lambda a,b:a*np.exp(-1j*np.angle(np.vdot(b,a)))
        def vie(chi,ref,lib=None):
            c=np.kron(chi,np.ones((ref,)*3)); op=VIE3(torch.from_numpy(c).cuda(),KH/ref); b=op.plane([[0,0,1]],[[1,0,0]]); x=(1/op.inv).repeat(3)[:,None]; h,w=cocg(op,b,lambda r:x*r,None,steps=900,floor=1e-4); F=(op.plane(d,e).conj().T@w[:,0]).cpu().numpy()*(KH/ref)**3/(4*np.pi); return F,h[-1][2],op.N
        for n,chi,T,ty in cases():
            V={r:vie(chi,r) for r in(1,2,3)}; O_={}; torch.cuda.empty_cache()
            for r in(1,2):
                z=np.load(O/f"{n}_r{r}.npz"); O_[r]=np.concatenate([z["Et"][:,0],z["Ep"][:,1]])
            v0=3*V[3][0]-2*V[2][0]; o={r:align(O_[r],v0) for r in O_}; ox=align(2*o[2]-o[1],v0)
            lib=Library([box(10,16,a,b_,ee-1) for a,b_,ee in T],KH,3,32); L=Layout(lib,ty); B=L.op.plane(np.concatenate([[[0,0,1]],-d]),np.concatenate([[[1,0,0]],e])); W=L.C(B); R_=B-L.op.A(W); S=(B.T@W+R_.T@L.M(R_))[1:,0].cpu().numpy()*KH**3/(4*np.pi)
            out.append(dict(case=n,vie_res=max(V[r][1] for r in V),vie_h=rel(V[1][0],v0),vie_h2=rel(V[2][0],v0),vie_h3=rel(V[3][0],v0),oems_h=rel(o[1],v0),oems_h2=rel(o[2],v0),oems_x=rel(ox,v0),rom_vs_vie=rel(S,V[1][0]),rom_vs_oems=rel(align(S,o[2]),o[2]),F=dict(vie=np.abs(v0).tolist(),oems=np.abs(ox).tolist(),rom=np.abs(S).tolist()))); print({k:(round(v,4) if isinstance(v,float) else v) for k,v in out[-1].items() if k!="F"},flush=True)
        json.dump(out,open(R/"results/raw/openems3d.json","w"))
