"""Substrate validation: 3x3 arrays on a half-space, x-directed short current above the array, field on a plane above (seed 995001, used nowhere else)."""
import sys,json,subprocess; from pathlib import Path; R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R)); O=R/"simulations/openems/cases_sub"; O.mkdir(parents=True,exist_ok=True); import numpy as np
KH=2*np.pi/30; P,H,NZ,ZP=16,10,20,15; SRC=(17,21,17)
def cases():
    o=[]
    for i,es in enumerate((2.25,2.25,4.,4.)):
        rng=np.random.default_rng([995001,i]); T=[(rng.integers(5,14),rng.integers(5,14),rng.uniform(3,7)) for _ in range(3)]; ty=rng.integers(3,size=(3,3)); chi=np.zeros((H,3*P,3*P),complex)
        for a in range(3):
            for b in range(3): wy,wx,e=T[ty[a,b]]; y,x=a*P+(P-wy)//2,b*P+(P-wx)//2; chi[:,y:y+wy,x:x+wx]=e-1
        o.append((f"s{i}",chi,es,T,ty))
    return o
JOBS=[("free",None)]+[("substrate",i) for i in(0,2)]+[("array",i) for i in range(4)]
if __name__=="__main__":
    if sys.argv[1]=="one":
        from src.simulation.openems_sub import run; m,i=sys.argv[2],int(sys.argv[3]); c=cases()[i]; v,inf=run(c[1],KH,c[2],SRC,ZP,NZ,O/f"tmp_{m}{i}",mode=m); np.savez(O/f"{m}{i}.npz",E=v,info=json.dumps(inf))
    if sys.argv[1]=="run":
        for m,i in JOBS:
            i=i or 0; f=O/f"{m}{i}"
            if f.with_suffix(".npz").exists(): continue
            with open(f.with_suffix(".log"),"w") as g: rc=subprocess.run([sys.executable,__file__,"one",m,str(i)],cwd=R,stdout=g,stderr=subprocess.STDOUT).returncode
            print(m,i,"ok" if rc==0 else "FAILED",flush=True)
        print("OPENEMS SUB COMPLETE",flush=True)
    if sys.argv[1]=="compare":
        import torch; from src.physics.vie3d import *; from src.physics.halfspace import reflected_kernel; from src.correction.arraymodel import cocg; torch.set_grad_enabled(False); rel=lambda a,b:float(np.linalg.norm(a-b)/np.linalg.norm(b)); load=lambda n:np.load(O/f"{n}.npz")["E"].transpose(0,2,1); N=3*P; yy,xx=np.meshgrid(np.arange(N),np.arange(N),indexing="ij"); away=np.hypot(yy-SRC[1],xx-SRC[0])>5; out=[]; G={}
        def vie(chi,es,f):
            key=(f,es)
            if key not in G: k=G[(f,0)] if (f,0) in G else kernel_octant(KH/f,2*NZ*f,N*f,N*f); G[(f,0)]=k; G[key]=reflected_kernel(KH/f,es,NZ*f,N*f,N*f,k)[0]
            c=np.zeros((NZ,N,N),complex); c[:H]=chi; c=np.kron(c,np.ones((f,)*3)); op=VIE3(torch.from_numpy(c).cuda(),KH/f,kern=G[(f,0)][:,:NZ*f],refl=G[key]); s=torch.zeros(1,3,*c.shape,dtype=op.dtype,device="cuda"); z,y,x=SRC[2]*f,SRC[1]*f,SRC[0]*f; s[0,0,z:z+f,y:y+f,x:x+f]=1/f**3
            cut=lambda e:e[0,:,ZP*f:(ZP+1)*f,:N*f,:N*f].reshape(3,f,N,f,N,f).mean((1,3,5)).cpu().numpy()*f**3; e1=op.conv(s)[:,:,:,:N*f,:N*f]; t=op.hatr; op.hatr=None; e0=op.conv(s)[:,:,:,:N*f,:N*f]; op.hatr=t; b=op.pick(e1); m=(1/op.inv).repeat(3)[:,None]; h,w=cocg(op,b,lambda r:m*r,None,steps=900,floor=1e-4); return cut(e0),cut(e1-e0),cut(op.conv(op.full(w))),h[-1][2]
        free=load("free0")
        for i,(n,chi,es,_,_) in enumerate(cases()):
            o={}
            for f in(1,2):
                e0,er,es_,r=vie(chi,es,f); a=np.vdot(free[:,away],e0[:,away])/np.vdot(free[:,away],free[:,away]); o[f]=(rel(a*free[:,away],e0[:,away]),rel(er,a*(load(f"substrate{i//2*2}")-free)),rel(es_,a*(load(f"array{i}")-load(f"substrate{i//2*2}"))),r)
            out.append(dict(case=n,es=es,res=max(o[1][3],o[2][3]),free_h=o[1][0],free_h2=o[2][0],refl_h=o[1][1],refl_h2=o[2][1],arr_h=o[1][2],arr_h2=o[2][2])); print({k:round(v,4) if isinstance(v,float) else v for k,v in out[-1].items()},flush=True)
        (R/"results/raw/openems_sub.json").write_text(json.dumps(out))
