"""openEMS (EC-FDTD) scattering of 3-D voxel objects, independent of the integral equation code. Plane wave along +z, E along x (TF-SF, excitation type 10);
openEMS near-to-far-field transform. Returns E_theta, E_phi at r = 1 m divided by the incident amplitude measured in an empty run."""
import os,shutil,time; from pathlib import Path; import numpy as np
from src.simulation.openems2d import OE,C0
def boxes3(chi):
    todo=np.abs(chi)>0; out=[]
    while todo.any():
        k,i,j=np.argwhere(todo)[0]; v=chi[k,i,j]; j1=j
        while j1<chi.shape[2] and todo[k,i,j1] and chi[k,i,j1]==v: j1+=1
        i1=i+1
        while i1<chi.shape[1] and (todo[k,i1,j:j1]&(chi[k,i1,j:j1]==v)).all(): i1+=1
        k1=k+1
        while k1<chi.shape[0] and (todo[k1,i:i1,j:j1]&(chi[k1,i:i1,j:j1]==v)).all(): k1+=1
        todo[k:k1,i:i1,j:j1]=False; out.append((k,k1,i,i1,j,j1,v))
    return out
def run(chi,kh,theta_deg,phi_deg,work,refine=1,pad=12,pml=8,f0=10e9,end=1e-5,threads=4,nrts=100000,empty=False,xml=None):
    from CSXCAD import ContinuousStructure; from openEMS import openEMS; import h5py
    t0=time.time(); nz,ny,nx=chi.shape; k=2*np.pi*f0/C0; h=kh/k; d=h/refine; F=openEMS(NrTS=nrts if not empty else 3000*refine,EndCriteria=end); F.SetGaussExcite(f0,f0*.3); F.SetBoundaryCond([f"PML_{pml}"]*6); X=ContinuousStructure(); F.SetCSX(X); g=X.GetGrid(); g.SetDeltaUnit(1.)
    L=[(np.arange(-(pad*refine+pml),(n+pad)*refine+pml+1))*d-n*h/2 for n in(nx,ny,nz)]; [g.AddLine(a,l) for a,l in zip("xyz",L)]
    if not empty:
        for n,(k0,k1,i0,i1,j0,j1,c) in enumerate(boxes3(chi)): e=1+c; m=X.AddMaterial(f"m{n}",epsilon=float(e.real),kappa=float(-e.imag*2*np.pi*f0*8.8541878128e-12)); m.AddBox([j0*h-nx*h/2,i0*h-ny*h/2,k0*h-nz*h/2],[j1*h-nx*h/2,i1*h-ny*h/2,k1*h-nz*h/2],priority=10)
    T=np.array([nx,ny,nz])*h/2+4*h; p=X.AddExcitation("pw",10,[1.,0,0]); p.SetPropagationDir([0,0,1.]); p.SetFrequency(f0); p.AddBox(list(-T),list(T)); N=T+4*h; w=Path(work).resolve(); shutil.rmtree(w,ignore_errors=True); w.mkdir(parents=True); cwd=os.getcwd()
    if empty: q=X.AddDump("Ef",dump_type=10,dump_mode=1,file_type=1,frequency=[f0]); q.AddBox([-3*h]*3,[3*h]*3)
    else: nf=F.CreateNF2FFBox(start=list(-N),stop=list(N),frequency=[f0])
    xml and F.Write2XML(str(Path(xml).resolve())); F.Run(str(w),cleanup=False,numThreads=threads); os.chdir(cwd)
    if empty:
        with h5py.File(w/"Ef.h5") as f: v=f["FieldData/FD/f0"][()]; v=v["r"]+1j*v["i"] if v.dtype.names else v; x,y,z=[f[f"Mesh/{a}"][()] for a in "xyz"]
        E=v[0]; ph=np.exp(-1j*k*z); a=(E/ph).mean(); r=dict(amp=complex(a),spread=float(np.std(E/ph)/abs(a)))
    else: o=nf.CalcNF2FF(str(w),[f0],theta_deg,phi_deg,center=[0,0,0]); r=dict(Et=np.array(o.E_theta[0]),Ep=np.array(o.E_phi[0]))
    os.chdir(cwd); shutil.rmtree(w,ignore_errors=True); r.update(seconds=time.time()-t0,cells=int(np.prod([len(l) for l in L])),k=k,h=h); return r
def solve(chi,kh,th,ph,work,**kw):
    a=run(chi,kh,th,ph,work,**kw); e=run(chi,kh,th,ph,work,empty=True,**{k:v for k,v in kw.items() if k!="xml"}); return a["Et"]/e["amp"]*a["k"],a["Ep"]/e["amp"]*a["k"],dict(seconds=a["seconds"]+e["seconds"],cells=a["cells"],amp_spread=e["spread"])   # k r E/E0: dimensionless scattering amplitude
