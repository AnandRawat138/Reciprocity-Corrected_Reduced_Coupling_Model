"""openEMS: short x-directed current above an array on a dielectric half-space (the substrate runs into the PML). FDTD cell d = h/2, so that the centres of VIE cells are mesh nodes.
Returns the three field components at the centres of VIE cells of the plane z = (zp + 1/2) h."""
import os,shutil,time; from pathlib import Path; import numpy as np; from src.simulation.openems2d import OE,C0; from src.simulation.openems3d import boxes3
def run(chi,kh,es,src,zp,nz,work,pad=12,pml=8,f0=10e9,end=1e-5,threads=4,mode="array"):
    """src: cell index (x,y,z) of the source; mode: array | substrate | free"""
    from CSXCAD import ContinuousStructure; from openEMS import openEMS; import h5py
    t0=time.time(); H,ny,nx=chi.shape; k=2*np.pi*f0/C0; h=kh/k; d=h/2; F=openEMS(NrTS=60000,EndCriteria=end); F.SetGaussExcite(f0,f0*.3); F.SetBoundaryCond([f"PML_{pml}"]*6); X=ContinuousStructure(); F.SetCSX(X); g=X.GetGrid(); g.SetDeltaUnit(1.); q=2*pad+pml
    L=[np.arange(-q,2*nx+q+1)*d,np.arange(-q,2*ny+q+1)*d,np.arange(-q,2*nz+q+1)*d]; [g.AddLine(a,l) for a,l in zip("xyz",L)]; w0=2*np.pi*f0*8.8541878128e-12
    if mode!="free": m=X.AddMaterial("sub",epsilon=float(np.real(es)),kappa=float(-np.imag(es)*w0)); m.AddBox([L[0][0],L[1][0],L[2][0]],[L[0][-1],L[1][-1],0],priority=5)
    if mode=="array":
        for n,(k0,k1,i0,i1,j0,j1,c) in enumerate(boxes3(chi)): m=X.AddMaterial(f"m{n}",epsilon=float((1+c).real),kappa=float(-c.imag*w0)); m.AddBox([j0*h,i0*h,k0*h],[j1*h,i1*h,k1*h],priority=10)
    e=X.AddExcitation("j",0,[1.,0,0]); c=[(src[i]+.5)*h for i in range(3)]; e.AddBox([c[0]-d,c[1],c[2]],[c[0]+d,c[1],c[2]]); D=X.AddDump("Ef",dump_type=10,dump_mode=1,file_type=1,frequency=[f0]); D.AddBox([0,0,(zp+.5)*h],[nx*h,ny*h,(zp+.5)*h])
    w=Path(work).resolve(); shutil.rmtree(w,ignore_errors=True); w.mkdir(parents=True); cwd=os.getcwd(); F.Run(str(w),cleanup=False,numThreads=threads); os.chdir(cwd)
    with h5py.File(w/"Ef.h5") as f: v=f["FieldData/FD/f0"][()]; v=v["r"]+1j*v["i"] if v.dtype.names else v; x,y=(f[f"Mesh/{a}"][()] for a in "xy")
    shutil.rmtree(w,ignore_errors=True); ix=[int(np.argmin(abs(x-(i+.5)*h))) for i in range(nx)]; iy=[int(np.argmin(abs(y-(i+.5)*h))) for i in range(ny)]; return v[:,:,:,0][:,ix][:,:,iy],dict(seconds=time.time()-t0,cells=int(np.prod([len(l) for l in L])))   # (3, nx, ny)
