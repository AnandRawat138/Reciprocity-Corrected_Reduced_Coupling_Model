"""Genuine openEMS (EC-FDTD) runs of 2-D TM_z scattering, independent of the VIE solver.

2-D reduction: two cells (openEMS minimum) in z between PEC plates (E_z only). A TF-SF plane wave (excitation type 10) illuminates the
object; E_z is recorded on a closed contour in the scattered-field region. Far field: 2-D surface equivalence evaluated with the same convention as vie.py
(openEMS frequency-domain dumps use exp(+j w t))."""
import json,os,shutil,sys,time
from pathlib import Path
import numpy as np
OE=os.environ.get("OPENEMS_INSTALL_PATH",str(__import__("pathlib").Path.home()/"Downloads/openEMS_x64_v0.37.0-rc1_msvc/openEMS"))
os.environ["OPENEMS_INSTALL_PATH"]=OE; os.environ["CSXCAD_INSTALL_PATH"]=OE
if hasattr(os,"add_dll_directory"): os.add_dll_directory(OE)
C0=299792458.

def boxes(chi):
    """Greedy rectangles covering equal-permittivity cells: [(i0,i1,j0,j1,chi)] half-open, rows=y."""
    todo=np.abs(chi)>0; out=[]
    while todo.any():
        i,j=np.argwhere(todo)[0]; v=chi[i,j]; j1=j
        while j1<chi.shape[1] and todo[i,j1] and chi[i,j1]==v: j1+=1
        i1=i+1
        while i1<chi.shape[0] and (todo[i1,j:j1]&(chi[i1,j:j1]==v)).all(): i1+=1
        todo[i:i1,j:j1]=False; out.append((i,i1,j,j1,v))
    return out

def run(chi,kh,theta,work,refine=1,pad=24,pml=10,tfsf=6,f0=10e9,end=1e-6,fr=(1.,),xml=None,keep=False,threads=6,nrts=200000):
    """chi: (ny,nx) complex cell map; one incidence angle. Returns dict with far-field evaluator data."""
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS
    import h5py
    t0=time.time(); ny,nx=chi.shape; k=2*np.pi*f0/C0; h=float(kh)/k; d=h/refine
    F=openEMS(NrTS=nrts,EndCriteria=end); F.SetGaussExcite(f0,f0*.3); F.SetBoundaryCond([f"PML_{pml}"]*4+["PEC","PEC"])
    X=ContinuousStructure(); F.SetCSX(X); g=X.GetGrid(); g.SetDeltaUnit(1.)
    lx=(np.arange(-(pad*refine+pml),(nx+pad)*refine+pml+1))*d-nx*h/2; ly=(np.arange(-(pad*refine+pml),(ny+pad)*refine+pml+1))*d-ny*h/2
    g.AddLine("x",lx); g.AddLine("y",ly); g.AddLine("z",[0,d,2*d])
    for n,(i0,i1,j0,j1,c) in enumerate(boxes(chi)):
        e=1+c; m=X.AddMaterial(f"m{n}",epsilon=float(e.real),kappa=float(-e.imag*2*np.pi*f0*8.8541878128e-12))
        m.AddBox([j0*h-nx*h/2,i0*h-ny*h/2,0],[j1*h-nx*h/2,i1*h-ny*h/2,2*d],priority=10)
    dr=[float(np.cos(theta)),float(np.sin(theta)),0.]; T=tfsf*h
    p=X.AddExcitation("pw",10,[0,0,1.]); p.SetPropagationDir(dr); p.SetFrequency(f0)
    p.AddBox([-nx*h/2-T,-ny*h/2-T,0],[nx*h/2+T,ny*h/2+T,2*d])
    S=(tfsf+6)*h; bx=[nx*h/2+S,ny*h/2+S]
    for nm,t in(("Ef",10),):
        q=X.AddDump(nm,dump_type=t,dump_mode=1,file_type=1,frequency=[float(f0*r) for r in fr]); q.AddBox([-bx[0],-bx[1],0],[bx[0],bx[1],2*d])
    w=Path(work).resolve(); xml and F.Write2XML(str(Path(xml).resolve())); shutil.rmtree(w,ignore_errors=True); w.mkdir(parents=True); cwd=os.getcwd()
    F.Run(str(w),cleanup=False,numThreads=threads)
    os.chdir(cwd)
    out={}
    for nm in("Ef",):
        with h5py.File(w/f"{nm}.h5") as f:
            out["Ez"]=[]
            for n in range(len(fr)):
                v=f[f"FieldData/FD/f{n}"][()]; v=v["r"]+1j*v["i"] if v.dtype.names else v; out["Ez"].append(v[2,:,:,1].T)
            out["x"],out["y"]=f["Mesh/x"][()],f["Mesh/y"][()]
    out.update(seconds=time.time()-t0,d=d,k=k*np.asarray(fr),cells=int(len(lx)*len(ly)),tbox=(nx*h/2+T,ny*h/2+T))
    if not keep: shutil.rmtree(w,ignore_errors=True)
    return out

def incident_amplitude(e,theta,n=0):
    """Complex amplitude of the injected plane wave from an empty run (reference normalisation) and its fit error."""
    X,Y=np.meshgrid(e["x"],e["y"]); m=(abs(X)<e["tbox"][0]-3*e["d"])&(abs(Y)<e["tbox"][1]-3*e["d"])
    p=np.exp(-1j*e["k"][n]*(np.cos(theta)*X+np.sin(theta)*Y))[m]; a=np.vdot(p,e["Ez"][n][m])/m.sum(); return a,float(np.linalg.norm(e["Ez"][n][m]-a*p)/np.linalg.norm(a*p))

def far_field(o,amp,obs,n=0):
    """F(s) = k^2 int chi E exp(jk s.r) dA from the scattered E_z on two adjacent contours (discrete Green identity)."""
    X,Y=np.meshgrid(o["x"],o["y"]); E=o["Ez"][n]/amp; out=[]
    for t in np.atleast_1d(obs):
        p=np.exp(1j*o["k"][n]*(np.cos(t)*X+np.sin(t)*Y)); f=0
        q=2 # contour cell inset from the dump edge
        for sl_in,sl_out in(((slice(q,-q),q),(slice(q,-q),q-1)),((slice(q,-q),-q-1),(slice(q,-q),-q)),((q,slice(q,-q)),(q-1,slice(q,-q))),((-q-1,slice(q,-q)),(-q,slice(q,-q)))):
            f+=np.sum(E[sl_in]*p[sl_out]-p[sl_in]*E[sl_out])
        out.append(f)
    return np.array(out)

def solve(chi,kh,theta,obs,work,**kw):
    """-> F (n_freq, n_obs) (n_freq axis dropped if one frequency), info"""
    o=run(chi,kh,theta,work,**kw); kw.pop("xml",None); e=run(chi*0,kh,theta,work,**kw); nf=len(o["k"])
    A=[incident_amplitude(e,theta,n) for n in range(nf)]; F=np.array([far_field(o,A[n][0],obs,n) for n in range(nf)])
    return (F[0] if nf==1 else F),dict(seconds_object=o["seconds"],seconds=o["seconds"]+e["seconds"],cells=o["cells"],incident_fit_error=max(a[1] for a in A),leakage=max(float(abs(far_field(e,A[n][0],obs,n)).max()) for n in range(nf)))
