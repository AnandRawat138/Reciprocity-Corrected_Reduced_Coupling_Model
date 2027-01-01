"""Published measurements of Belkebir & Saillard (Inverse Problems 17, 2001): NOT measured in this project.
Nominal set-up: line-like horns, source radius 720 mm, receiver radius 760 mm, cylinders of radius 15 mm, eps_r = 3 +/- 0.3."""
from pathlib import Path
import numpy as np, torch
from scipy.special import hankel2
from src.physics.vie import *
R=Path(__file__).resolve().parents[2]/"data/external/fresnel2001"; RS,RR,RAD=.720,.760,.015; C0=299792458.
def read(name):
    a=np.loadtxt(R/name,comments="#"); return dict(e=a[:,0].astype(int),r=a[:,1].astype(int),f=a[:,2].astype(int),tot=a[:,3]+1j*a[:,4],inc=a[:,5]+1j*a[:,6])
def cellmap(centres,eps,h,ny,nx,org):
    """sub-cell averaged permittivity contrast; org = grid centre (m)"""
    s=(np.arange(8)-3.5)/8*h; y=org[1]+(np.arange(ny)-(ny-1)/2)*h; x=org[0]+(np.arange(nx)-(nx-1)/2)*h; f=np.zeros((ny,nx))
    for c in centres: f+=(((x[None,:,None,None]+s[None,None,None]-c[0])**2+(y[:,None,None,None]+s[None,None,:,None]-c[1])**2)<=RAD**2).mean((-1,-2))
    f[f<.1]=0; return (eps-1)*f
def src(k,h,ny,nx,org,pos):
    y=org[1]+(np.arange(ny)-(ny-1)/2)*h; x=org[0]+(np.arange(nx)-(nx-1)/2)*h
    r=np.sqrt((x[None,None]-pos[:,0,None,None])**2+(y[None,:,None]-pos[:,1,None,None])**2); return hankel2(0,k*r)
ang=lambda deg:np.stack([np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))],-1)
def predict(chi,h,org,f,em,rc,solver,dev="cuda",dtype=torch.complex128):
    """Scattered / incident field at receivers for unit line sources (4j/... common factor removed): matrices (n_em,n_rc)."""
    k=2*np.pi*f/C0; ny,nx=chi.shape; op=VIE(torch.tensor(chi[None],dtype=dtype,device=dev),[k*h],dtype); T=lambda p:torch.tensor(src(k,h,ny,nx,org,p)[None],dtype=dtype,device=dev)*op.mask
    be,br=T(RS*ang(em)),T(RR*ang(rc)); S=solver(op,be,br); a=k*h/np.sqrt(np.pi)
    d=np.linalg.norm(RS*ang(em)[:,None]-RR*ang(rc)[None],axis=-1)
    return S.cpu().numpy()*(-.5j*np.pi*a*jv(1,a)),hankel2(0,k*d)
dense=lambda op,be,br:bil(be,solve_dense(op,br))[0]
