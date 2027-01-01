"""3-D solver against the Mie series: bistatic amplitudes in both principal planes, voxel spheres of equal volume."""
import sys,json,time; sys.path.insert(0,".")
import numpy as np,torch; from src.physics.vie3d import *
def solve(op,b,tol=1e-5,mx=400):
    """block GCR with the diagonal operator"""
    chi=1/op.inv.repeat(3)[:,None]; R=b.clone(); X=torch.zeros_like(b); P=Q=None
    for i in range(mx):
        if (R.norm(dim=0)/b.norm(dim=0)).max()<tol: break
        Z=chi*R; A=op.A(Z)
        for _ in range(2):
            if Q is not None: H=Q.mH@A; A=A-Q@H; Z=Z-P@H
            q,r=torch.linalg.qr(A); A=q; Z=torch.linalg.solve_triangular(r,Z,upper=True,left=False)
        C=A.mH@R; X=X+Z@C; R=R-A@C; P=Z if P is None else torch.cat([P,Z],1); Q=A if Q is None else torch.cat([Q,A],1)
    return X,i
out=[]; th=np.linspace(0,np.pi,37)
for eps in(4.,10.):
    for ka in(1.,2.):
        for D in(8,12,16,24,32):
            c=np.arange(D)-(D-1)/2; z,y,x=np.meshgrid(c,c,c,indexing="ij"); s=x*x+y*y+z*z<=(D/2)**2; a=(3*s.sum()/(4*np.pi))**(1/3); kh=ka/a; op=VIE3(torch.from_numpy(s*(eps-1)+0j).cuda(),kh)
            t=time.time(); b=op.plane([[0,0,1],[0,0,1]],[[1,0,0],[0,1,0]]); p,it=solve(op,b); d=np.stack([np.sin(th),0*th,np.cos(th)],1)
            F2=op.plane(d,np.stack([np.cos(th),0*th,-np.sin(th)],1)).conj().T@p[:,0]; F1=op.plane(d,np.tile([0,1,0],(37,1))).conj().T@p[:,1]; f=kh**3/(4*np.pi); S1,S2,_,_=mie(ka,np.sqrt(eps),np.cos(th))
            # exp(+jwt): compare complex amplitudes up to the convention S = j conj
            v=np.concatenate([F1.cpu().numpy(),F2.cpu().numpy()])*f; w=np.concatenate([S1,S2]); e=min(np.linalg.norm(1j*v-w.conj()),np.linalg.norm(-1j*v-w.conj()))/np.linalg.norm(w); em=np.linalg.norm(abs(v)-abs(w))/np.linalg.norm(w)
            out.append(dict(eps=eps,ka=ka,D=D,cells_per_wavelength_inside=2*np.pi/kh/np.sqrt(eps),err=float(e),err_mag=float(em),iters=it)); print(f"eps {eps} ka {ka} D {D} cells/lambda_d {out[-1]['cells_per_wavelength_inside']:.0f} err {e:.4f} |err| {em:.4f} it {it} {time.time()-t:.1f}s",flush=True)
json.dump(out,open("results/raw/mie3d.json","w"))
