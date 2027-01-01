"""Application: transmissive beam deflector on a finite n x n array. The design starts from the usual local-phase rule (isolated element response)
and is then improved by element-wise search with the reduced model, i.e. with full coupling. Final designs are checked by the full solver (residual 3e-5).
Merit: power radiated into the target direction for a given incident field, |F(target)|^2, relative to the local-phase design."""
import sys,time,json; from pathlib import Path; R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R))
import numpy as np,torch; from src.correction.arraymodel import *; from experiments.study3d import kernel
torch.set_grad_enabled(False); sync=torch.cuda.synchronize
def main(n=12,P=14,H=12,lam=27,eps=6.,ang=20.,iters=1500,seed=0,save=True):
    kh=2*np.pi/lam; W=[4,5,6,7,8,9,10,11]; ker=kernel(lam,H,n*P); sync(); t=time.time(); lib=Library([box(H,P,w,w,eps-1) for w in W],kh,n,16,ker); sync(); tl=time.time()-t; nt=len(W); a=np.deg2rad(ang)
    d=[[0,0,1],[-np.sin(a),0,-np.cos(a)]]; e=[[0,1,0],[0,1,0]]      # excitation +z, TE; observation towards (sin a, 0, cos a)
    # projected right-hand sides V^T b for every type at the array centre cell, shifted by lattice phases
    big=Layout(lib,np.zeros((n,n),int)); f=[]
    for q in range(nt):
        L=Layout(lib,np.full((n,n),q),coarse=False); B=L.op.plane(d,e); g=torch.empty(n*n,lib.r,2,dtype=B.dtype,device=B.device); u=torch.empty(n*n,2,2,dtype=B.dtype,device=B.device)
        for ee,I,_ in L.g: g[ee]=torch.einsum("ab,eam->ebm",lib.V[q],B[I]); u[ee]=torch.einsum("eam,ab,ebk->emk",B[I],lib.inv[q],B[I])
        f.append((g,u[:,1,0]))
    G=torch.stack([x[0] for x in f]); U=torch.stack([x[1] for x in f]).cpu().numpy(); k=torch.arange(n*n,device="cuda"); y,x=k//n,k%n; Dy,Dx=(y[:,None]-y)%(2*n),(x[:,None]-x)%(2*n); r=lib.r; calls=0
    def merit(ty):
        nonlocal calls; calls+=1; t=torch.from_numpy(ty.ravel()).cuda(); E=lib.tab[t[:,None],t[None],Dy,Dx].permute(0,2,1,3).reshape(n*n*r,n*n*r); g=G[t,k].reshape(n*n*r,2); return complex((g[:,1]@torch.linalg.solve(E,g[:,0])).cpu())
    # local-phase design: best common phase offset
    best=None
    for ph in np.linspace(0,2*np.pi,24,endpoint=False): ty=np.argmax((U*np.exp(-1j*ph)).real,0).reshape(n,n); s=abs(U[ty.ravel(),np.arange(n*n)].sum()); best=(s,ty) if best is None or s>best[0] else best
    t0=best[1]; rng=np.random.default_rng(seed); cur=t0.copy(); c=abs(merit(cur)); hist=[(0,c)]; sync(); t=time.time(); calls=0
    for it in range(iters):
        new=cur.copy(); i,j=rng.integers(n,size=2); q=rng.integers(nt); new[i,j]=q; 
        if rng.random()<.5: new[n-1-i,j]=q        # the excitation and target are symmetric in y
        v=abs(merit(new))
        if v>c: cur,c=new,v
        hist.append((it+1,c))
    sync(); ts=time.time()-t; out=dict(n=n,lib_s=tl,search_s=ts,evaluations=calls,hist=hist,types=W,start=t0.tolist(),final=cur.tolist())
    for nm,ty in(("start",t0),("final",cur)):
        L=Layout(lib,ty); B=L.op.plane(d,e); S,eta,_,_=L.one_shot(B); h,_=cocg(L.op,B,L.M,L.C,floor=3e-5); ref=h[-1][0]; cocg(L.op,B,L.M,None,floor=.01,steps=3); sync(); t=time.time(); g,_=cocg(L.op,B,L.M,None,floor=.01,steps=500); sync(); tc=time.time()-t
        th=np.deg2rad(np.linspace(-90,90,181)); D=L.op.plane(np.stack([-np.sin(th),0*th,-np.cos(th)],1),np.tile([0,1,0],(181,1))); _,w=cocg(L.op,B,L.M,L.C,floor=3e-5); pat=(D.T@w[:,0]).abs().cpu().numpy()
        out[nm+"_eval"]=dict(reduced=abs(merit(ty)),corrected=float((S+eta)[1,0].abs()),eta=float(eta[1,0].abs()),full=float(ref[1,0].abs()),local=float(abs(U[ty.ravel(),np.arange(n*n)].sum())),cocg_s=tc,cocg_steps=len(g)-1,N=L.op.N,pattern=pat.tolist()); print(nm,{a:b for a,b in out[nm+"_eval"].items() if a!="pattern"},flush=True)
    print("library %.1fs search %.1fs for %d evaluations; merit gain (power) %.2f"%(tl,ts,calls,(out["final_eval"]["full"]/out["start_eval"]["full"])**2))
    if save: (R/"results/raw/design3d.json").write_text(json.dumps(out))
if __name__=="__main__": main(n=6,iters=200,save=False) if "small" in sys.argv else main()
