"""Mesh study of the openEMS arrays without a free phase per case. solve: complex far fields of the integral equation at h, h/2, h/3 and of the proposed method at h/2 (compact inverse).
compare: one phase constant per openEMS mesh, common to all eight arrays (same box, same source plane, hence the same phase convention); per-case phases are reported, not removed."""
import sys,json; from pathlib import Path; R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R)); import numpy as np
from experiments.openems3d_cases import cases,KH,TH,O
F=R/"results/raw/phase3d.npz"; t=np.deg2rad(TH); d=np.concatenate([np.stack([np.sin(t),0*t,np.cos(t)],1),np.stack([0*t,np.sin(t),np.cos(t)],1)]); e=np.concatenate([np.stack([np.cos(t),0*t,-np.sin(t)],1),np.tile([-1.,0,0],(37,1))]); rel=lambda a,b:float(np.linalg.norm(a-b)/np.linalg.norm(b))
def solve():
    import torch; from src.physics.vie3d import VIE3; from src.correction.arraymodel import box,Library,Layout,cocg; torch.set_grad_enabled(False); o={}
    for n,chi,T,ty in cases():
        for r in(1,2,3):
            op=VIE3(torch.from_numpy(np.kron(chi,np.ones((r,)*3))).cuda(),KH/r); b=op.plane([[0,0,1]],[[1,0,0]]); x=(1/op.inv).repeat(3)[:,None]; h,w=cocg(op,b,lambda q:x*q,None,steps=900,floor=1e-4); assert h[-1][2]<5e-4,(n,r,h[-1][2]); o[f"{n}_v{r}"]=(op.plane(d,e).conj().T@w[:,0]).cpu().numpy()*(KH/r)**3/(4*np.pi); del op
        lib=Library([np.kron(box(10,16,a,b,c-1),np.ones((2,2,2))) for a,b,c in T],KH/2,3,32,K=48,twogrid=True); L=Layout(lib,ty); B=L.op.plane(np.concatenate([[[0,0,1]],-d]),np.concatenate([[[1,0,0]],e])); S,eta,_,_=L.one_shot(B); o[f"{n}_rom2"]=(S+eta)[1:,0].cpu().numpy()*(KH/2)**3/(4*np.pi); del lib,L; torch.cuda.empty_cache(); print(n,"ok",flush=True)
    np.savez(F,**o); print("PHASE SOLVE COMPLETE",flush=True)
def compare():
    Z=np.load(F); N=[c[0] for c in cases()]; V={k:np.stack([Z[f"{n}_{k}"] for n in N]) for k in("v1","v2","v3","rom2")}; x=3*V["v3"]-2*V["v2"]; G={}
    for r in(1,2): G[r]=np.stack([np.concatenate([z["Et"][:,0],z["Ep"][:,1]]) for z in(np.load(O/f"{n}_r{r}.npz") for n in N)])
    ph={r:[float(np.angle(np.vdot(a,b))) for a,b in zip(x,G[r])] for r in G}; c={r:float(np.angle(np.vdot(x,G[r]))) for r in G}; G={r:G[r]*np.exp(-1j*c[r]) for r in G}; gx=2*G[2]-G[1]
    o=dict(common=c,spread={r:[float(np.degrees(np.angle(np.exp(1j*(p-c[r]))))) for p in ph[r]] for r in ph},cases=[dict(case=n,v1_x=rel(V["v1"][i],x[i]),v2_x=rel(V["v2"][i],x[i]),v3_x=rel(V["v3"][i],x[i]),o1_x=rel(G[1][i],x[i]),o2_x=rel(G[2][i],x[i]),ox_x=rel(gx[i],x[i]),v1_ox=rel(V["v1"][i],gx[i]),v2_ox=rel(V["v2"][i],gx[i]),rom2_v2=rel(V["rom2"][i],V["v2"][i]),rom2_ox=rel(V["rom2"][i],gx[i])) for i,n in enumerate(N)])
    (R/"results/raw/phase3d.json").write_text(json.dumps(o,indent=1)); print("case phase minus common (deg)",{r:np.round(v,2).tolist() for r,v in o["spread"].items()})
    for k in o["cases"][0]:
        if k!="case": v=[q[k] for q in o["cases"]]; print(f"{k:8s} median {np.median(v):.4f} max {max(v):.4f}")
if __name__=="__main__": {"solve":solve,"compare":compare}[sys.argv[1]]()
