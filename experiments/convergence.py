"""Mesh convergence of the VIE solver on fixed staircase geometry and comparison with openEMS (Exp. 7a, 8)."""
import sys,json; from pathlib import Path; R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R))
import numpy as np,torch; from src.physics.vie import *; from src.correction.galerkin import *
O=R/"simulations/openems/cases"
def vie(chi,kh,th,obs,r):
    c=np.kron(chi,np.ones((r,r))); op=VIE(torch.tensor(c[None],dtype=torch.complex128,device="cuda"),[kh/r],torch.complex128); b=op.plane([th])
    q=goal_galerkin(op,b,jacobi(op),1e-6,mode="residual",max_iter=600,max_basis=600,floor=1e-9); bo=op.plane(torch.tensor(obs+np.pi)); w=q.W; res=b-op.A(w)
    return (bil(bo,w)[0,:,0]*float(ff_scale(kh/r))).cpu().numpy(),float(q.res.max())
if __name__=="__main__":
    out={}
    for p in sorted(O.glob("*_r1.npz")):
        z=np.load(p); n=p.stem[:-3]; fr=z["fr"]; rec=dict(theta=float(z["theta"]),fr=fr.tolist(),obs=z["obs"].tolist(),info1=json.loads(str(z["info"])))
        oe={1:z["F"].reshape(len(fr),-1)}
        if (q:=O/f"{n}_r2.npz").exists(): zz=np.load(q); oe[2]=zz["F"].reshape(len(fr),-1); rec["info2"]=json.loads(str(zz["info"]))
        L=(1,2,3) if len(fr)==1 else (1,2); V={}
        for r in L: a=[vie(z["chi"],float(z["kh"])*f,float(z["theta"]),z["obs"],r) for f in fr]; V[r]=np.array([x[0] for x in a]); rec[f"res{r}"]=max(x[1] for x in a)
        d=lambda a,b:float(np.linalg.norm(a-b)/np.linalg.norm(b)); top=V[max(L)]
        rec["vie_self"]={r:d(V[r],top) for r in L}; rec["oe_vs_vie"]={f"{a}|{r}":d(oe[a],V[r]) for a in oe for r in L}
        if 2 in oe: rec["oe_self"]=d(oe[1],oe[2]); rec["oe_extrap_vs_vie"]=d((4*oe[2]-oe[1])/3,(4*V[2]-V[1])/3)
        rec["F"]={**{f"oe{a}":[oe[a].real.tolist(),oe[a].imag.tolist()] for a in oe},**{f"vie{r}":[V[r].real.tolist(),V[r].imag.tolist()] for r in L}}
        out[n]=rec; print(n,{k:round(v,4) for k,v in rec["vie_self"].items()},{k:round(v,3) for k,v in rec["oe_vs_vie"].items()},rec.get("oe_self"),rec.get("oe_extrap_vs_vie"),flush=True)
    (R/"results/raw/convergence.json").write_text(json.dumps(out))
