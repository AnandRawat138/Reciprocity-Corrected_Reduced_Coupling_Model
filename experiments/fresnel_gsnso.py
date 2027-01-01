"""GSNSO on the published measurement geometries (line sources, eps ~ 3.3, smoothed rims: all outside training).
Queries: one emitter + three receivers. Output: results/raw/fresnel_gsnso.json"""
import sys,json; from pathlib import Path; ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np,torch; from experiments.evaluate import load,op_apply,goal_galerkin,bil,KAPPA,jacobi,RAW,SMOKE; from src.evaluation import fresnel as fr
from src.physics.vie import *
H=.0015; TOL=.02
@torch.no_grad()
def main():
    net=load("gsnso_s0"); q=json.load(open(RAW/"calibration.json"))["q"]; qs=q["jacobi|4"]["0.1"]; q=q["gsnso_s0|4"]["0.1"]; ref=json.load(open(ROOT/"results/raw/fresnel_reference.json")); out={}
    for nm,g in ref.items():
        d=fr.read(nm); c=np.array(g["centres_mm"]).reshape(-1,2)/1e3; org=c.mean(0); s=c.max(0)-c.min(0)+2*fr.RAD; nx,ny=[int(np.ceil(v/H/4)+1)*4 for v in s]; chi=fr.cellmap(c,g["eps"],H,ny,nx,org); out[nm]={}
        for f in ((5,) if SMOKE else range(1,9)):
            k=2*np.pi*f*1e9/fr.C0; m=d["f"]==f; X=torch.tensor(chi[None],dtype=torch.complex64,device="cuda"); op=VIE(X,[k*H]); od=VIE(X,[k*H],torch.complex128); M=op_apply(net,op,X,op.kh)
            P0=[];P1=[];PR=[];Y=[];it=[];fb=0;n=0
            for e in range(1,37,3):
                j=np.where(m&(d["e"]==e))[0]; j=j[:len(j)//3*3]; T=lambda p:torch.tensor(fr.src(k,H,ny,nx,org,p)[None],dtype=torch.complex128,device="cuda")*op.mask
                b=torch.cat([T(fr.RS*fr.ang(np.array([(e-1)*10.]))),T(fr.RR*fr.ang((d["r"][j]-1)*5.))],1); Sd=bil(solve_dense(od,b[:,:1]),b[:,1:])[0,0]
                PR+=Sd.cpu().tolist(); Y+=(d["tot"]-d["inc"])[j].tolist()
                for a in range(0,len(j),3):
                    bb=b[:,[0,1+a,2+a,3+a]].to(torch.complex64); w=torch.zeros(4,4,dtype=torch.bool,device="cuda"); w[0,1:]=True
                    r=goal_galerkin(op,bb,M,TOL,q=q,want=w,kappa=KAPPA,max_iter=40,history=True,safeguard=jacobi(op),q_safe=qs); P0+=r.history[0][2][0,1:].cpu().tolist(); P1+=r.S[0,1:].cpu().tolist(); it.append(r.iters); fb+=int(not r.accepted[0,1:].all()); n+=1
            P0,P1,PR,Y=map(np.array,(P0,P1,PR,Y)); cal=lambda p:float(np.linalg.norm(Y-p*np.vdot(p,Y)/np.vdot(p,p))/np.linalg.norm(Y)); dl=lambda p:float(np.linalg.norm(p-PR)/np.linalg.norm(PR))
            z=lambda v:[v.real.tolist(),v.imag.tolist()]
            out[nm][f]=dict(vs_measurement=dict(operator=cal(P0),gsnso=cal(P1),reference=cal(PR)),vs_solver=dict(operator=dl(P0),gsnso=dl(P1)),iters=float(np.mean(it)),fallback=fb/n,first_emitter=dict(rc=((d["r"][m&(d["e"]==1)]-1)*5)[:48].tolist(),y=z(Y[:48]),gsnso=z(P1[:48]),op=z(P0[:48]),ref=z(PR[:48]),gain=z(np.array([np.vdot(P1,Y)/np.vdot(P1,P1)])))); print(nm,f,{a:round(v,3) for a,v in out[nm][f]["vs_measurement"].items()},{a:round(v,4) for a,v in out[nm][f]["vs_solver"].items()},round(np.mean(it),1),fb/n,flush=True)
    (RAW/"fresnel_gsnso.json").write_text(json.dumps(out))
main()
