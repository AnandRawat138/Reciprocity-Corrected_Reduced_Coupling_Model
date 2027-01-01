"""Reference-solver comparison with published measurements. Centre and permittivity are registered on 4 GHz ONLY;
all other frequencies are predictions up to one complex calibration constant per frequency (unknown horn gain).
Output: results/raw/fresnel_reference.json"""
import sys,json; from pathlib import Path; R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R))
import numpy as np; from scipy.optimize import minimize; from src.evaluation.fresnel import *; ROOT=Path(__file__).resolve().parents[1]
H=.0015; EM=np.arange(0,360,10.); RC=np.arange(0,360,5.)
def pred(cs,eps,f,h=H):
    c=np.asarray(cs); org=c.mean(0); s=c.max(0)-c.min(0)+2*RAD; nx,ny=[int(np.ceil(v/h/2)+2)*2 for v in s]
    return predict(cellmap(c,eps,h,ny,nx,org),h,org,f*1e9,EM,RC,dense)[0]
def comp(P,d,f):
    m=d["f"]==f; p=P[d["e"][m]-1,d["r"][m]-1]; y=(d["tot"]-d["inc"])[m]; g=np.vdot(p,y)/np.vdot(p,p); return float(np.linalg.norm(y-g*p)/np.linalg.norm(y)),g,p,y
if __name__=="__main__":
    out={}
    A=sys.argv[1:]
    for nm,x0 in(("dielTM_dec8f.exp",[0,.03,3.]),("twodielTM_8f.exp",None)):
        d=read(nm)
        if x0 is None:   # orientation unknown: scan, then refine
            sc=[]
            for t in np.arange(0,180,15):
                v=.045*ang(np.array([t]))[0]; sc.append((comp(pred([v,-v],3.,4),d,4)[0],t))
            t=min(sc)[1]; v=.045*ang(np.array([t]))[0]; x0=[*v,*-v,3.]; print("scan",sorted(sc)[:3])
        fun=lambda x:comp(pred(np.asarray(x[:-1]).reshape(-1,2)/1,x[-1],4),d,4)[0]
        z0=np.array([*(np.array(x0[:-1])*1e3),x0[-1]]); sim=np.vstack([z0]+[z0+np.eye(len(z0))[i]*(.2 if i==len(z0)-1 else 4.) for i in range(len(z0))])  # 4 mm / 0.2 steps
        r=minimize(lambda z:fun([*(z[:-1]/1e3),z[-1]]),z0,method="Nelder-Mead",options=dict(maxfev=220,initial_simplex=sim,xatol=.02,fatol=1e-4))
        x=[*(r.x[:-1]/1e3),r.x[-1]]; e={}
        for f in range(1,9): er,g,p,y=comp(pred(np.asarray(x[:-1]).reshape(-1,2),x[-1],f),d,f); e[f]=dict(rel_err=er,gain=abs(g))
        out[nm]=dict(centres_mm=[float(v*1e3) for v in x[:-1]],eps=float(x[-1]),registration_ghz=4,errors=e); print(nm,out[nm]["centres_mm"],x[-1],{f:round(v["rel_err"],3) for f,v in e.items()},flush=True)
    (ROOT/"results/raw/fresnel_reference.json").write_text(json.dumps(out,indent=1))
