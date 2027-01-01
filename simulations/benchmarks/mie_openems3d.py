"""openEMS 3-D chain against the Mie series (staircased sphere of equal volume)."""
import sys; sys.path.insert(0,"."); import json,numpy as np; from src.simulation.openems3d import solve; from src.physics.vie3d import mie
th=np.linspace(0,180,37); out=[]
for D in(12,24):
    c=np.arange(D)-(D-1)/2; z,y,x=np.meshgrid(c,c,c,indexing="ij"); s=x*x+y*y+z*z<=(D/2)**2; a=(3*s.sum()/(4*np.pi))**(1/3); Et,Ep,i=solve(s*3.+0j,1./a,th,np.array([0.,90.]),"results/logs/tmp_mie3",refine=1); S1,S2,_,_=mie(1.,2.,np.cos(np.deg2rad(th))); e2=np.linalg.norm(abs(Et[:,0])-abs(S2))/np.linalg.norm(S2); e1=np.linalg.norm(abs(Ep[:,1])-abs(S1))/np.linalg.norm(S1); out.append(dict(D=D,errE=float(e2),errH=float(e1),**i)); print("RESULT",out[-1],flush=True)
json.dump(out,open("results/raw/mie_openems3d.json","w"))
