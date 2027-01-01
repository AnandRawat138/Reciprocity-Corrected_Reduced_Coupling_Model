"""openEMS versus exact Mie series: circular dielectric cylinder, eps=4, ka=2, three mesh levels (parallel runs).
Also PML-distance sensitivity. Output: results/raw/openems_mie.json"""
import sys,json; sys.path.insert(0,"."); import numpy as np
from concurrent.futures import ProcessPoolExecutor
from src.simulation.openems2d import solve
from scipy.special import jv,hankel2
def mie(ka,eps,phi):
    n=np.arange(-30,31); m=np.sqrt(eps+0j); dj=lambda z:.5*(jv(n-1,z)-jv(n+1,z)); dh=.5*(hankel2(n-1,ka)-hankel2(n+1,ka))
    a=-(dj(ka)*jv(n,m*ka)-m*jv(n,ka)*dj(m*ka))/(dh*jv(n,m*ka)-m*hankel2(n,ka)*dj(m*ka)); return 4j*(a*np.exp(1j*n*np.asarray(phi)[:,None])).sum(1)
def job(a):
    n,pad,pml=a; ka=2.; h=2.2/n; c=(np.arange(n)-(n-1)/2)*h; chi=np.where(np.hypot(c[:,None],c[None])<=1,3+0j,0)
    th=.3; ob=np.linspace(0,2*np.pi,37)[:-1]; F,i=solve(chi,ka*h,th,ob,f"simulations/openems/mie_{n}_{pad}_{pml}",pad=pad,pml=pml,threads=2,tfsf=6)
    ex=mie(ka,4.,ob-th); return dict(n=n,pad=pad,pml=pml,rel_l2=float(np.linalg.norm(F-ex)/np.linalg.norm(ex)),**i,F=[F.real.tolist(),F.imag.tolist()],exact=[ex.real.tolist(),ex.imag.tolist()],obs=ob.tolist())
if __name__=="__main__":
    J=[(20,24,10),(40,24,10),(80,24,10),(40,16,10),(40,48,10),(40,24,16)]
    with ProcessPoolExecutor(3) as ex: R=list(ex.map(job,J))
    json.dump(R,open("results/raw/openems_mie.json","w"))
    for r in R: print({k:v for k,v in r.items() if k not in("F","exact","obs")})
