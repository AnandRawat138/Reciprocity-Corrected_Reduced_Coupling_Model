"""Development go/no-go: 3-D finite arrays of boxes. Steps and time of diagonal and element-block operators, conventional against goal-oriented output."""
import sys,time; sys.path.insert(0,".")
import numpy as np,torch; from src.physics.vie3d import *; from src.correction.goal3d import *
torch.set_grad_enabled(False); sync=torch.cuda.synchronize
def array(n,rng,P=14,H=10,lam=24,eps=(4,9),types=8):
    N=n*P; chi=np.zeros((H,N,N),complex); lab=np.zeros((H,N,N),int); T=[(rng.integers(5,13),rng.integers(5,13)) for _ in range(types)]; e=rng.uniform(*eps)
    for i in range(n):
        for j in range(n):
            a,b=T[rng.integers(types)]; y=i*P+(P-a)//2; x=j*P+(P-b)//2; chi[:,y:y+a,x:x+b]=e-1; lab[:,y:y+a,x:x+b]=i*n+j+1
    return chi,lab,2*np.pi/lam
def dirs(m):
    # specular pair and broadside-type directions, TE polarisation
    t=np.deg2rad([0,180,30,150][:m]); return np.stack([np.sin(t),0*t,np.cos(t)],1),np.tile([0,1,0],(m,1))
# mesh convergence of one box, 0.42 x 0.33 x 0.42 wavelengths
for eps in(4.,6.,9.,12.):
    F=[]
    for r in(1,2,3): 
        chi=np.full((10*r,8*r,10*r),eps-1+0j); op=VIE3(torch.from_numpy(chi).cuda(),2*np.pi/24/r); h,_=goal_gcr(op,op.plane(*dirs(4)),diag3(op),300); F.append((h[-1][1]+h[-1][2]).numpy()/r**3)
    print("box eps",eps,"error h %.3f h/2 %.3f vs h/3"%tuple(np.abs(f-F[2]).max()/np.abs(F[2]).max() for f in F[:2]),flush=True)
rng=np.random.default_rng(99)
for n in(4,6,8,12):
    for c in range(2):
        chi,lab,kh=array(n,rng); ker=kernel_octant(kh,*chi.shape); op=VIE3(torch.from_numpy(chi).cuda(),kh,kern=ker); L=torch.from_numpy(lab).cuda().flatten()[op.cells]; B=op.plane(*dirs(2)); ref=None
        print(f"n {n} eps {chi.real.max()+1:.1f} N {op.N} gpu {torch.cuda.memory_allocated()/1e6:.0f} MB",flush=True)
        for name in("block","diag"):
            sync(); t=time.time(); M=element_blocks(op,L) if name=="block" else diag3(op); sync(); ts=time.time()-t; t=time.time(); h,_=goal_gcr(op,B,M,300,floor=3e-5); sync(); tt=(time.time()-t)/max(len(h)-1,1)
            if ref is None: ref=h[-1][1]+h[-1][2]; print("   ref residual %.1e"%h[-1][3])
            f=lambda X:float((X-ref).abs().max()/ref.abs().max()); first=lambda v,tol=.01:next((i for i,x in enumerate(v) if i and x<tol),999)
            print(f"   {name:6s} setup {ts:.2f}s step {tt*1e3:.0f} ms | steps to 1%: B'W {first([f(x[0]) for x in h])}  S_W {first([f(x[1]) for x in h])}  +eta {first([f(x[1]+x[2]) for x in h])} | residual<1% {first([x[3] for x in h])} last res {h[-1][3]:.0e}"+(f" distinct {M.distinct}" if name=="block" else ""),flush=True)
        del op,M,h; torch.cuda.empty_cache()
