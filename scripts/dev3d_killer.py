"""Development killer test, 3-D arrays, element-block operator, two directions, target 1 %.
Rules calibrated on 40 arrays (n=4), applied to other arrays. Competitor: block COCG, whose Galerkin output is second order by itself."""
import sys,time,json; sys.path.insert(0,".")
import numpy as np,torch; from src.physics.vie3d import *; from src.correction.goal3d import *
torch.set_grad_enabled(False); sync=torch.cuda.synchronize; T0=time.time()
def array(n,rng,P=14,H=10,lam=24,types=8):
    N=n*P; chi=np.zeros((H,N,N),complex); lab=np.zeros((H,N,N),int); T=[(rng.integers(5,13),rng.integers(5,13)) for _ in range(types)]; e=rng.uniform(3,6)
    for i in range(n):
        for j in range(n):
            a,b=T[rng.integers(types)]; y=i*P+(P-a)//2; x=j*P+(P-b)//2; chi[:,y:y+a,x:x+b]=e-1; lab[:,y:y+a,x:x+b]=i*n+j+1
    return chi,lab,2*np.pi/lam
def cocg(op,B,M,steps=150,floor=1e-3):
    bn=B.norm(dim=0); W=torch.zeros_like(B); R=B.clone(); P=AP=None; h=[]
    for it in range(steps+1):
        Z=M(R); res=float((R.norm(dim=0)/bn).max()); eta=(R.T@Z).cpu(); S1=(B.T@W).cpu(); h.append((S1,(S1+(W.T@R).cpu()),eta,res))
        if res<floor: break
        if P is not None: Z=Z-P@torch.linalg.solve(D,AP.T@Z)
        P,_=torch.linalg.qr(Z); AP=op.A(P); D=P.T@AP; a=torch.linalg.solve(D,P.T@R); W=W+P@a; R=R-AP@a
    return h
rng=np.random.default_rng(1234); ker={}; D={}
for split,n,c in(("cal",4,40),("test",4,40),("n8",8,8),("n12",12,4)):
    for i in range(c):
        chi,lab,kh=array(n,rng); ker.setdefault(n,None)
        if ker[n] is None: ker[n]=kernel_octant(kh,*chi.shape)
        op=VIE3(torch.from_numpy(chi).cuda(),kh,kern=ker[n]); L=torch.from_numpy(lab).cuda().flatten()[op.cells]; t=rng.uniform(-60,60)*np.pi/180; d=np.array([[np.sin(t),0,np.cos(t)],[np.sin(t),0,-np.cos(t)]]); B=op.plane(d,np.tile([0,1,0],(2,1))); M=element_blocks(op,L)
        sync(); a=time.time(); h,_=goal_gcr(op,B,M,150,floor=1e-4); sync(); b=time.time(); g=cocg(op,B,M); sync(); e=time.time(); ref=h[-1][1]+h[-1][2]; s=float(ref.abs().max())
        E=lambda X:float((X-ref).abs().max())/s
        def tr(h): return [(E(x[0]),E(x[1]),E(x[1]+x[2]),float(x[2].abs().max()/max(float(x[1].abs().max()),1e-30)),x[3]) for x in h[1:]]
        D.setdefault(split,[]).append(dict(gcr=tr(h),cocg=tr(g),tg=(b-a)/len(h),tc=(e-b)/len(g),N=op.N)); del op,M,B
    torch.cuda.empty_cache(); print(split,n,"done %.0fs"%(time.time()-T0),flush=True)
json.dump(D,open("results/logs/dev3d_killer.json","w"))
# rule: name -> (trace, output column, indicator column)
R={"residual stop, usual output":("gcr",0,4),"goal-oriented (ours)":("gcr",2,3),"COCG, residual stop":("cocg",0,4),"COCG, eta stop":("cocg",2,3)}
for name,(t,o,i) in R.items():
    need=sorted(max([.01/max(x[i],1e-30) for x in a[t] if x[o]>.01],default=0) for a in D["cal"]); q=need[int(np.ceil(.9*41))-1]*(1+1e-9); print(f"{name:30s} q {q:.3g}",end="")
    for s in("test","n8","n12"):
        k=[next((j for j,x in enumerate(a[t]) if q*x[i]<=.01),len(a[t])-1) for a in D[s]]; tm=[(j+1)*a["tg" if t=="gcr" else "tc"]*1e3 for j,a in zip(k,D[s])]
        print(f" | {s}: steps {np.mean(k)+1:.1f} wrong {100*np.mean([a[t][j][o]>.01 for j,a in zip(k,D[s])]):.0f}% {np.median(tm):.0f} ms",end="")
    print()
for s in D: print(s,"true first <1% : GCR B'W %.1f ours %.1f | COCG B'W %.1f +eta %.1f"%tuple(np.mean([next((j+1 for j,x in enumerate(a[t]) if x[o]<.01),150) for a in D[s]]) for t,o in(("gcr",0),("gcr",2),("cocg",0),("cocg",2))))
