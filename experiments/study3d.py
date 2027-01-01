"""Held-out study of the reduced coupling model in 3-D. One query = new library + new layout + random incidence, observation and polarisations.
FROZEN before any held-out query was generated: r = 32, operator M = exact element inverses, output S_W + eta, acceptance q (|eta| + kappa |S|) <= tau |S|
with q from the 60 calibration queries (alpha = 0.1, kappa = 1e-4), block COCG continuation. python experiments/study3d.py split [split ...]"""
import sys,time,json; from pathlib import Path; ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np,torch; from src.correction.arraymodel import *
torch.set_grad_enabled(False); sync=torch.cuda.synchronize; RAW=ROOT/"results/raw"; KC=ROOT/"data/processed/kern3d"; KC.mkdir(parents=True,exist_ok=True)
# seed, queries, side n, period P, height H, types, widths, eps range, max loss tangent, wavelengths in cells, shapes
S=dict(cal=(31001,60,8,16,10,6,(5,13),(3,9),.05,(27,30,33),"box"),test=(32001,60,8,16,10,6,(5,13),(3,9),.05,(27,30,33),"box"),shapes=(33001,24,8,16,10,6,(7,13),(3,9),.05,(27,30,33),"free"),
 tight=(34001,24,8,16,10,6,(12,15),(3,9),.05,(27,30,33),"box"),eps12=(35001,24,8,16,10,6,(5,13),(9,12),0,(36,),"box"),size16=(36001,16,16,16,10,6,(5,13),(3,9),.05,(27,30,33),"box"),freq=(37001,24,8,16,10,6,(5,13),(3,9),.05,(21,),"box"))
def kernel(lam,H,N):
    f=KC/f"{lam}_{H}_{N}.npy"
    if not f.exists(): np.save(f,kernel_octant(2*np.pi/lam,H,N,N))
    return np.load(f)
def pattern(rng,H,P,w,chi,kind):
    a,b=rng.integers(w[0],w[1]+1,2)
    if kind=="box": return box(H,P,a,b,chi)
    y,x=np.meshgrid(np.arange(P)-(P-1)/2,np.arange(P)-(P-1)/2,indexing="ij"); u=rng.integers(5); r2=(2*y/a)**2+(2*x/b)**2
    m=[r2<=1,(r2<=1)&(r2>.2),(abs(y)<a/6)&(abs(x)<b/2)|(abs(x)<b/6)&(abs(y)<a/2),(abs(y)<a/2)&(abs(x)<b/2)&~((y>0)&(x>0)),(abs(y)<a/2)&(abs(x)<b/2)&~((abs(x)<b/6)&(y>-a/6))][u]; c=np.zeros((H,P,P),complex); c[:,m]=chi; return c
def request(op,rng,m=2):
    """columns: excitation first, then observation directions (plane waves b_o with d = -o); generic directions and polarisations"""
    d=[];e=[]
    for i in range(m):
        t=np.arccos(rng.uniform(.5,1)); t=t if i%2==0 else rng.choice([t,np.pi-t]); f=rng.uniform(0,2*np.pi); k=np.array([np.sin(t)*np.cos(f),np.sin(t)*np.sin(f),np.cos(t)]); a=np.array([np.cos(t)*np.cos(f),np.cos(t)*np.sin(f),-np.sin(t)]); b=np.array([-np.sin(f),np.cos(f),0]); g=rng.uniform(0,np.pi); d.append(k); e.append(np.cos(g)*a+np.sin(g)*b)
    return op.plane(d,e)
def trace(h,ref):
    s=float(ref.abs().max()); f=lambda X:float((X-ref).abs().max())/s; return [[f(a),f(a+b),float(b.abs().max()/max(float((a+b).abs().max()),1e-30)),c] for a,b,c in h]
def query(split,i):
    seed,_,n,P,H,nt,w,e,lt,lams,kind=S[split]; rng=np.random.default_rng([seed,i]); lam=int(rng.choice(lams)); ker=kernel(lam,H,n*P); pats=[pattern(rng,H,P,w,rng.uniform(*e)*(1-1j*rng.uniform(0,lt)) -1,kind) for _ in range(nt)]; ty=rng.integers(nt,size=(n,n)); return lam,ker,pats,ty,rng
def run(split):
    out=[]; t00=time.time()
    for i in range(S[split][1]):
        lam,ker,pats,ty,rng=query(split,i); n=len(ty); sync(); t=time.time(); lib=Library(pats,2*np.pi/lam,n,64 if n<=8 else 32,ker); sync(); tl=time.time()-t; q=dict(lam=lam,lib_s=tl,r={})
        for r in((32,8,16,64) if n<=8 else (32,16)):
            l=lib.sub(r); L=Layout(l,ty)
            if r==32: B=request(L.op,rng); h,_=cocg(L.op,B,L.M,L.C,floor=3e-5,steps=60); ref=h[-1][0]; q.update(N=L.op.N,ref_res=h[-1][2])
            else: h,_=cocg(L.op,B,L.M,L.C,floor=1e-3,steps=60)
            q["r"][r]=trace(h,ref)
            if r==32: h,_=cocg(L.op,B,L.M,None,floor=1e-3,steps=400); q["cocg"]=trace(h,ref); q["isolated"]=trace([(B.T@L.M(B)).cpu()[None].expand(3,-1,-1).clone()[:3].unbind(0)[:2]+(1.,)],ref)[0][0]
            del L
        out.append(q); del lib; torch.cuda.empty_cache()
        if i%10==9: print(split,i+1,"%.0fs"%(time.time()-t00),flush=True)
    (RAW/f"study3d_{split}.json").write_text(json.dumps(out)); print(split,"saved",flush=True)
if __name__=="__main__":
    for s in sys.argv[1:]: run(s)
