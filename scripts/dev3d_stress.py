"""Development stress test (layouts are not reused later): where does the reduced coupling model fail?"""
import sys,time,json; sys.path.insert(0,".")
import numpy as np,torch; from src.correction.arraymodel import *
torch.set_grad_enabled(False); sync=torch.cuda.synchronize
def pair(op,a): return op.plane([[np.sin(a),0,np.cos(a)],[np.sin(a),0,-np.cos(a)]],[[0,1,0]]*2)
CASE=dict(base=(24,14,10,8,(5,12),(5.5,5.5)),tight=(24,14,10,8,(9,13),(5.5,5.5)),eps9=(36,18,10,4,(7,14),(9,9)),eps12=(36,18,10,4,(7,14),(12,12)),eps12tight=(36,16,10,4,(9,15),(12,12)),mixed=(30,16,10,6,(6,13),(2.5,10)),lossy=(30,16,10,6,(6,13),(6-.3j,6-.3j)))
if __name__=="__main__":
    n=8; out=[]
    for name in sys.argv[1:] or CASE:
        lam,P,H,nt,(w0,w1),(e0,e1)=CASE[name]; rng=np.random.default_rng(11); kh=2*np.pi/lam; ker=kernel_octant(kh,H,n*P,n*P); pats=[box(H,P,rng.integers(w0,w1+1),rng.integers(w0,w1+1),(rng.uniform(e0.real,e1.real)+1j*np.imag(e0))-1) for _ in range(nt)]; tys=[rng.integers(nt,size=(n,n)) for _ in range(3)]; refs=[]
        for r,en in((16,0),(32,0),(64,0)):
            sync(); t=time.time(); lib=Library(pats,kh,n,r,ker,enrich=en); sync(); tl=time.time()-t; rec=[]
            for j,ty in enumerate(tys):
                L=Layout(lib,ty); B=pair(L.op,.1+.3*j)
                if len(refs)<=j: h,_=cocg(L.op,B,L.M,None,steps=500,floor=3e-5); k=next((i for i,x in enumerate(h) if x[2]<.01),500); refs.append((cocg(L.op,B,L.M,L.C,floor=3e-5)[0][-1][0],k,h[-1][2],h[-1][0]))
                ref=refs[j][0]; E=lambda X:float((X.cpu()-ref).abs().max()/ref.abs().max()); S,eta,_,_=L.one_shot(B); h,_=cocg(L.op,B,L.M,L.C); rec.append([E(S),E(S+eta),float(eta.abs().max()/S.abs().max()),len(h)-1,refs[j][1],E(refs[j][3]),L.op.N]); del L,B
            m=np.array(rec); print(f"{name:10s} r {r} enrich {en} lib {tl:4.1f}s N {m[0,6]:.0f} | S0 err max {m[:,0].max():.4f} | +eta max {m[:,1].max():.4f} | eta/err {np.round(m[:,2]/m[:,0],2)} | steps {m[:,3]} vs COCG {m[:,4]} | ref agree {m[:,5].max():.0e}",flush=True); out.append(dict(case=name,r=r,enrich=en,lib=tl,rows=rec)); del lib; torch.cuda.empty_cache()
    json.dump(out,open(f"results/logs/dev3d_stress_{'_'.join(sys.argv[1:]) or 'all'}.json","w"))
