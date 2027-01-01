"""Development go/no-go 2: coupling table over (type, type, lattice lag), built once per element library and frequency; then complete per-layout cost."""
import sys,time,json; sys.path.insert(0,".")
src=open("scripts/dev3d_coupling.py",encoding="utf8").read(); exec(src[:src.index("rng=np.random.default_rng(77)")])
P,H,LAM=14,10,24
def layout(n,T,e,rng):
    N=n*P; chi=np.zeros((H,N,N),complex); lab=np.zeros((H,N,N),int); ty=rng.integers(len(T),size=(n,n))
    for i in range(n):
        for j in range(n): a,b=T[ty[i,j]]; y=i*P+(P-a)//2; x=j*P+(P-b)//2; chi[:,y:y+a,x:x+b]=e-1; lab[:,y:y+a,x:x+b]=i*n+j+1
    return chi,lab,ty
class Library:
    def __init__(s,T,e,n,r,ker):
        s.r,s.n=r,n; s.V=[]; s.inv=[]; kh=2*np.pi/LAM; nl=len(T); hat=None; F=[]
        for a,b in T:
            c=np.zeros((H,P,P),complex); y,x=(P-a)//2,(P-b)//2; c[:,y:y+a,x:x+b]=e-1; o=VIE3(torch.from_numpy(c).cuda(),kh,kern=ker[:,:,:P,:P]); i,v=modes(o,torch.ones(len(o.cells),dtype=torch.long,device="cuda"),r); I=torch.linalg.inv(o.dense()); s.V.append(v[0]); s.inv.append((I+I.T)/2); F.append((o.full(v[0]),o.inv[0]))
        big=VIE3(torch.ones((H,n*P,n*P),dtype=torch.complex64).cuda(),kh,kern=ker); s.hat=big.hat; G=torch.cat([f[0] for f in F]); s.tab=torch.empty(nl*r,nl*r,2*n,2*n,dtype=torch.complex64,device="cuda")
        for q in range(nl*r):
            h=torch.fft.fftn(G[q],s=big.size,dim=(1,2,3)); y=torch.stack([s.hat[a]*h[0]+s.hat[b]*h[1]+s.hat[d]*h[2] for a,b,d in IDX]); y=torch.fft.ifftn(y,dim=(1,2,3))[:,:H].reshape(3,H,2*n,P,2*n,P); s.tab[:,q]=-torch.einsum("gczyx,czuyvx->guv",G,y)
        for t,(f,iv) in enumerate(F): k=slice(t*r,(t+1)*r); s.tab[k,k,0,0]+=iv*(s.V[t].T@s.V[t])
        s.tab=s.tab.reshape(nl,r,nl,r,2*n,2*n).permute(0,2,4,5,1,3).contiguous()
class Fast(Coarse):
    """second level of one layout: table look-up and one symmetric factorisation"""
    def __init__(s,op,L,ty,lib):
        n,r=lib.n,lib.r; s.r=r; s.N=op.N; nc=len(op.cells); t=torch.from_numpy(ty.ravel()).cuda(); k=torch.arange(n*n,device="cuda"); y,x=k//n,k%n; E=lib.tab[t[:,None],t[None],(y[:,None]-y)%(2*n),(x[:,None]-x)%(2*n)]; s.E=E.permute(0,2,1,3).reshape(n*n*r,n*n*r); s.lu=torch.linalg.lu_factor(s.E)
        o=torch.argsort(L,stable=True); cnt=torch.bincount(L)[1:].tolist(); s.g=[]; ids=torch.split(o,cnt); s.nc=nc
        for q in range(len(lib.V)):
            e=(t==q).nonzero()[:,0]
            if len(e): I=torch.stack([ids[i] for i in e.tolist()]); s.g.append((e,torch.cat([I,I+nc,I+2*nc],1),lib.V[q],lib.inv[q]))
    def C(s,y):
        m=y.shape[1]; c=torch.empty(len(s.E)//s.r,s.r,m,dtype=y.dtype,device=y.device)
        for e,I,V,_ in s.g: c[e]=torch.einsum("ab,eam->ebm",V,y[I])
        c=torch.linalg.lu_solve(*s.lu,c.reshape(-1,m)).reshape(c.shape); o=torch.empty_like(y)
        for e,I,V,_ in s.g: o[I]=torch.einsum("ab,ebm->eam",V,c[e])
        return o
    def M(s,y):
        o=torch.empty_like(y)
        for e,I,_,W in s.g: o[I]=torch.einsum("ab,ebm->eam",W,y[I])
        return o
if __name__=="__main__":
    rng=np.random.default_rng(5); out=[]
    for n,nlay in((8,6),(12,6),(16,3)):
        t=time.time(); ker=kernel_octant(2*np.pi/LAM,H,n*P,n*P); tk=time.time()-t; T=[(rng.integers(5,13),rng.integers(5,13)) for _ in range(8)]; e=rng.uniform(4,6); L0=[layout(n,T,e,rng) for _ in range(nlay)]; print(f"n {n} eps {e:.1f} kernel {tk:.1f}s (both methods)",flush=True)
        for r in(16,32) if n<16 else (16,):
            sync(); t=time.time(); lib=Library(T,e,n,r,ker); sync(); tl=time.time()-t; rec=[]
            for j,(chi,lab,ty) in enumerate(L0):
                op=VIE3(torch.from_numpy(chi).cuda(),2*np.pi/LAM,kern=ker); L=torch.from_numpy(lab).cuda().flatten()[op.cells]; a=.1+.15*j; B=op.plane([[np.sin(a),0,np.cos(a)],[np.sin(a),0,-np.cos(a)]],[[0,1,0]]*2)
                sync(); t=time.time(); Co=Fast(op,L,ty,lib); sync(); ts=time.time()-t
                if j==0: x=Co.C(B); print("     Galerkin check |V^T(B-A C B)|/|V^T B| %.1e"%float((Co.C(B-op.A(x))).norm()/x.norm()))
                # one-shot answer: Galerkin output plus indicator, one product with A
                sync(); t=time.time(); W=Co.C(B); R=B-op.A(W); eta=R.T@Co.M(R); S0=B.T@W; sync(); t0=time.time()-t
                h1=run(op,B,Co.M,Co,floor=.01); sync(); t=time.time(); h1=run(op,B,Co.M,Co,floor=.01); sync(); t1=time.time()-t; t=time.time(); h2=run(op,B,Co.M,None,floor=.01,steps=300); sync(); t2=time.time()-t; ref=run(op,B,Co.M,Co,floor=3e-5)[-1][0].cuda(); E=lambda X:float((X.cuda()-ref).abs().max()/ref.abs().max())
                rec.append([op.N,ts,t0,E(S0),E(S0+eta),float(eta.abs().max()/S0.abs().max()),t1,len(h1)-1,E(h1[-1][0]),t2,len(h2)-1,E(h2[-1][0])]); del op,Co,W,R
            m=np.median(np.array(rec),0); out.append(dict(n=n,r=r,library_s=tl,rows=rec)); print(f"   r {r} library {tl:.1f}s table {lib.tab.numel()*8/1e6:.0f}MB | N {m[0]:.0f} | layout setup {m[1]*1e3:.0f}ms | one-shot {m[2]*1e3:.0f}ms error {m[3]:.3f} with eta {m[4]:.4f} (eta {m[5]:.3f}) | to residual 1%: two-level {m[7]:.0f} steps {m[6]*1e3:.0f}ms err {m[8]:.4f}; COCG {m[10]:.0f} steps {m[9]*1e3:.0f}ms err {m[11]:.4f} | TOTAL per layout {1e3*(m[1]+m[6]):.0f} vs {1e3*m[9]:.0f} ms, max one-shot err {max(x[4] for x in rec):.3f}",flush=True); del lib; torch.cuda.empty_cache()
    json.dump(out,open("results/logs/dev3d_table.json","w"))
