"""Development go/no-go: compact coupling model (r response modes per distinct element, reduced symmetric array matrix) as second level of block COCG.
Baseline: block COCG with exact element blocks. Setup time is reported separately and is NOT hidden; the reduced matrix is formed by brute force here."""
import sys,time,json; sys.path.insert(0,".")
src=open("scripts/dev3d_killer.py",encoding="utf8").read(); exec(src[:src.index("def cocg(")])
def modes(op,L,r,nf=160,seed=0):
    """element-local basis V: leading responses of each distinct element to propagating and evanescent plane waves (k-vectors with d.d = 1)"""
    g=torch.Generator().manual_seed(seed); d=torch.randn(nf,3,generator=g,dtype=torch.float64); d/=d.norm(dim=1,keepdim=True); v=torch.linalg.cross(d,torch.randn(nf,3,generator=g,dtype=torch.float64)); v/=v.norm(dim=1,keepdim=True); s=torch.rand(nf,generator=g,dtype=torch.float64)[:,None]*1.2; s[:nf//3]=0
    D=torch.complex(d*torch.cosh(s),v*torch.sinh(s)).cuda(); p=torch.linalg.cross(D,torch.randn(nf,3,generator=g,dtype=torch.float64).cuda()+0j); nz,ny,nx=op.n; c=op.cells; X=torch.stack([c%nx,c//nx%ny,c//(ny*nx)],1); nc=len(c); lib={}; idx=[]; val=[]
    for l in L.unique().tolist():
        s=(L==l).nonzero()[:,0]; x=X[s]-X[s].min(0).values; key=x.cpu().numpy().tobytes()
        if key not in lib:
            y=x.double(); y=y-y.mean(0); ph=torch.exp(-1j*op.kh*((y+0j)@D.T)); F=torch.cat([ph*p[:,a] for a in range(3)]); F=F/F.norm(dim=0); Y=torch.linalg.solve(op.dense(s).to(torch.complex128),F); lib[key]=torch.linalg.svd(Y,full_matrices=False)[0][:,:r].to(op.dtype)
        idx.append(torch.cat([s,s+nc,s+2*nc])); val.append(lib[key])
    return idx,val
class Coarse:
    def __init__(s,op,L,r):
        s.idx,s.val=modes(op,L,r); s.r=r; s.N=op.N; n=len(s.idx)*r; E=torch.empty(n,n,dtype=op.dtype,device="cuda")
        for e,(i,v) in enumerate(zip(s.idx,s.val)):
            for a in range(0,r,4):
                x=torch.zeros(op.N,min(4,r-a),dtype=op.dtype,device="cuda"); x[i]=v[:,a:a+4]; E[:,e*r+a:e*r+a+x.shape[1]]=s.T(op.A(x))
        s.sym=float((E-E.T).norm()/E.norm()); E=(E+E.T)/2; s.Ei=torch.linalg.inv(E.to(torch.complex128)).to(op.dtype)
    def T(s,y): return torch.cat([v.T@y[i] for i,v in zip(s.idx,s.val)])
    def V(s,c,m):
        o=torch.zeros(s.N,m,dtype=c.dtype,device=c.device)
        for e,(i,v) in enumerate(zip(s.idx,s.val)): o[i]=v@c[e*s.r:(e+1)*s.r]
        return o
    def C(s,y): return s.V(s.Ei@s.T(y),y.shape[1])
def run(op,B,M,Co,steps=120,floor=1e-4):
    """deflated block COCG: start W0 = C B, directions (I - C A) M R; without Co plain block COCG"""
    W=Co.C(B) if Co else torch.zeros_like(B); R=B-op.A(W) if Co else B.clone(); bn=B.norm(dim=0); P=None; h=[]
    for it in range(steps+1):
        S1=B.T@W; h.append((S1.cpu(),float((R.norm(dim=0)/bn).max())))
        if h[-1][1]<floor: break
        Z=M(R)
        if Co: Z=Z-Co.C(op.A(Z))
        if P is not None: Z=Z-P@torch.linalg.solve(D,AP.T@Z)
        P=torch.linalg.qr(Z)[0]; AP=op.A(P); D=P.T@AP; a=torch.linalg.solve(D,P.T@R); W=W+P@a; R=R-AP@a
    return h
rng=np.random.default_rng(77); out=[]
for n,c in((4,2),(8,2),(12,1)):
    for _ in range(c):
        chi,lab,kh=array(n,rng); op=VIE3(torch.from_numpy(chi).cuda(),kh); L=torch.from_numpy(lab).cuda().flatten()[op.cells]; t=.4; B=op.plane([[np.sin(t),0,np.cos(t)],[np.sin(t),0,-np.cos(t)]],[[0,1,0]]*2); M=element_blocks(op,L); ref=run(op,B,M,None,floor=2e-5)[-1][0]; s=ref.abs().max(); print(f"n {n} N {op.N} eps {chi.real.max()+1:.1f}",flush=True)
        for r in(0,8,16,32):
            sync(); a=time.time(); Co=Coarse(op,L,r) if r else None; sync(); ts=time.time()-a; op.matvecs=0; a=time.time(); h=run(op,B,M,Co); sync(); tt=(time.time()-a)/len(h); E=[float((x[0]-ref).abs().max()/s) for x in h]; f=lambda v,tol:next((j for j,x in enumerate(v) if x<tol),999)
            out.append(dict(n=n,N=op.N,r=r,setup=ts,step_ms=tt*1e3,e0=E[0],k1=f(E,.01),k01=f(E,.001),res1=f([x[1] for x in h],.01))); print(f"   r {r:2d} setup {ts:5.1f}s step {tt*1e3:4.0f}ms | start error {E[0]:.3f} | steps to 1% {out[-1]['k1']}, 0.1% {out[-1]['k01']}, residual 1% {out[-1]['res1']} | online ms to residual 1%: {(out[-1]['res1']+1)*tt*1e3:.0f}",flush=True); del Co
        del op,M,B; torch.cuda.empty_cache()
json.dump(out,open("results/logs/dev3d_coupling.json","w"))
