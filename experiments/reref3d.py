"""Second reference for queries of fine3d.py whose COCG reference did not reach 1e-3: GCR (residual minimising, no breakdown) in double precision, preconditioned by C and M.
The method, its traces and the acceptance rule are unchanged; only the reference they are compared with is replaced.  python experiments/reref3d.py finetight"""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.fine3d import *; from src.physics.vie3d import VIE3
def gcr(A,B,M,X0,tol=1e-5,steps=200,keep=50):
    """if a step does not reduce the residual, the next direction is M Q_last (Arnoldi-like) instead of M R, which would repeat the same direction"""
    X=X0.to(torch.complex128); R=B-A(X); nb=B.norm(dim=0); Ps=[]; Qs=[]; k=0; last=R; ro=R.norm(dim=0); k=0
    while k<steps and float((R.norm(dim=0)/nb).max())>tol:
        P=M(last.to(torch.complex64)).to(torch.complex128); Q=A(P)
        for _ in range(2):
            for p,q in zip(Ps,Qs): a=(q.conj()*Q).sum(0); Q=Q-q*a; P=P-p*a
        n=Q.norm(dim=0); P/=n; Q/=n; a=(Q.conj()*R).sum(0); X+=P*a; R=R-Q*a; rn=R.norm(dim=0); last=torch.where(rn<.9*ro,R,Q*rn); ro=rn; Ps.append(P.to(torch.complex64)); Qs.append(Q.to(torch.complex64)); k+=1
        if len(Ps)>keep: Ps.pop(0); Qs.pop(0)
        if k%20==0: R=B-A(X); print("   gcr",k,"%.1e"%float((R.norm(dim=0)/nb).max()),flush=True)
    R=B-A(X); return X,float((R.norm(dim=0)/nb).max()),k
def main(split):
    f=RAW/f"study3d_{split}.json"; D=json.loads(f.read_text()); seed,nq,n,w=SF[split]
    for i,d in enumerate(D):
        if d["ref_res"]<1e-3: continue
        rng=np.random.default_rng([seed,i]); lam=int(rng.choice((27,30,33)))*2; ker=kernel(lam,2*H,2*n*P); p=[up(pattern(rng,H,P,w,rng.uniform(3,9)*(1-1j*rng.uniform(0,.05))-1,"box")) for _ in range(4)]; ty=rng.integers(4,size=(n,n)); lib=Library(p,2*np.pi/lam,n,32,ker,K=48,twogrid=True); L=Layout(lib,ty); B=request(L.op,rng); assert L.op.N==d["N"]
        h,_=cocg(L.op,B,L.M,L.C,floor=3e-5,steps=80); g,_=cocg(L.op,B,L.M,None,floor=1e-3,steps=250); chi=np.block([[[p[ty[a,b]]] for b in range(n)] for a in range(n)]) if 0 else np.concatenate([np.concatenate([p[ty[a,b]] for b in range(n)],2) for a in range(n)],1)
        op=VIE3(torch.from_numpy(chi).cuda(),2*np.pi/lam,torch.complex128,kern=ker); B2=B.to(torch.complex128); sm=lambda r:(lambda z:z+L.C(r-L.op.A(z)))(L.M(r)); X,res,k=gcr(op.A,B2,sm,L.C(B)); S=B2.T@X; R=B2-op.A(X); dS=float((R.T@sm(R.to(torch.complex64)).to(torch.complex128)).abs().max()/S.abs().max()); ref=S.cpu()
        d.update(first_ref_res=d["ref_res"],ref_res=res,ref_method="gcr double",ref_steps=k,ref_out_change=dS,r={"32":trace(h,ref)},cocg=trace(g,ref)); print(split,i,"residual %.1e -> %.1e in %d, output correction of reference %.1e"%(d["first_ref_res"],res,k,dS),[round(x,4) for x in d["r"]["32"][0][:3]],"last",[round(x,4) for x in d["r"]["32"][-1]],flush=True); f.write_text(json.dumps(D)); del lib,L,op,X,R,B2; torch.cuda.empty_cache()

if __name__=="__main__": [main(s) for s in sys.argv[1:]]
