import numpy as np, torch
from src.physics.vie3d import *; from src.physics.halfspace import *; from src.physics.halfspace import _gl
D="cuda" if torch.cuda.is_available() else "cpu"; C=torch.complex128; rng=np.random.default_rng(0); CHI=(rng.random((4,5,6))>.3)*(2.5+0j); KH=.35
def make(es): R,k=reflected_kernel(KH,es,4,5,6); return VIE3(torch.from_numpy(CHI).to(D),KH,C,kern=k[:,:4],refl=R)
def test_fft_dense_symmetry():
    op=make(3.2-.1j); A=op.dense(); x=torch.randn(op.N,2,dtype=C,device=D); assert (A@x-op.A(x)).norm()<1e-10*x.norm() and (A-A.T).norm()<1e-12*A.norm()
def test_conductor_limit_equals_image_problem():
    op=make(-1j*1e14); free=VIE3(torch.from_numpy(np.concatenate([CHI[::-1],CHI])).to(D),KH,C); w=waves(-1j*1e14,KH,"above",.5,.7,"p"); b=op.waves([w]); p=torch.linalg.solve(op.dense(),b); up=op.full(p)[0]; im=up.flip(1)*torch.tensor([-1,-1,1],device=D)[:,None,None,None]; q=free.pick(torch.cat([im,up],1)[None]); r=free.A(q)
    got=free.full(r)[0][:,4:]; want=op.full(b)[0]; assert (got-want).norm()<1e-6*want.norm()
def test_vanishing_substrate_and_quadrature():
    """reflection vanishes with the contrast; grazing waves (kz ~ sqrt(es-1)) make the decay of order sqrt(es-1), not linear"""
    a,b=(abs(reflected_kernel(KH,1+e,4,5,6)[0]).max() for e in(1e-4,1e-6)); assert b<a/9 and a<1e-3
    from src.physics.halfspace import _sommerfeld; r=np.array([.3,2.,7.]); Z=np.array([1.,2.,5.]); u,v=_sommerfeld(KH,3.2,r,Z,400.),_sommerfeld(KH,3.2,r,Z,1500.); assert abs(u-v).max()<2e-3*KH**2
def test_energy_balance():
    """-Im p^H K p (work done by the currents) equals the power radiated into air and substrate, for any p and lossless media"""
    for es in(2.1,6.0):
        op=make(es); x=torch.randn(op.N,1,dtype=C,device=D); work=-float((x.conj()*op.K(x)).sum().imag); P=0
        for side,n in(("above",1.),("below",np.sqrt(es))):
            tc=np.arcsin(1/np.sqrt(es)); iv=[(0,np.pi/2)] if side=="above" else [(0,tc),(tc,np.pi/2)]
            for lo,hi in iv:
                u,w=_gl(0,np.pi/2,20); th=lo+(hi-lo)*np.sin(u)**2; w=w*(hi-lo)*2*np.sin(u)*np.cos(u)
                for t,wt in zip(th,w):
                    F=op.waves([waves(es,KH,side,t,f,q) for f in np.arange(16)*np.pi/8 for q in "sp"]).T@x; P+=wt*np.sin(t)*np.pi/8*float((F.abs()**2).sum())*n
        assert abs(P*KH**3/(16*np.pi**2)/work-1)<2e-3,(es,P*KH**3/(16*np.pi**2),work)
def test_reduced_model_identities_on_substrate():
    from src.correction.arraymodel import box,Library,Layout; es=4-.1j; n=3; R,k=reflected_kernel(KH,es,4,7*n,7*n)
    lib=Library([box(4,7,3,5,3.-.2j),box(4,7,5,4,5.)],KH,n,6,k[:,:4],refl=R,dev=D,dtype=C); ty=rng.integers(2,size=(n,n)); L=Layout(lib,ty); B=L.op.waves([waves(es,KH,"above",.5,.3,"p"),waves(es,KH,"below",.3,1.,"s")]); A=L.op.dense(); S=B.T@torch.linalg.solve(A,B); S0,eta,W,Q=L.one_shot(B); M=torch.stack([L.M(c[:,None])[:,0] for c in torch.eye(L.op.N,dtype=C,device=D)],1); O=A-torch.linalg.inv(M)
    assert L.C(Q).norm()<1e-9*W.norm() and (S-S0-Q.T@torch.linalg.solve(A,Q)).abs().max()<1e-9*S.abs().max() and (S-S0-eta+Q.T@M@O@torch.linalg.solve(A,Q)).abs().max()<1e-9*S.abs().max()
