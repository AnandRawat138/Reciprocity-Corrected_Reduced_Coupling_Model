import numpy as np, torch
from src.physics.vie3d import *
from src.physics.vie3d import _kern
D="cuda" if torch.cuda.is_available() else "cpu"
def test_newell_self_term_and_trace():
    N=newell(*[np.array([0.,1.,2.])]+[np.array([0.,0.,1.])]*2); assert abs(N[0,0]-1/3)<1e-10 and abs(N[:3].sum(0)-[1,0,0]).max()<1e-9
def test_near_and_far_rules_agree():
    a=kernel_octant(.3,6,6,6,near=3); b=kernel_octant(.3,6,6,6,near=5); assert abs(a-b).max()<2e-5*abs(b[:,4:]).max()+1e-7
def test_dense_equals_fft_symmetric_and_optical_theorem():
    rng=np.random.default_rng(0); chi=torch.from_numpy((rng.random((5,6,7))>.4)*3.+0j).to(D); op=VIE3(chi,.5,torch.complex128); x=torch.randn(op.N,2,dtype=torch.complex128,device=D); A=op.dense()
    assert (A@x-op.A(x)).norm()<1e-10*x.norm() and (A-A.T).norm()<1e-12*A.norm()
    b=op.plane([[0,0,1]],[[1,0,0]]); p=torch.linalg.solve(A,b); ext=-float((b.conj()*p).sum().imag)*.5; t,w=np.polynomial.legendre.leggauss(16); sca=0   # extinguished = radiated power
    for c,wc in zip(t,w):
        for f in np.arange(32)*2*np.pi/32:
            s=np.sqrt(1-c*c); d=[s*np.cos(f),s*np.sin(f),c]; e=[[c*np.cos(f),c*np.sin(f),-s],[-np.sin(f),np.cos(f),0]]; g=op.plane([d,d],e).conj().T@p; sca+=wc*2*np.pi/32*float((g.abs()**2).sum())
    assert abs(sca*.5**3/(32*np.pi**2)-ext)<2e-3*abs(ext)
