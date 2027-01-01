import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np,pytest
from src.models.gsnso import RNSO; from src.baselines.models import ZOO; from src.physics.vie import *; from src.correction.galerkin import goal_galerkin,jacobi
from src.geometry.arrays import sample
D="cuda" if torch.cuda.is_available() else "cpu"
def setup(nx=128,s=0):
    chi,kh,_=sample(np.random.default_rng(s),nx=nx); return torch.from_numpy(chi)[None].to(D),torch.tensor([kh])
def test_symmetric_linear():
    chi,kh=setup(); n=RNSO(bound=3.,damp=.1).to(D); c=n.prepare(chi,kh); op=VIE(chi,kh); x=torch.randn(1,2,32,128,dtype=torch.cfloat,device=D)
    a,b=x[:,:1],x[:,1:]; f=lambda v:n.apply(v,c)
    s=bil(b,f(a)); assert abs((s-bil(a,f(b)))/s).max()<1e-3
    assert torch.allclose(f(2j*a+b),2j*f(a)+f(b),rtol=1e-3,atol=1e-4)
    m=RNSO(symmetric=False).to(D); c=m.prepare(chi,kh); s=bil(b,m.apply(a,c)); assert abs((s-bil(a,m.apply(b,c)))/s).max()>1e-2
@pytest.mark.parametrize("k",ZOO)
def test_baselines(k):
    chi,kh=setup(); n=ZOO[k]().to(D); assert n(chi,kh,VIE(chi,kh).plane([0.,1.])).shape==(1,2,32,128)
def test_second_order_and_solver():
    chi,kh=setup(); op=VIE(chi,kh,torch.complex128); b=op.plane([0.,.7,2.]); S=bil(b,solve_dense(op,b))[0]
    r=goal_galerkin(op,b,jacobi(op),1e-4); assert (r.S-S).abs().max()<3e-4*S.abs().max(); assert (r.S-r.S.T).abs().max()<1e-9*S.abs().max()
    w=solve_dense(op,b); d=torch.randn_like(w)*op.mask*w.abs().mean(); e=[]
    for t in (1e-2,1e-3): u=w+t*d; R=b-op.A(u); e.append(float((bil(b,u)+bil(u,R)-S).abs().max()))
    assert 90<e[0]/e[1]<110


def test_fast_online_path_is_identical():
    for sym, dm in ((True, 0.), (False, 0.), (True, .1)):
        torch.manual_seed(5); net = RNSO(8, 2, 32, symmetric=sym, bound=3. if dm else 0., damp=dm).to(D).eval()
        rng = np.random.default_rng(3); chi, kh, _ = sample(rng); chi = torch.from_numpy(chi)[None].to(D); kh = torch.tensor([kh])
        op = VIE(chi, kh); b = op.plane(torch.tensor([.1, 1., 2.]))
        with torch.no_grad(): a = net.apply(b, net.prepare(chi, kh)); f = net.apply_fast(b, net.prepare_fast(chi, kh))
        assert (a - f).norm() < 2e-5 * a.norm()

def test_single_precision_residual_does_not_drift():
    """Indicator, error and residual must agree at the round-off floor (guards against recursive-residual drift)."""
    for s in range(6):
        chi,kh=setup(s=s); op=VIE(chi,kh); od=VIE(chi,kh,torch.complex128); th=torch.tensor([0.,1.5,3.1,4.6]); b=op.plane(th); S=bil(od.plane(th),solve_dense(od,od.plane(th)))[0]
        r=goal_galerkin(op,b,jacobi(op),0,max_iter=60); assert (r.S-S).abs().max()<2e-3*S.abs().max(); t=(b-op.A(r.W))[0].flatten(1).norm(dim=1)/b[0].flatten(1).norm(dim=1); assert torch.allclose(t,r.res.to(t),rtol=.2,atol=1e-6)

def test_block_jacobi_is_exact_for_one_slab_and_symmetric():
    from src.correction.galerkin import block_jacobi
    chi,kh=setup(); op=VIE(chi,kh); b=op.plane(torch.tensor([.2,1.1])); w=solve_dense(op,b); assert (block_jacobi(op,128)(b)-w).norm()<1e-3*w.norm()
    M=block_jacobi(op,16); x=torch.randn(1,2,32,128,dtype=torch.cfloat,device=D)*op.mask; s=bil(x,M(x))[0]; assert abs(s[0,1]-s[1,0])<1e-3*abs(s[0,1])
