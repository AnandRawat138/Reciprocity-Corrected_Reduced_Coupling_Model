"""Random finite-aperture dielectric metasurface cross-sections on a uniform cell grid.
Training families: rect, disk, ellipse, ring.  Held-out families: cross, ell, cring, blob."""
import numpy as np
TRAIN_SHAPES=("rect","disk","ellipse","ring"); OOD_SHAPES=("cross","ell","cring","blob")

def element(shape,w,h,rng):
    """Boolean (h,w) mask."""
    y=(np.arange(h)-(h-1)/2)[:,None]/(h/2); x=(np.arange(w)-(w-1)/2)[None]/(w/2); r=np.hypot(x,y)
    if shape=="rect": return np.ones((h,w),bool)
    if shape=="disk":
        d=min(w,h); m=np.zeros((h,w),bool); s=element("ellipse",d,d,rng); m[(h-d)//2:(h-d)//2+d,(w-d)//2:(w-d)//2+d]=s; return m
    if shape=="ellipse": return r<=1
    if shape=="ring": return (r<=1)&(r>=rng.uniform(.35,.6))
    if shape=="cross": t=rng.uniform(.25,.45); return np.broadcast_to(np.abs(x)<=t,(h,w))|np.broadcast_to(np.abs(y)<=t,(h,w))
    if shape=="ell": t=rng.uniform(-.3,.1); return np.broadcast_to(x<=t,(h,w))|np.broadcast_to(y>=-t,(h,w))
    if shape=="cring": return (r<=1)&(r>=.45)&~((np.abs(x)<.35)&(y>0))
    if shape=="blob":
        th=np.arctan2(y,x); a=rng.normal(size=4)*.12; p=rng.uniform(0,6.28,4)
        return r<=.8+sum(a[i]*np.cos((i+2)*th+p[i]) for i in range(4))
    raise ValueError(shape)

def sample(rng,ny=32,nx=128,shapes=TRAIN_SHAPES,eps=(4.,12.),fr=(.8,1.2),kh0=2*np.pi/32):
    """-> chi (ny,nx) complex64, kh, metadata"""
    chi=np.zeros((ny,nx),np.complex64); P=int(rng.integers(9,19)); fill=rng.uniform(.6,1.); n=max(2,int(fill*nx)//P)
    e=rng.uniform(*eps); tand=rng.choice([0,rng.uniform(0,.05)]); c=(e*(1-1j*tand))-1
    H=int(rng.integers(8,25)); sub=int(rng.integers(0,4)) if H<24 else 0; esub=rng.uniform(2,min(4,eps[1])) ; x0=(nx-n*P)//2; y0=(ny-H-sub)//2
    mode=rng.choice(["uniform","graded","random"]); shape=rng.choice(shapes); mixed=rng.random()<.5
    for i in range(n):
        t={"uniform":.5,"graded":(i%6)/5,"random":rng.random()}[mode]
        w=int(round((.35+.6*t)*(P-1))); w=max(4,min(P-1,w)); s=rng.choice(shapes) if mixed else shape
        m=element(s,w,H,rng); xs=x0+i*P+(P-w)//2; chi[y0+sub:y0+sub+H,xs:xs+w][m]=c
    if sub: chi[y0:y0+sub,x0:x0+n*P]=esub-1
    f=rng.uniform(*fr)
    return chi,kh0*f,dict(P=P,n=n,eps=float(e),tand=float(tand),H=H,sub=sub,mode=str(mode),shape="mixed" if mixed else str(shape),f=float(f))
