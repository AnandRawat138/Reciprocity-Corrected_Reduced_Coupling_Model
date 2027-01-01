"""Baseline field surrogates. Common interface: forward(chi (B,Ny,Nx), kh (B,), b (B,M,Ny,Nx)) -> w.
All predict E = w/chi scaled so that w = chi * net(.), masked: the same physical output scaling GSNSO gets."""
import math, torch, torch.nn as nn, torch.nn.functional as F
from src.models.gsnso import Block, Norm, geom_channels

class Field(nn.Module):
    cin=8
    def forward(s,chi,kh,b):
        B,M=b.shape[:2]; g=geom_channels(chi,kh)[:,None].expand(-1,M,-1,-1,-1)
        # incident field is evaluated on the whole box from its scatterer samples (zero outside), like GSNSO
        x=torch.cat([g,b.real[:,:,None],b.imag[:,:,None]],2).flatten(0,1).float()
        with torch.autocast('cuda',torch.bfloat16,enabled=x.is_cuda): y=s.net(x)
        y=y.unflatten(0,(B,M)).float(); return torch.complex(y[:,:,0],y[:,:,1])*chi[:,None]

class MLP(Field):
    """Pointwise MLP with Fourier-feature coordinates (no neighbourhood information)."""
    def __init__(s,w=256,d=5):
        super().__init__(); l=[nn.Conv2d(s.cin+16,w,1),nn.GELU()]
        for _ in range(d-1): l+=[nn.Conv2d(w,w,1),nn.GELU()]
        s.f=nn.Sequential(*l,nn.Conv2d(w,2,1))
    def net(s,x):
        H,W=x.shape[-2:]; y=(torch.arange(H,device=x.device)-(H-1)/2)/32; z=(torch.arange(W,device=x.device)-(W-1)/2)/32
        k=2.**torch.arange(4,device=x.device)*math.pi/4
        a=torch.cat([(k[:,None]*y)[:,:,None].expand(-1,-1,W),(k[:,None]*z)[:,None].expand(-1,H,-1)])
        return s.f(torch.cat([x,torch.cat([a.sin(),a.cos()])[None].expand(len(x),-1,-1,-1)],1))

class CNN(Field):
    """Dilated residual CNN."""
    def __init__(s,c=80):
        super().__init__(); s.f=nn.Sequential(nn.PixelUnshuffle(2),nn.Conv2d(s.cin*4,c,3,padding=1),*[Block(c,d) for d in (1,2,4,8,1,2,4,8)],Norm(c),nn.Conv2d(c,8,1),nn.PixelShuffle(2))
    def net(s,x): return s.f(x)

class UNet(Field):
    def __init__(s,c=40):
        super().__init__(); w=[c,2*c,4*c,4*c]; s.i=nn.Conv2d(s.cin,c,3,padding=1); s.e=nn.ModuleList([nn.Sequential(Block(a),Block(a)) for a in w])
        s.d=nn.ModuleList([nn.Conv2d(w[i],w[i+1],2,2) for i in range(3)]); s.u=nn.ModuleList([nn.ConvTranspose2d(w[i+1],w[i],2,2) for i in range(3)])
        s.r=nn.ModuleList([nn.Sequential(nn.Conv2d(2*w[i],w[i],1),Block(w[i])) for i in range(3)]); s.o=nn.Conv2d(c,2,1)
    def net(s,x):
        x=s.i(x); k=[]
        for i in range(3): x=s.e[i](x); k.append(x); x=s.d[i](x)
        x=s.e[3](x)
        for i in (2,1,0): x=s.r[i](torch.cat([s.u[i](x),k[i]],1))
        return s.o(x)

class Spec(nn.Module):
    def __init__(s,c,my,mx): super().__init__(); s.my,s.mx=my,mx; s.w=nn.Parameter(torch.randn(2,c,c,my,mx,2)/c)
    def forward(s,x):
        H,W=x.shape[-2:]
        with torch.autocast('cuda',enabled=False): return s.go(x.float(),H,W)
    def go(s,x,H,W):
        f=torch.fft.rfft2(x,s=(H+H//2,W+W//4)); w=torch.view_as_complex(s.w); o=torch.zeros_like(f)
        o[...,:s.my,:s.mx]=torch.einsum("bcyx,cdyx->bdyx",f[...,:s.my,:s.mx],w[0]); o[...,-s.my:,:s.mx]=torch.einsum("bcyx,cdyx->bdyx",f[...,-s.my:,:s.mx],w[1])
        return torch.fft.irfft2(o,s=(H+H//2,W+W//4))[...,:H,:W]

class FNO(Field):
    def __init__(s,c=32,my=10,mx=24,L=4):
        super().__init__(); s.i=nn.Conv2d(s.cin+2,c,1); s.s=nn.ModuleList([Spec(c,my,mx) for _ in range(L)]); s.w=nn.ModuleList([nn.Sequential(nn.Conv2d(c,c,3,padding=1)) for _ in range(L)])
        s.m=nn.ModuleList([nn.Sequential(nn.Conv2d(c,2*c,1),nn.GELU(),nn.Conv2d(2*c,c,1)) for _ in range(L)]); s.o=nn.Sequential(nn.Conv2d(c,128,1),nn.GELU(),nn.Conv2d(128,2,1))
    def net(s,x):
        H,W=x.shape[-2:]; y=((torch.arange(H,device=x.device)-(H-1)/2)/16)[None,None,:,None].expand(len(x),1,H,W); z=((torch.arange(W,device=x.device)-(W-1)/2)/64)[None,None,None].expand(len(x),1,H,W)
        x=s.i(torch.cat([x,y,z],1))
        for a,w,m in zip(s.s,s.w,s.m): x=x+m(F.gelu(a(x)+w(x)))
        return s.o(x)

class DeepONet(Field):
    """CNN branch over the full input image, coordinate trunk; tied to the training box size."""
    fixed=True
    def __init__(s,p=192,ny=32,nx=128):
        super().__init__(); c=48; s.b=nn.Sequential(nn.Conv2d(s.cin,c,4,2,1),nn.GELU(),nn.Conv2d(c,2*c,4,2,1),nn.GELU(),nn.Conv2d(2*c,2*c,4,2,1),nn.GELU(),nn.Flatten(),nn.Linear(2*c*ny*nx//64,384),nn.GELU(),nn.Linear(384,2*p))
        s.t=nn.Sequential(nn.Linear(34,256),nn.GELU(),nn.Linear(256,256),nn.GELU(),nn.Linear(256,256),nn.GELU(),nn.Linear(256,2*p)); s.p=p
    def net(s,x):
        H,W=x.shape[-2:]; y=(torch.arange(H,device=x.device)-(H-1)/2)/64; z=(torch.arange(W,device=x.device)-(W-1)/2)/64
        c=torch.stack(torch.meshgrid(y,z,indexing="ij"),-1).reshape(-1,2); k=(2.**torch.arange(8,device=x.device)*math.pi/2); a=torch.cat([c]+[f(c[:,[i]]*k) for i in (0,1) for f in (torch.sin,torch.cos)],1)
        t=s.t(a).view(-1,2,s.p); b=s.b(x).view(-1,2,s.p); return torch.einsum("bcp,ncp->bcn",b,t).reshape(-1,2,H,W)/math.sqrt(s.p)

class GNN(Field):
    """Message passing on a lattice graph of 2x2-cell patches with multi-hop edges (offsets below); edges are
    evaluated with shifts, which is an exact, memory-light form of message passing on this graph."""
    OFF=[(0,1),(1,0),(0,3),(3,0),(0,8),(0,16)]
    def __init__(s,c=48,L=5):
        super().__init__(); s.i=nn.Conv2d(s.cin*4,c,1); off=s.OFF+[(-a,-b) for a,b in s.OFF]; s.off=off
        s.e=nn.ModuleList([nn.ModuleList([nn.Conv2d(2*c+2,c,1),nn.Conv2d(c,c,1)]) for _ in range(L)]); s.v=nn.ModuleList([nn.Sequential(Norm(2*c),nn.Conv2d(2*c,2*c,1),nn.GELU(),nn.Conv2d(2*c,c,1)) for _ in range(L)])
        s.a=nn.ParameterList([nn.Parameter(torch.randn(len(off),c)*.1+.3) for _ in range(L)]); s.o=nn.Conv2d(c,8,1)
    @staticmethod
    def shift(x,o):
        H,W=x.shape[-2:]; p=16; return F.pad(x,(p,p,p,p))[...,p+o[0]:p+o[0]+H,p+o[1]:p+o[1]+W]
    def net(s,x):
        h=s.i(F.pixel_unshuffle(x,2))
        for e,v,a in zip(s.e,s.v,s.a):
            W=e[0].weight; c=h.shape[1]; hi=F.conv2d(h,W[:,:c]); hj=F.conv2d(h,W[:,c:2*c]); m=0
            for k,o in enumerate(s.off):
                g=(W[:,2*c]*o[0]/4+W[:,2*c+1]*o[1]/4).view(1,-1,1,1)
                m=m+a[k].view(1,-1,1,1)*e[1](F.gelu(hi+s.shift(hj,o)+g+e[0].bias.view(1,-1,1,1)))
            h=h+v(torch.cat([h,m],1))
        return F.pixel_shuffle(s.o(h),2)

ZOO=dict(mlp=MLP,cnn=CNN,unet=UNet,fno=FNO,deeponet=DeepONet,gnn=GNN)
