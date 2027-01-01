"""Measured memory of the proposed method. One fresh process per case, same seeds, libraries and layouts as timing3d.py / timing_ext3d.py, so each row belongs to the same row of the timing tables.
GPU: peak of memory allocated by PyTorch (tensors) for library and online phase, and peak reserved by its allocator. RAM: peak working set of the process (Windows), with the value after start of Python, PyTorch and CUDA listed separately.
Storage: bytes of the tensors kept between layouts. MB = 1e6 bytes.  python experiments/memory3d.py run | one KIND N"""
import sys,json,subprocess; from pathlib import Path; R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R))
CASES=[("free",n) for n in(4,8,12,16,20,24)]+[("fine",n) for n in(4,8,10)]+[("sub",n) for n in(4,8,16)]
def size(o,skip=(),seen=None):
    """bytes of all distinct GPU tensors reachable from o"""
    import torch; seen=set() if seen is None else seen
    if isinstance(o,torch.Tensor):
        p=o.untyped_storage(); k=p.data_ptr()
        if not o.is_cuda or k in seen or k in skip: return 0
        seen.add(k); return p.nbytes()
    if id(o) in seen: return 0
    seen.add(id(o))
    if isinstance(o,dict): return sum(size(v,skip,seen) for v in o.values())
    if isinstance(o,(list,tuple)): return sum(size(v,skip,seen) for v in o)
    return size(vars(o),skip,seen) if hasattr(o,"__dict__") and type(o).__module__.startswith("src.") else 0
def one(kind,n):
    import time,psutil,torch; from experiments.study3d import np,pattern,request,kernel,Library,Layout,cocg; from experiments.analyse3d import calib,KAPPA,load,qt,score; from experiments.substrate3d import refl; from src.physics.halfspace import waves
    sync=torch.cuda.synchronize; torch.zeros(1).cuda(); sync(); P=psutil.Process(); wset=lambda:P.memory_info().peak_wset; base=wset(); cu=torch.cuda; f=2 if kind=="fine" else 1; lam=30*f; kh=2*np.pi/lam; Q=calib(); r=32 if kind!="free" or n<=16 else 16; q=Q[f"q{r}"]
    if f==2: q=max(1.,qt([score(c["r"]["32"],1,2) for c in load("finecal")]))
    rng=np.random.default_rng([dict(free=41001,fine=44101,sub=54101)[kind],n]); p=[pattern(rng,10,16,(5,13),rng.uniform(3,9)*(1-1j*rng.uniform(0,.05))-1,"box") for _ in range(6)]; p=[np.kron(c,np.ones((f,)*3)) for c in p]; ker=kernel(lam,10*f*(2 if kind=="sub" else 1),n*16*f)[:,:10*f]; kw=dict(fine=dict(K=48,twogrid=True),sub=dict(refl=refl(lam,4.,10,n*16)) if kind=="sub" else {},free={})[kind]
    cu.empty_cache(); cu.reset_peak_memory_stats(); lib=Library(p,kh,n,r,ker,**kw); sync(); gl,rl,rv=cu.max_memory_allocated(),wset(),cu.max_memory_reserved(); cu.empty_cache(); table=size(lib.tab); modes=size(lib.V); inv=size(lib.inv); kern=sum(t.untyped_storage().nbytes() for t in [lib.hat,lib.big.hatr] if t is not None); held=cu.memory_allocated(); T=[]; st=[]; go=gc=0
    for l in range(6):
        ty=rng.integers(6,size=(n,n)); cu.reset_peak_memory_stats(); L=Layout(lib,ty,coarse=False); B=request(L.op,rng) if kind!="sub" else L.op.waves([waves(4.,kh,s,np.arccos(rng.uniform(.5,1)),rng.uniform(0,2*np.pi),rng.choice(["s","p"])) for s in("above",rng.choice(["above","below"]))]); t4=torch.from_numpy(ty.ravel()).cuda(); sync(); t=time.perf_counter(); L.factor(t4); h,_=cocg(L.op,B,L.M,L.C,floor=3e-5,stop=lambda k,S,e,res:q*(float(e.abs().max())/float((S+e).abs().max())+KAPPA)<=.01); sync(); dt=time.perf_counter()-t; go=max(go,cu.max_memory_allocated()); rv=max(rv,cu.max_memory_reserved()); E=L.lu[0].untyped_storage().nbytes()
        if l: T.append(dt); st.append(len(h)-1); N=L.op.N; Ns=(Ns if l>1 else [])+[N]
        del L.lu; cu.reset_peak_memory_stats(); cocg(L.op,B,L.M,None,floor=3e-5,steps=5); gc=max(gc,cu.max_memory_allocated()); del L,B
    o=dict(kind=kind,n=n,r=r,N=float(np.median(Ns)),gpu_library=gl,gpu_online=go,gpu_cocg=gc,gpu_reserved=rv,gpu_held=held,ram_base=base,ram_library=rl,ram_peak=wset(),inverses=inv,modes=modes,table=table,kernel=kern,reduced=E,online_s=float(np.median(T)),steps=float(np.median(st)))
    (R/f"results/raw/_mem_{kind}{n}.json").write_text(json.dumps(o)); print({k:(round(v/1e6,1) if isinstance(v,int) and v>1e4 else v) for k,v in o.items()},flush=True)
if __name__=="__main__":
    if sys.argv[1]=="one": one(sys.argv[2],int(sys.argv[3]))
    else:
        for k,n in CASES:
            rc=subprocess.run([sys.executable,__file__,"one",k,str(n)],cwd=R).returncode; assert rc==0,(k,n)
        F=[R/f"results/raw/_mem_{k}{n}.json" for k,n in CASES]; (R/"results/raw/memory3d.json").write_text(json.dumps([json.loads(f.read_text()) for f in F],indent=1)); [f.unlink() for f in F]; print("MEMORY COMPLETE",flush=True)
