"""Independent openEMS validation. Parent launches one subprocess per case (stdout kept as solver log); resumable.
Case geometries use seed 777001, never used for training, model selection or calibration."""
import json,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R)); O=R/"simulations/openems/cases"; O.mkdir(parents=True,exist_ok=True)
from src.geometry.arrays import *
def cases():
    rng=np.random.default_rng(777001); C=[]
    for i in range(14):
        ood=i>=9; chi,kh,m=sample(rng,shapes=OOD_SHAPES if ood else TRAIN_SHAPES); th=float(rng.uniform(0,2*np.pi)); C.append((f"{'geom' if ood else 'id'}{i:02d}",chi,kh,th,m,(1.,)))
    for i in range(3):   # lossless wideband sweeps
        chi,kh,m=sample(rng,fr=(1.,1.)); C.append((f"sweep{i}",chi.real.astype(np.complex64),2*np.pi/32,float(-np.pi/2),m,tuple(np.linspace(.8,1.2,41))))
    return C
def one(name,ref):
    from src.simulation.openems2d import solve
    c=[c for c in cases() if c[0]==name][0]; ob=np.arange(72)*2*np.pi/72
    F,i=solve(c[1].astype(np.complex128),c[2],c[3],ob,O/f"tmp_{name}_r{ref}",refine=ref,threads=2,fr=c[5],xml=O/f"{name}_r{ref}.xml")
    np.savez(O/f"{name}_r{ref}.npz",chi=c[1],kh=c[2],theta=c[3],fr=c[5],obs=ob,F=F,meta=json.dumps(c[4]),info=json.dumps(dict(i,refine=ref,end_criteria=1e-6,pml=10,pad_cells=24,solver="openEMS v0.37.0-rc1")))
if __name__=="__main__":
    if len(sys.argv)>2: one(sys.argv[1],int(sys.argv[2])); sys.exit()
    J=[(c[0],r) for r in (1,2) for c in cases() if not (O/f"{c[0]}_r{r}.npz").exists()]
    def go(j):
        with open(O/f"{j[0]}_r{j[1]}.log","w") as f: rc=subprocess.run([sys.executable,__file__,j[0],str(j[1])],cwd=R,stdout=f,stderr=subprocess.STDOUT).returncode
        print(j,"ok" if rc==0 else f"FAILED {rc}",flush=True)
    with ThreadPoolExecutor(3) as ex: list(ex.map(go,J))
    print("OPENEMS COMPLETE",flush=True)
