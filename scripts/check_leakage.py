"""Exact and near-duplicate check between training geometries and every evaluation split."""
import json,h5py,numpy as np; from pathlib import Path
P=Path(__file__).resolve().parents[1]/"data/processed"
def g(n):
    with h5py.File(P/f"{n}.h5") as f: return np.abs(f["chi"][:]).reshape(len(f["kh"]),-1),f["kh"][:],set(json.loads(f.attrs["hash"]))
out={}
REF=dict(ood_size="train_long",dev_size="train_long",ood_size4="train_xl")
for s in("val","cal","test","ood_geom","ood_freq","ood_mat","ood_exc","dev_size","ood_size","ood_size4"):
    a,ka,ha=g(REF.get(s,"train")); na=(a**2).sum(1); b,kb,hb=g(s); d=np.sqrt(np.maximum((b**2).sum(1)[:,None]+na[None]-2*b@a.T,0)/(b**2).sum(1)[:,None]); near=((d<.02)&(abs(kb[:,None]/ka[None]-1)<.01)).any(1)
    out[s]=dict(exact=len(ha&hb),near=int(near.sum()),same_map=int((d<.02).any(1).sum()),min_distance_median=float(np.median(d.min(1))),n=len(b)); print(s,out[s])
(P.parents[1]/"results/raw/leakage.json").write_text(json.dumps(out,indent=1))
