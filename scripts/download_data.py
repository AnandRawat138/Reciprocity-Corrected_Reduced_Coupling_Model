"""Fetch compatible public data, record size / sha256 / licence, never modify raw files.
Usage: python scripts/download_data.py"""
import csv,hashlib,html,json,re,time,urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; UA={"User-Agent":"Mozilla/5.0"}
rd=lambda u:urllib.request.urlopen(urllib.request.Request(u,headers=UA),timeout=60).read()
PAGE="https://iopscience.iop.org/0266-5611/17/6/301/media"
def fresnel():
    d=ROOT/"data/external/fresnel2001"; d.mkdir(parents=True,exist_ok=True)
    links={re.search(r"/([\w]+\.exp)\?",l)[1]:html.unescape(l) for l in re.findall(r'href="([^"]+\.exp\?[^"]+)"',rd(PAGE).decode("utf8"))}
    def f(kv):
        p=d/kv[0]
        if not p.exists(): p.write_bytes(rd(kv[1]))
        b=p.read_bytes(); return dict(dataset="Fresnel2001",file=str(p.relative_to(ROOT)).replace("\\","/"),bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),source=PAGE,licence="Publisher supplementary data (Belkebir & Saillard 2001, doi:10.1088/0266-5611/17/6/301); not redistributed",retrieved=time.strftime("%Y-%m-%d"))
    with ThreadPoolExecutor(4) as ex: return list(ex.map(f,links.items()))
if __name__=="__main__":
    r=fresnel()
    with open(ROOT/"data/external/manifest.csv","w",newline="") as fh:
        w=csv.DictWriter(fh,r[0].keys()); w.writeheader(); w.writerows(r)
    for x in r: print(x["file"],x["bytes"],x["sha256"][:12])
